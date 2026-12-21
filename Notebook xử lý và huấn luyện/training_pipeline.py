"""Chuẩn bị dữ liệu, huấn luyện LeNet và đánh giá theo ánh xạ nhãn cố định."""
import csv
import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, log_loss, ConfusionMatrixDisplay)
from project_paths import project_paths
sys.path.insert(0, str(project_paths(Path(__file__).resolve().parents[1])["preprocess"]))
from preprocessing import CLASS_NAMES, CLASS_INDICES, preprocess_image

DATA_COMMIT = "212b3dbeb44a6c3dc75c0d2dadf51d28a96cdfd5"
DATA_URL = f"https://codeload.github.com/bimewok/Concrete_Crack_Image_Classifier/zip/{DATA_COMMIT}"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SEED = 42


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_dataset(cache_dir="data_cache"):
    """Dùng CRACK_DATA_DIR nếu có, hoặc tải đúng commit nguồn đã kiểm tra."""
    custom = os.environ.get("CRACK_DATA_DIR")
    if custom:
        base = Path(custom).resolve()
    else:
        cache = Path(cache_dir).resolve()
        base = cache / DATA_COMMIT / "data/concrete_images"
        if not base.is_dir():
            cache.mkdir(parents=True, exist_ok=True)
            archive_path = cache / f"{DATA_COMMIT}.zip"
            if not archive_path.exists():
                temporary = archive_path.with_suffix(".partial")
                print("Downloading dataset:", DATA_URL, flush=True)
                urllib.request.urlretrieve(DATA_URL, temporary)
                temporary.replace(archive_path)
            destination = cache / DATA_COMMIT
            destination.mkdir(exist_ok=True)
            with zipfile.ZipFile(archive_path) as archive:
                for entry in archive.infolist():
                    parts = Path(entry.filename).parts
                    if (entry.is_dir() or len(parts) < 3
                            or parts[1:3] != ("data", "concrete_images")):
                        continue
                    target = (destination / Path(*parts[1:])).resolve()
                    if not target.is_relative_to(destination.resolve()):
                        raise ValueError("Unsafe archive path")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(entry))
    for split in ("train", "val", "test"):
        actual = {p.name for p in (base / split).iterdir() if p.is_dir()}
        if actual != set(CLASS_NAMES):
            raise ValueError(f"Sai thư mục nhãn ở {split}: {actual}")
    return base


def audit_dataset(base, report_dir):
    """Kiểm tra decode, kích thước, trùng byte và trùng pixel RGB.

    Ưu tiên train, rồi val, rồi test; giữ một ảnh cho mỗi pixel hash.
    Chỉ tạo manifest, không thay đổi bộ ảnh gốc.
    """
    base, report_dir = Path(base), Path(report_dir)
    files = [p for split in ("train", "val", "test") for label in CLASS_NAMES
             for p in sorted((base / split / label).rglob("*"))
             if p.is_file() and p.suffix.lower() in EXTENSIONS]

    def inspect(p):
        rel = p.relative_to(base)
        result = {"path": rel.as_posix(), "split": rel.parts[0],
                  "label": rel.parts[1], "class_index": CLASS_INDICES[rel.parts[1]]}
        try:
            raw = p.read_bytes()
            result["sha256"] = hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                result.update(width=rgb.width, height=rgb.height,
                              pixel_sha256=hashlib.sha256(
                                  str(rgb.size).encode() + rgb.tobytes()).hexdigest(), error="")
        except Exception as e:
            result.update(sha256=result.get("sha256", ""), width=0, height=0,
                          pixel_sha256="", error=str(e))
        return result

    print(f"Checking {len(files)} images...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(inspect, files))
    groups = defaultdict(list)
    byte_groups = defaultdict(list)
    seen = set()
    for row in rows:
        h = row["pixel_sha256"]
        row["keep_clean"] = bool(h and h not in seen and not row["error"])
        if h:
            seen.add(h)
            groups[h].append(row)
            byte_groups[row["sha256"]].append(row)
    conflicts = [items for items in groups.values() if len({r["label"] for r in items}) > 1]
    # Không huấn luyện với nhãn mâu thuẫn: cần người phụ trách kiểm tra trước.
    duplicates = [dict(row, duplicate_group=h) for h, items in groups.items()
                  if len(items) > 1 for row in items]
    clean = [r for r in rows if r["keep_clean"]]
    summary = {
        "dataset_source": DATA_URL,
        "source_commit_if_using_download": DATA_COMMIT,
        "custom_data_dir_used": bool(os.environ.get("CRACK_DATA_DIR")),
        "images_total": len(rows), "invalid_images": sum(bool(r["error"]) for r in rows),
        "original_counts": dict(Counter(r["split"] + "/" + r["label"] for r in rows)),
        "clean_counts": dict(Counter(r["split"] + "/" + r["label"] for r in clean)),
        "byte_duplicate_groups": sum(len(v) > 1 for v in byte_groups.values()),
        "byte_cross_split_groups": sum(len({r["split"] for r in v}) > 1 for v in byte_groups.values()),
        "pixel_duplicate_groups": sum(len(v) > 1 for v in groups.values()),
        "pixel_cross_split_groups": sum(len({r["split"] for r in v}) > 1 for v in groups.values()),
        "conflicting_label_groups": len(conflicts),
        "clean_policy": "Keep first image per decoded RGB pixel SHA256, priority train > val > test; sort by label/path within each split. Original images unchanged.",
        "limitation": "Exact byte/pixel duplicate checks do not rule out related crops or images from the same concrete surface. Historical training commit was not recorded."
    }
    write_csv(report_dir / "dataset_manifest.csv", rows)
    write_csv(report_dir / "duplicate_images.csv", duplicates)
    write_json(report_dir / "dataset_audit.json", summary)
    if summary["invalid_images"] or conflicts:
        raise ValueError("Dữ liệu có ảnh lỗi hoặc nhãn mâu thuẫn; xem dataset_audit.json.")
    for split in ("train", "val", "test"):
        if {r["label"] for r in clean if r["split"] == split} != set(CLASS_NAMES):
            raise ValueError(f"Tập {split} sau làm sạch không còn đủ hai nhãn.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, title, selected in zip(axes, ["Original split", "After exact pixel deduplication"], [rows, clean]):
        for i, label in enumerate(CLASS_NAMES):
            counts = [sum(r["split"] == s and r["label"] == label for r in selected)
                      for s in ("train", "val", "test")]
            ax.bar(np.arange(3) + i * .36, counts, width=.36, label=label)
        ax.set_xticks(np.arange(3) + .18, ["train", "val", "test"])
        ax.set_title(title); ax.set_ylabel("Images"); ax.legend()
    fig.savefig(report_dir / "dataset_distribution.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return rows, clean, summary


def build_model():
    # Cùng kiến trúc và thứ tự lớp với app/model/rock_lenet.py.
    return tf.keras.Sequential([
        tf.keras.Input(shape=(150, 150, 3)),
        tf.keras.layers.Conv2D(6, (5, 5), activation="relu"),
        tf.keras.layers.AveragePooling2D((2, 2), strides=2),
        tf.keras.layers.Conv2D(16, (5, 5), activation="relu"),
        tf.keras.layers.AveragePooling2D((2, 2), strides=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(120, activation="relu"),
        tf.keras.layers.Dense(84, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])


class ImageBatches(tf.keras.utils.PyDataset):
    def __init__(self, base, rows, batch_size=64, training=False):
        super().__init__(workers=1, use_multiprocessing=False, max_queue_size=2)
        self.base, self.rows = Path(base), list(rows)
        self.batch_size, self.training = batch_size, training
        self.rng = np.random.default_rng(SEED)
        self.order = np.arange(len(self.rows))
        self.augmenter = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=30, zoom_range=.15, width_shift_range=.2,
            height_shift_range=.2, shear_range=.15, horizontal_flip=True,
            fill_mode="nearest") if training else None
        self.on_epoch_end()

    def __len__(self):
        return (len(self.rows) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, index):
        selected = [self.rows[i] for i in self.order[index*self.batch_size:(index+1)*self.batch_size]]
        if not selected:
            raise IndexError(index)
        images = []
        for row in selected:
            x = preprocess_image(self.base / row["path"], add_batch=False)
            if self.augmenter:
                x = self.augmenter.random_transform(x, seed=int(self.rng.integers(2**31-1)))
            images.append(x)
        return np.stack(images).astype(np.float32), np.asarray([r["class_index"] for r in selected], dtype=np.float32)

    def on_epoch_end(self):
        if self.training:
            self.rng.shuffle(self.order)


def train_model(base, clean_rows, output_dir, epochs=10, batch_size=64):
    """Huấn luyện mới trên split đã bỏ trùng; không ghi đè checkpoint nguồn."""
    tf.keras.utils.set_random_seed(SEED)
    output_dir = Path(output_dir)
    (output_dir / "2_Trong_so_tot_nhat").mkdir(parents=True, exist_ok=True)
    (output_dir / "3_Bieu_do_va_ket_qua_danh_gia").mkdir(parents=True, exist_ok=True)
    train = ImageBatches(base, [r for r in clean_rows if r["split"] == "train"], batch_size, True)
    val = ImageBatches(base, [r for r in clean_rows if r["split"] == "val"], batch_size)
    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),
                  loss="binary_crossentropy", metrics=["accuracy"])
    path = output_dir / "2_Trong_so_tot_nhat/retrained_best.weights.h5"
    class ProgressLogger(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress = {"completed_epoch": epoch+1, "total_epochs": epochs,
                        "metrics": {k: float(v) for k, v in (logs or {}).items()}}
            write_json(output_dir / "3_Bieu_do_va_ket_qua_danh_gia/progress.json", progress)

    history = model.fit(train, validation_data=val, epochs=epochs, verbose=2, callbacks=[
        tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_accuracy", mode="max",
                                          save_best_only=True, save_weights_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", mode="max", patience=2,
                                           factor=.5, min_lr=1e-5, verbose=1),
        tf.keras.callbacks.CSVLogger(str(output_dir / "3_Bieu_do_va_ket_qua_danh_gia/history.csv")),
        ProgressLogger(),
    ])
    write_json(output_dir / "3_Bieu_do_va_ket_qua_danh_gia/history.json", history.history)
    model.load_weights(path)  # Đánh giá checkpoint tốt nhất, không dùng epoch cuối.
    return model, path, history.history


def predict_rows(model, base, rows, batch_size=64):
    loader = ImageBatches(base, rows, batch_size, training=False)
    @tf.function(reduce_retracing=True)
    def infer(x):
        return model(x, training=False)
    values = []
    for i in range(len(loader)):
        x, _ = loader[i]
        values.extend(infer(x).numpy().reshape(-1).tolist())
        if (i+1) % 25 == 0 or i+1 == len(loader):
            print(f"Inference {min((i+1)*batch_size, len(rows))}/{len(rows)}", flush=True)
    return np.asarray(values, dtype=np.float64)


def evaluate_rows(rows, probabilities, report_dir, name, weights_sha256):
    probabilities = np.asarray(probabilities)
    y = np.asarray([r["class_index"] for r in rows], dtype=np.int32)
    if len(y) != len(probabilities) or not np.all(np.isfinite(probabilities)):
        raise ValueError("Số lượng/xác suất dự đoán không hợp lệ.")
    predicted = (probabilities > .5).astype(np.int32)
    report = classification_report(y, predicted, labels=[0, 1], target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    result = {"name": name, "n_images": len(y), "weights_sha256": weights_sha256,
              "accuracy": float(accuracy_score(y, predicted)),
              "binary_crossentropy": float(log_loss(y, probabilities, labels=[0, 1])),
              "class_indices": CLASS_INDICES, "threshold_rule": "p_no_crack > 0.5 => 1, otherwise 0",
              "confusion_matrix_rows_true_cols_pred": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
              "classification_report": report}
    report_dir = Path(report_dir)
    write_json(report_dir / f"{name}_metrics.json", result)
    write_csv(report_dir / f"{name}_predictions.csv", [
        {"path": r["path"], "true_class": int(t), "predicted_class": int(p),
         "p_no_crack": float(prob), "p_crack": float(1-prob)}
        for r, t, p, prob in zip(rows, y, predicted, probabilities)])
    (report_dir / f"{name}_classification_report.txt").write_text(
        classification_report(y, predicted, labels=[0, 1], target_names=CLASS_NAMES,
                              digits=6, zero_division=0), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    ConfusionMatrixDisplay.from_predictions(y, predicted, labels=[0, 1], display_labels=CLASS_NAMES,
                                           ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}: n={len(y)}, accuracy={result['accuracy']:.2%}")
    fig.savefig(report_dir / f"{name}_confusion_matrix.png", dpi=180)
    plt.close(fig)
    print(name, "accuracy:", result["accuracy"], "n:", len(y), flush=True)
    return result
