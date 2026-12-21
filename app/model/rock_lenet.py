"""LeNet dùng để suy luận ảnh vết nứt bê tông.

Kiến trúc và thứ tự lớp khớp với build_model() trong mã huấn luyện của Đạt.
Đầu ra sigmoid là P(no_crack), không phải P(crack).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

IMAGE_SIZE = (150, 150)
WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "Trọng số mô hình tốt nhất" / "retrained_best.weights.h5"


def build_model():
    """Tạo đúng LeNet được dùng lúc huấn luyện, chưa nạp trọng số."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=(150, 150, 3)),
            tf.keras.layers.Conv2D(6, (5, 5), activation="relu"),
            tf.keras.layers.AveragePooling2D((2, 2), strides=2),
            tf.keras.layers.Conv2D(16, (5, 5), activation="relu"),
            tf.keras.layers.AveragePooling2D((2, 2), strides=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(120, activation="relu"),
            tf.keras.layers.Dense(84, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


class LeNetRockModel:
    """Nạp checkpoint đã huấn luyện và dự đoán xác suất không có vết nứt."""

    def __init__(self, weights_path: Path = WEIGHTS_PATH) -> None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số LeNet: {path}")
        self.model = build_model()
        try:
            self.model.load_weights(str(path))
        except Exception as exc:
            raise RuntimeError(f"Không nạp được trọng số LeNet từ {path}") from exc

    def predict_proba(self, images: np.ndarray) -> float:
        """Nhận batch (1,150,150,3) đã chuẩn hóa; trả P(no_crack)."""
        if images.shape != (1, 150, 150, 3):
            raise ValueError("Ảnh đầu vào phải có shape (1, 150, 150, 3).")
        if not np.issubdtype(images.dtype, np.floating) or not np.all(np.isfinite(images)):
            raise ValueError("Ảnh đầu vào phải là mảng số thực hữu hạn.")
        if np.any(images < 0) or np.any(images > 1):
            raise ValueError("Giá trị điểm ảnh phải nằm trong [0, 1].")
        raw = np.asarray(self.model.predict(images, verbose=0), dtype=np.float64)
        if raw.size != 1:
            raise ValueError(f"Đầu ra mô hình không hợp lệ: shape={raw.shape}")
        probability = float(raw.reshape(-1)[0])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Xác suất dự đoán không hợp lệ.")
        return probability


@lru_cache(maxsize=1)
def get_model() -> LeNetRockModel:
    """Nạp mô hình một lần và dùng lại cho các lần gửi ảnh."""
    return LeNetRockModel()
