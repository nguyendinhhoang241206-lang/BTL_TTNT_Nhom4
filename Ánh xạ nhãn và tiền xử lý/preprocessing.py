"""Tiền xử lý dùng chung cho notebook và API của checkpoint được bàn giao."""
import io
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = ("crack", "no_crack")
CLASS_INDICES = {"crack": 0, "no_crack": 1}
IMAGE_SIZE = (150, 150)
THRESHOLD = 0.5


def preprocess_image(source, add_batch=True):
    """RGB -> resize NEAREST 150x150 -> float32 / 255; không augmentation."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
        array = np.asarray(image.resize(IMAGE_SIZE, Image.Resampling.NEAREST), dtype=np.float32)
    else:
        with Image.open(source) as image:
            image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.NEAREST)
            array = np.asarray(image, dtype=np.float32)
    array = array / np.float32(255.0)
    return array[np.newaxis, ...] if add_batch else array


def decode_probability(p_no_crack):
    p = float(p_no_crack)
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Xác suất phải hữu hạn và thuộc [0, 1].")
    index = int(p > THRESHOLD)
    return {"class_index": index, "label": CLASS_NAMES[index],
            "p_no_crack": p, "p_crack": 1.0 - p}
