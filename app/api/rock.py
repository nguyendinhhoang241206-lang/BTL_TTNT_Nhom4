"""API upload ảnh và dự đoán vết nứt bê tông."""

from __future__ import annotations

import io
import logging
from typing import Literal

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.model.rock_lenet import get_model

logger = logging.getLogger(__name__)
rock_router = APIRouter()

IMAGE_SIZE = (150, 150)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
SUPPORTED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}


class InferenceResponse(BaseModel):
    prediction: Literal["crack", "not crack"]
    confidence: float = Field(ge=0, le=1, description="Độ tin cậy của nhãn được chọn")
    probability_no_crack: float = Field(ge=0, le=1, description="Xác suất lớp không nứt")


def preprocess_image(data: bytes) -> np.ndarray:
    """Giải mã, RGB, resize 150x150, float32 [0, 1], thêm batch dimension.

    Interpolation NEAREST đồng nhất với giá trị mặc định của
    ImageDataGenerator.flow_from_directory trong notebook huấn luyện.
    """
    if not data:
        raise ValueError("Tệp ảnh rỗng.")

    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in SUPPORTED_FORMATS:
                raise ValueError("Chỉ hỗ trợ ảnh JPG, PNG hoặc WEBP.")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("Ảnh có độ phân giải quá lớn (tối đa 20 triệu pixel).")
            # Khớp tiền xử lý Đạt bàn giao: không xoay EXIF; chuyển RGB rồi resize.
            image = source.convert("RGB")
            resized = image.resize(IMAGE_SIZE, resample=Image.Resampling.NEAREST)
            array = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không thể đọc ảnh. Hãy tải ảnh JPG, PNG hoặc WEBP hợp lệ.") from exc

    return np.expand_dims(array, axis=0)


@rock_router.get("/health", summary="Kiểm tra API và trạng thái mô hình")
async def rock_health():
    """Kiểm tra TensorFlow + trọng số có nạp được không."""
    try:
        await run_in_threadpool(get_model)
    except Exception:
        logger.exception("Không thể tải mô hình khi kiểm tra sức khỏe")
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng. Kiểm tra TensorFlow và file weights.")
    return {"status": "ready", "model": "LeNet", "image_size": [150, 150]}


@rock_router.post(
    "/lenet/inference",
    response_model=InferenceResponse,
    summary="Nhận ảnh và dự đoán crack / not crack",
    responses={400: {"description": "Ảnh không hợp lệ"},
               413: {"description": "Dung lượng ảnh quá lớn"},
               415: {"description": "Định dạng ảnh không hỗ trợ"},
               500: {"description": "Lỗi máy chủ khi suy luận"},
               503: {"description": "Mô hình chưa sẵn sàng"}},
)
async def lenet_inference(file: UploadFile = File(...)) -> InferenceResponse:
    """Upload file dưới khóa `file` theo multipart/form-data."""
    try:
        if file.content_type and file.content_type.lower() not in SUPPORTED_MIME_TYPES:
            raise HTTPException(status_code=415, detail="Chỉ hỗ trợ định dạng JPG, PNG hoặc WEBP.")

        # Chỉ đọc tối đa 10 MB + 1 byte để tránh nạp tệp rất lớn lên RAM.
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Dung lượng ảnh vượt quá giới hạn 10 MB.")
        if not contents:
            raise HTTPException(status_code=400, detail="Tệp ảnh rỗng.")
        try:
            image_batch = preprocess_image(contents)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            # TensorFlow chạy trên threadpool để không chặn event loop của FastAPI.
            model = await run_in_threadpool(get_model)
        except Exception as exc:
            logger.exception("Không thể khởi tạo hoặc nạp trọng số mô hình")
            raise HTTPException(
                status_code=503,
                detail="Mô hình chưa sẵn sàng. Kiểm tra TensorFlow và file weights.",
            ) from exc

        try:
            probability_no_crack = await run_in_threadpool(model.predict_proba, image_batch)
        except Exception as exc:
            logger.exception("Có lỗi khi chạy mô hình dự đoán")
            raise HTTPException(status_code=500, detail="Lỗi máy chủ khi chạy dự đoán.") from exc

        # dùng ngưỡng > 0.5; đúng 0.5 thuộc lớp crack.
        prediction = "not crack" if probability_no_crack > 0.5 else "crack"
        confidence = probability_no_crack if prediction == "not crack" else 1.0 - probability_no_crack
        return InferenceResponse(
            prediction=prediction,
            confidence=round(confidence, 4),
            probability_no_crack=round(probability_no_crack, 4),
        )
    finally:
        await file.close()
