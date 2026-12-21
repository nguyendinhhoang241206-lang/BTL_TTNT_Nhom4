"""Giao diện Streamlit kiểm tra vết nứt – phần việc Vũ Quang Huy của Nhóm 4.

Chạy từ thư mục src:
    python -m streamlit run streamlit_app/app.py

API mặc định: http://127.0.0.1:8000/api/rock/lenet/inference
Có thể đặt biến môi trường ROCK_API_URL để dùng API ở máy khác.
"""

from __future__ import annotations

import io
import os

import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

API_URL = os.getenv(
    "ROCK_API_URL", "http://127.0.0.1:8000/api/rock/lenet/inference"
)
MAX_SIZE_BYTES = 10 * 1024 * 1024


def validate_image(image_bytes: bytes) -> tuple[Image.Image, str]:
    """Kiểm tra ảnh PNG/JPEG thực, sau đó mở để xem trước.

    API sẽ tự chuyển ảnh thành RGB 150x150 và chuẩn hóa về [0,1].
    """
    if not image_bytes:
        raise ValueError("Tệp ảnh bị trống.")
    if len(image_bytes) > MAX_SIZE_BYTES:
        raise ValueError("Ảnh vượt quá dung lượng cho phép (10 MB).")
    try:
        with Image.open(io.BytesIO(image_bytes)) as raw:
            image_format = raw.format
            if image_format not in ("PNG", "JPEG"):
                raise ValueError("Chỉ hỗ trợ định dạng JPG, JPEG hoặc PNG.")
            raw.verify()
        with Image.open(io.BytesIO(image_bytes)) as raw:
            preview = raw.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Không thể đọc ảnh. Hãy chọn ảnh JPG hoặc PNG hợp lệ.") from exc
    mime = "image/png" if image_format == "PNG" else "image/jpeg"
    return preview, mime


def label_from_api(value: object) -> str:
    """Chuẩn hóa nhãn đúng với phản hồi hiện tại của app/api/rock.py."""
    if not isinstance(value, str):
        raise ValueError("Phản hồi API không có nhãn dự đoán hợp lệ.")
    norm = value.strip().lower().replace("_", " ")
    if norm == "crack":
        return "crack"
    if norm in ("not crack", "no crack"):
        return "no_crack"
    raise ValueError(f"Nhãn dự đoán không được hỗ trợ: {value!r}")


def predict(file_name: str, data: bytes, mime: str) -> str:
    """Gửi ảnh dạng multipart/form-data đến endpoint FastAPI của nhóm."""
    try:
        response = requests.post(
            API_URL,
            files={"file": (file_name, data, mime)},
            timeout=45,
        )
    except requests.exceptions.Timeout as exc:
        raise RuntimeError("API phản hồi quá lâu. Hãy thử lại hoặc kiểm tra máy chủ.") from exc
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError("Không kết nối được API. Hãy bật FastAPI ở cổng 8000.") from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Lỗi kết nối API: {exc}") from exc

    try:
        response_data = response.json()
    except ValueError as exc:
        raise RuntimeError("API không trả dữ liệu JSON hợp lệ.") from exc

    if response.status_code != 200:
        msg = (
            response_data.get("error")
            or response_data.get("detail")
            or response_data.get("message")
        ) if isinstance(response_data, dict) else response_data
        raise RuntimeError(f"API báo lỗi HTTP {response.status_code}: {msg}")

    if not isinstance(response_data, dict):
        raise RuntimeError("API trả sai định dạng phản hồi.")
    return label_from_api(response_data.get("prediction"))


st.set_page_config(
    page_title="Phát hiện vết nứt bằng AI",
    page_icon="🪨",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container { max-width: 1080px; padding-top: 2rem; }
        .intro {color: #64748b; font-size: 1rem; margin-bottom: 0.75rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🪨 Phát hiện vết nứt bằng AI")
st.markdown(
    '<p class="intro">Ứng dụng LeNet phân biệt ảnh có vết nứt '
    '(crack) và không có vết nứt (no_crack).</p>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Hướng dẫn")
    st.markdown("1. Tải lên ảnh **JPG, JPEG hoặc PNG**.")
    st.markdown("2. Kiểm tra ảnh xem trước.")
    st.markdown("3. Chọn **Dự đoán** để gửi ảnh lên API.")
    st.divider()
    st.caption("Dịch vụ API")
    st.code(API_URL, language=None)
    st.caption("Giới hạn dung lượng ảnh: 10 MB.")

uploaded_file = st.file_uploader(
    "Chọn ảnh bê tông / bề mặt cần kiểm tra",
    type=["jpg", "jpeg", "png"],
    help="Chỉ nhận ảnh JPG, JPEG hoặc PNG, dung lượng tối đa 10 MB.",
)

if uploaded_file is None:
    st.info("Hãy tải ảnh lên để bắt đầu dự đoán.")
else:
    try:
        image_data = uploaded_file.getvalue()
        preview, mime_type = validate_image(image_data)
    except ValueError as exc:
        st.error(f"Ảnh không hợp lệ: {exc}")
    else:
        left, right = st.columns([1.35, 1], gap="large")
        with left:
            st.subheader("Ảnh đã tải lên")
            st.image(preview, use_container_width=True)
        with right:
            st.subheader("Thông tin ảnh")
            st.write(f"**Tên tệp:** {uploaded_file.name}")
            st.write(f"**Kích thước:** {preview.width} × {preview.height} px")
            st.write(f"**Dung lượng:** {len(image_data) / 1024:.1f} KB")
            st.write("**Định dạng:** PNG" if mime_type == "image/png" else "**Định dạng:** JPEG")
            st.caption("Ảnh được xử lý về RGB 150×150 tại API trước khi đưa vào mô hình.")
            start = st.button("🔍 Dự đoán", type="primary", use_container_width=True)

        if start:
            with st.spinner("Đang gửi ảnh và chờ kết quả dự đoán..."):
                try:
                    result = predict(uploaded_file.name, image_data, mime_type)
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))
                else:
                    st.subheader("Kết quả dự đoán")
                    if result == "crack":
                        st.warning("⚠️ Phát hiện vết nứt (crack)")
                    else:
                        st.success("✅ Không phát hiện vết nứt (no_crack)")
                    st.caption("Kết quả chỉ mang tính tham khảo, phụ thuộc vào chất lượng mô hình và ảnh đầu vào.")

st.divider()
st.caption("Nhóm 4 · Giao diện Streamlit và kiểm thử tích hợp API FastAPI")
