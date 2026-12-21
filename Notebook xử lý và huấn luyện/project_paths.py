"""Resolve both the delivered Vietnamese layout and the original package layout."""
from pathlib import Path

def project_paths(root):
    root = Path(root).resolve()
    def choose(*names):
        for name in names:
            path = root / name
            if path.is_dir():
                return path
        raise FileNotFoundError(f"Không tìm thấy thư mục {names} trong {root}")
    return {
        'notebook': choose('Notebook xử lý và huấn luyện', '1_Notebook_xu_ly_va_huan_luyen'),
        'weights': choose('Trọng số mô hình tốt nhất', '2_Trong_so_tot_nhat'),
        'reports': choose('Biểu đồ và kết quả đánh giá', '3_Bieu_do_va_ket_qua_danh_gia'),
        'preprocess': choose('Ánh xạ nhãn và tiền xử lý', '4_Anh_xa_nhan_va_tien_xu_ly'),
    }
