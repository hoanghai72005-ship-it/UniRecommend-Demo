# ====================================================================================================
# HƯỚNG DẪN CÀI ĐẶT THƯ VIỆN (Chạy lệnh sau trong Terminal trước khi Run chương trình):
#   pip install numpy pandas scikit-learn fastapi uvicorn jinja2 python-multipart
# (Tùy chọn dùng GPU NVIDIA CUDA để tăng tốc KNN):
#   pip install torch --index-url https://download.pytorch.org/whl/cu124
# ====================================================================================================
"""
====================================================================================================
HỆ THỐNG GỢI Ý TRƯỜNG ĐẠI HỌC NĂM 2026 BẰNG K-NEAREST NEIGHBORS (KNN) & GAUSSIAN NAÏVE BAYES
(Đọc trực tiếp 4 file CSV thực tế: `du_lieu_diem_thi_2026.csv`, `diem_chuan_dai_hoc_2024.csv`,
`diem_chuan_dai_hoc_2025.csv`, `diem_chuan_dai_hoc_2026.csv`, huấn luyện mô hình & khởi chạy Web)
====================================================================================================
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

try:
    import joblib
    from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB
    from sklearn.neighbors import KNeighborsClassifier as SklearnKNeighborsClassifier
    from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import torch

    TORCH_GPU_AVAILABLE = bool(torch.cuda.is_available())
    GPU_DEVICE_NAME = torch.cuda.get_device_name(0) if TORCH_GPU_AVAILABLE else ""
except Exception:
    TORCH_GPU_AVAILABLE = False
    GPU_DEVICE_NAME = ""

# Cấu hình Pandas hiển thị trọn vẹn các cột và dòng khi in bảng trên Terminal / PyCharm
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 2000)
pd.set_option("display.expand_frame_repr", False)


# ====================================================================================================
# HÀM TIỆN ÍCH KẺ BẢNG RỘNG RÃI TRÊN TERMINAL / PYCHARM RUN
# ====================================================================================================

def format_wide_table(
    df: pd.DataFrame,
    padding: int = 2,
    align_left_cols: Optional[List[str]] = None,
) -> str:
    """Định dạng DataFrame thành bảng có đường kẻ phân cách cột ' | ' và khoảng đệm rộng dễ quan sát."""
    if df.empty:
        return "(Bảng trống)"

    left_set = set(align_left_cols or [])
    str_df = df.copy()
    for col in str_df.columns:
        str_df[col] = [
            "" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v))
            for v in str_df[col].tolist()
        ]

    col_widths: Dict[str, int] = {}
    for col in str_df.columns:
        max_val_len = max([len(str(x)) for x in str_df[col].values] + [0])
        col_widths[col] = max(len(str(col)), max_val_len) + padding

    pad_str = " " * padding
    sep_cell = f"{pad_str}|{pad_str}"

    header_cells = [str(col).center(col_widths[col]) for col in str_df.columns]
    header_line = pad_str + sep_cell.join(header_cells) + pad_str
    border_line = "-" * len(header_line)

    data_lines = [border_line, header_line, border_line]
    for _, row in str_df.iterrows():
        row_cells = []
        for col in str_df.columns:
            w = col_widths[col]
            val_str = str(row[col])
            row_cells.append(val_str.ljust(w) if col in left_set else val_str.rjust(w))
        data_lines.append(pad_str + sep_cell.join(row_cells) + pad_str)
    data_lines.append(border_line)
    return "\n".join(data_lines)


# ====================================================================================================
# PHẦN 1: CẤU HÌNH 26 CỘT ĐIỂM THI 2026 & MÃ 34 TỈNH/THÀNH PHỐ NĂM 2026 (TỪ GITHUB du-lieu-diem-thi)
# ====================================================================================================

EXAM_26_COLUMNS: List[str] = [
    "SBD",             # Cột A
    "Nam",             # Cột B
    "Tinh",            # Cột C
    "SBD_New",         # Cột D
    "Toan",            # Cột E
    "NguVan",          # Cột F
    "VatLy",           # Cột G
    "HoaHoc",          # Cột H
    "SinhHoc",         # Cột I
    "LichSu",          # J
    "DiaLy",           # K
    "KinhTePhapLuat",  # L
    "TinHoc",          # M
    "CongNgheCN",      # N (Công nghệ Công nghiệp)
    "CongNgheNN",      # O (Công nghệ Nông nghiệp)
    "NgoaiNgu",        # P
    "MaMonNgoaiNgu",   # Q (N1..N7)
    "TongDiem",        # R (Tổng điểm 4 môn thi tốt nghiệp)
    "KhoiA",           # S (Toan + VatLy + HoaHoc)
    "KhoiA1",          # T (Toan + VatLy + NgoaiNgu)
    "KhoiB",           # U (Toan + HoaHoc + SinhHoc)
    "KhoiC",           # V (NguVan + LichSu + DiaLy)
    "KhoiD",           # W (Toan + NguVan + NgoaiNgu)
    "KhoiA02",         # X (Toan + VatLy + SinhHoc)
    "KhoiC01",         # Y (Toan + NguVan + VatLy)
    "KhoiD07",         # Z (Toan + HoaHoc + NgoaiNgu)
]

# Bảng mã 34 Tỉnh/Thành phố năm 2026 tham khảo từ https://github.com/sdgedfegw/du-lieu-diem-thi
PROVINCE_2026_MAP: Dict[int, Dict[str, str]] = {
    1: {"code": "01", "name": "Thành phố Hà Nội", "region": "Miền Bắc", "subregion": "Đồng bằng sông Hồng"},
    4: {"code": "04", "name": "Tỉnh Cao Bằng", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    8: {"code": "08", "name": "Tỉnh Tuyên Quang", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    11: {"code": "11", "name": "Tỉnh Điện Biên", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    12: {"code": "12", "name": "Tỉnh Lai Châu", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    14: {"code": "14", "name": "Tỉnh Sơn La", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    15: {"code": "15", "name": "Tỉnh Lào Cai", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    19: {"code": "19", "name": "Tỉnh Thái Nguyên", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    20: {"code": "20", "name": "Tỉnh Lạng Sơn", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    22: {"code": "22", "name": "Tỉnh Quảng Ninh", "region": "Miền Bắc", "subregion": "Đồng bằng sông Hồng"},
    24: {"code": "24", "name": "Tỉnh Bắc Ninh", "region": "Miền Bắc", "subregion": "Đồng bằng sông Hồng"},
    25: {"code": "25", "name": "Tỉnh Phú Thọ", "region": "Miền Bắc", "subregion": "Trung du & Miền núi phía Bắc"},
    31: {"code": "31", "name": "Thành phố Hải Phòng", "region": "Miền Bắc", "subregion": "Đồng bằng sông Hồng"},
    33: {"code": "33", "name": "Tỉnh Hưng Yên", "region": "Miền Bắc", "subregion": "Đồng bằng sông Hồng"},
    37: {"code": "37", "name": "Tỉnh Ninh Bình", "region": "Miền Bắc", "subregion": "Đồng bằng sông Hồng"},
    38: {"code": "38", "name": "Tỉnh Thanh Hóa", "region": "Miền Trung & Tây Nguyên", "subregion": "Bắc Trung Bộ"},
    40: {"code": "40", "name": "Tỉnh Nghệ An", "region": "Miền Trung & Tây Nguyên", "subregion": "Bắc Trung Bộ"},
    42: {"code": "42", "name": "Tỉnh Hà Tĩnh", "region": "Miền Trung & Tây Nguyên", "subregion": "Bắc Trung Bộ"},
    44: {"code": "44", "name": "Tỉnh Quảng Trị", "region": "Miền Trung & Tây Nguyên", "subregion": "Bắc Trung Bộ"},
    46: {"code": "46", "name": "Thành phố Huế", "region": "Miền Trung & Tây Nguyên", "subregion": "Bắc Trung Bộ"},
    48: {"code": "48", "name": "Thành phố Đà Nẵng", "region": "Miền Trung & Tây Nguyên", "subregion": "Duyên hải Nam Trung Bộ"},
    51: {"code": "51", "name": "Tỉnh Quảng Ngãi", "region": "Miền Trung & Tây Nguyên", "subregion": "Duyên hải Nam Trung Bộ"},
    52: {"code": "52", "name": "Tỉnh Gia Lai", "region": "Miền Trung & Tây Nguyên", "subregion": "Tây Nguyên & Nam Trung Bộ"},
    56: {"code": "56", "name": "Tỉnh Khánh Hòa", "region": "Miền Trung & Tây Nguyên", "subregion": "Duyên hải Nam Trung Bộ"},
    66: {"code": "66", "name": "Tỉnh Đắk Lắk", "region": "Miền Trung & Tây Nguyên", "subregion": "Tây Nguyên"},
    68: {"code": "68", "name": "Tỉnh Lâm Đồng", "region": "Miền Trung & Tây Nguyên", "subregion": "Tây Nguyên"},
    75: {"code": "75", "name": "Tỉnh Đồng Nai", "region": "Miền Nam", "subregion": "Đông Nam Bộ"},
    79: {"code": "79", "name": "Thành phố Hồ Chí Minh", "region": "Miền Nam", "subregion": "Đông Nam Bộ"},
    80: {"code": "80", "name": "Tỉnh Tây Ninh", "region": "Miền Nam", "subregion": "Đông Nam Bộ"},
    82: {"code": "82", "name": "Tỉnh Đồng Tháp", "region": "Miền Nam", "subregion": "Đồng bằng sông Cửu Long"},
    86: {"code": "86", "name": "Tỉnh Vĩnh Long", "region": "Miền Nam", "subregion": "Đồng bằng sông Cửu Long"},
    91: {"code": "91", "name": "Tỉnh An Giang", "region": "Miền Nam", "subregion": "Đồng bằng sông Cửu Long"},
    92: {"code": "92", "name": "Thành phố Cần Thơ", "region": "Miền Nam", "subregion": "Đồng bằng sông Cửu Long"},
    96: {"code": "96", "name": "Tỉnh Cà Mau", "region": "Miền Nam", "subregion": "Đồng bằng sông Cửu Long"},
}

REGION_OPTIONS: List[str] = [
    "Toàn quốc",
    "Miền Bắc",
    "Miền Trung & Tây Nguyên",
    "Miền Nam",
    "Đồng bằng sông Hồng",
    "Trung du & Miền núi phía Bắc",
    "Bắc Trung Bộ",
    "Duyên hải Nam Trung Bộ",
    "Tây Nguyên",
    "Đông Nam Bộ",
    "Đồng bằng sông Cửu Long",
]

# 10 đặc trưng đầu vào X của KNN & Naïve Bayes (CHỈ xét điểm thi 2026 của thí sinh + điểm chuẩn 2024, 2025)
INPUT_FEATURE_COLUMNS: List[str] = [
    "Diem_mon_1_2026",
    "Diem_mon_2_2026",
    "Diem_mon_3_2026",
    "Tong_diem_to_hop_2026",
    "Diem_chuan_2024",
    "Diem_chuan_2025",
    "Diem_chuan_TB_24_25",
    "Xu_huong_24_25",
    "Do_lech_so_voi_2025",
    "Do_lech_so_voi_TB_24_25",
]

LABEL_MAP: Dict[int, str] = {
    0: "Mạo hiểm (Khó đỗ)",
    1: "Vừa sức (Cân nhắc)",
    2: "An toàn (Khả năng đỗ cao)",
}

SUBJECT_BLOCKS_26: Dict[str, Dict[str, Any]] = {
    "A00": {"cols": ("Toan", "VatLy", "HoaHoc"), "labels": ("Toán", "Vật lý", "Hóa học"), "khoi_col": "KhoiA"},
    "A01": {"cols": ("Toan", "VatLy", "NgoaiNgu"), "labels": ("Toán", "Vật lý", "Ngoại ngữ"), "khoi_col": "KhoiA1"},
    "B00": {"cols": ("Toan", "HoaHoc", "SinhHoc"), "labels": ("Toán", "Hóa học", "Sinh học"), "khoi_col": "KhoiB"},
    "C00": {"cols": ("NguVan", "LichSu", "DiaLy"), "labels": ("Ngữ văn", "Lịch sử", "Địa lý"), "khoi_col": "KhoiC"},
    "D01": {"cols": ("Toan", "NguVan", "NgoaiNgu"), "labels": ("Toán", "Ngữ văn", "Ngoại ngữ"), "khoi_col": "KhoiD"},
    "A02": {"cols": ("Toan", "VatLy", "SinhHoc"), "labels": ("Toán", "Vật lý", "Sinh học"), "khoi_col": "KhoiA02"},
    "C01": {"cols": ("Toan", "NguVan", "VatLy"), "labels": ("Toán", "Ngữ văn", "Vật lý"), "khoi_col": "KhoiC01"},
    "D07": {"cols": ("Toan", "HoaHoc", "NgoaiNgu"), "labels": ("Toán", "Hóa học", "Ngoại ngữ"), "khoi_col": "KhoiD07"},
    "C02": {"cols": ("Toan", "NguVan", "HoaHoc"), "labels": ("Toán", "Ngữ văn", "Hóa học"), "khoi_col": None},
    "C03": {"cols": ("Toan", "NguVan", "LichSu"), "labels": ("Toán", "Ngữ văn", "Lịch sử"), "khoi_col": None},
    "C04": {"cols": ("Toan", "NguVan", "DiaLy"), "labels": ("Toán", "Ngữ văn", "Địa lý"), "khoi_col": None},
    "C14": {"cols": ("Toan", "NguVan", "KinhTePhapLuat"), "labels": ("Toán", "Ngữ văn", "Kinh tế & Pháp luật"), "khoi_col": None},
    "D14": {"cols": ("NguVan", "LichSu", "NgoaiNgu"), "labels": ("Ngữ văn", "Lịch sử", "Ngoại ngữ"), "khoi_col": None},
    "D15": {"cols": ("NguVan", "DiaLy", "NgoaiNgu"), "labels": ("Ngữ văn", "Địa lý", "Ngoại ngữ"), "khoi_col": None},
    "D66": {"cols": ("NguVan", "KinhTePhapLuat", "NgoaiNgu"), "labels": ("Ngữ văn", "Kinh tế & Pháp luật", "Ngoại ngữ"), "khoi_col": None},
    "D84": {"cols": ("Toan", "KinhTePhapLuat", "NgoaiNgu"), "labels": ("Toán", "Kinh tế & Pháp luật", "Ngoại ngữ"), "khoi_col": None},
    "X02": {"cols": ("Toan", "NguVan", "TinHoc"), "labels": ("Toán", "Ngữ văn", "Tin học"), "khoi_col": None},
    "X06": {"cols": ("Toan", "VatLy", "TinHoc"), "labels": ("Toán", "Vật lý", "Tin học"), "khoi_col": None},
    "X26": {"cols": ("Toan", "TinHoc", "NgoaiNgu"), "labels": ("Toán", "Tin học", "Ngoại ngữ"), "khoi_col": None},
}


def resolve_csv_path(candidate_names: List[str], base_dirs: List[Path]) -> Path:
    """Tìm đường dẫn thực tế của file CSV trong thư mục hiện tại, `data/`, `Data/` hoặc thư mục cha."""
    for d in base_dirs:
        for sub in ["", "data", "Data", "downloads"]:
            check_dir = (d / sub) if sub else d
            for name in candidate_names:
                p = check_dir / name
                if p.exists() and p.is_file():
                    return p.resolve()
    raise FileNotFoundError(
        f"Không tìm thấy file {candidate_names} trong các thư mục {[str(x) for x in base_dirs]}."
    )


def normalize_exam_26_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa bảng điểm thi đọc từ `du_lieu_diem_thi_2026.csv` về đúng 26 cột chuẩn (A->Z)."""
    df_out = df.copy()
    if len(df_out.columns) == 26:
        df_out.columns = EXAM_26_COLUMNS
    else:
        alias_map = {
            "Toán": "Toan",
            "Văn": "NguVan",
            "Lý": "VatLy",
            "Hóa": "HoaHoc",
            "Sinh": "SinhHoc",
            "Sử": "LichSu",
            "Địa": "DiaLy",
            "GDKTPL": "KinhTePhapLuat",
            "Tin": "TinHoc",
            "Công nghệ": "CongNgheCN",
            "CongNghe": "CongNgheCN",
            "CongNghe.1": "CongNgheNN",
            "Ngoại ngữ": "NgoaiNgu",
        }
        df_out = df_out.rename(columns=alias_map)
        for col in EXAM_26_COLUMNS:
            if col not in df_out.columns:
                df_out[col] = np.nan
        df_out = df_out[EXAM_26_COLUMNS]

    df_out["Tinh"] = pd.to_numeric(df_out["Tinh"], errors="coerce")
    numeric_cols = EXAM_26_COLUMNS[4:16] + EXAM_26_COLUMNS[17:]
    for col in numeric_cols:
        df_out[col] = pd.to_numeric(df_out[col], errors="coerce")
    return df_out


def load_real_csv_datasets(
    search_dirs: Optional[List[Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Path]]:
    """Đọc trực tiếp 4 file CSV thực tế bằng `pd.read_csv`."""
    if not search_dirs:
        script_dir = Path(__file__).resolve().parent
        search_dirs = [
            Path.cwd(),
            script_dir,
            script_dir.parent,
            Path("/working_dir/c_1568829ccac93c2b/artifacts/file_generation/ttl=63d/intermediate/university_recommendation_2026"),
            Path("/working_dir/c_1568829ccac93c2b"),
        ]

    exam_path = resolve_csv_path(["du_lieu_diem_thi_2026.csv", "diem_thi_thpt_2026.csv"], search_dirs)
    p2024 = resolve_csv_path(["diem_chuan_dai_hoc_2024.csv", "diem_chuan_2024.csv"], search_dirs)
    p2025 = resolve_csv_path(["diem_chuan_dai_hoc_2025.csv", "diem_chuan_2025.csv"], search_dirs)
    p2026 = resolve_csv_path(["diem_chuan_dai_hoc_2026.csv", "diem_chuan_2026.csv"], search_dirs)

    t_csv = time.perf_counter()
    file_mb = exam_path.stat().st_size / (1024 * 1024)
    print(f"    -> [1/6] Đang đọc `{exam_path.name}` ({file_mb:.1f} MB)...", flush=True)
    chunks = []
    total_rows_read = 0
    for idx_c, chunk in enumerate(pd.read_csv(exam_path, low_memory=False, chunksize=250000), start=1):
        chunks.append(chunk)
        total_rows_read += len(chunk)
        print(f"       • Đã nạp chunk {idx_c}: {total_rows_read:,} dòng thí sinh...", flush=True)
    df_exam_raw = pd.concat(chunks, ignore_index=True) if len(chunks) > 1 else chunks[0]
    df_exam_2026 = normalize_exam_26_dataframe(df_exam_raw)
    print(f"       ✓ Hoàn tất đọc & chuẩn hóa 26 cột ({len(df_exam_2026):,} thí sinh) trong {time.perf_counter() - t_csv:.2f}s", flush=True)

    print("    -> [2/6] Đang đọc 3 file điểm chuẩn 2024, 2025, 2026...", flush=True)
    df_2024 = pd.read_csv(p2024)
    df_2025 = pd.read_csv(p2025)
    df_2026 = pd.read_csv(p2026)

    paths_info = {
        "exam_2026": exam_path,
        "bench_2024": p2024,
        "bench_2025": p2025,
        "bench_2026": p2026,
    }
    return df_exam_2026, df_2024, df_2025, df_2026, paths_info


# ====================================================================================================
# PHẦN 2: CÁC LỚP HỌC MÁY (ƯU TIÊN SCIKIT-LEARN, DỰ PHÒNG PORTABLE TƯƠNG THÍCH 100%)
# ====================================================================================================

class PortableStandardScaler:
    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "PortableStandardScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X_arr, axis=0)
        scale = np.std(X_arr, axis=0)
        scale[scale == 0.0] = 1.0
        self.scale_ = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class PortableKNNClassifier:
    def __init__(
        self,
        n_neighbors: int = 9,
        weights: str = "distance",
        algorithm: str = "kd_tree",
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.train_norm_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableKNNClassifier":
        self.X_train_ = np.asarray(X, dtype=np.float32)
        self.y_train_ = np.asarray(y, dtype=np.int64)
        self.train_norm_ = np.sum(self.X_train_ ** 2, axis=1)
        self.classes_ = np.unique(self.y_train_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.X_train_ is not None and self.y_train_ is not None and self.classes_ is not None
        assert self.train_norm_ is not None
        X_arr = np.asarray(X, dtype=np.float32)
        n_q = X_arr.shape[0]
        n_train = self.X_train_.shape[0]
        k = min(self.n_neighbors, n_train)
        probas = np.zeros((n_q, len(self.classes_)), dtype=np.float64)

        q_batch = 64
        t_chunk = 100000

        for q_start in range(0, n_q, q_batch):
            q_end = min(q_start + q_batch, n_q)
            xb = X_arr[q_start:q_end]
            x_norm = np.sum(xb ** 2, axis=1, keepdims=True)

            best_dists = np.full((q_end - q_start, k), np.inf, dtype=np.float32)
            best_labels = np.zeros((q_end - q_start, k), dtype=np.int64)

            for t_start in range(0, n_train, t_chunk):
                t_end = min(t_start + t_chunk, n_train)
                xt = self.X_train_[t_start:t_end]
                tn = self.train_norm_[t_start:t_end][None, :]
                dist_sq = np.maximum(np.float32(0.0), x_norm + tn - np.float32(2.0) * np.dot(xb, xt.T))

                ck = min(k, t_end - t_start)
                c_idx = np.argpartition(dist_sq, kth=ck - 1, axis=1)[:, :ck]
                c_dists = np.sqrt(np.take_along_axis(dist_sq, c_idx, axis=1))
                c_labels = self.y_train_[t_start + c_idx]

                merged_dists = np.concatenate([best_dists, c_dists], axis=1)
                merged_labels = np.concatenate([best_labels, c_labels], axis=1)
                top_idx = np.argpartition(merged_dists, kth=k - 1, axis=1)[:, :k]
                best_dists = np.take_along_axis(merged_dists, top_idx, axis=1)
                best_labels = np.take_along_axis(merged_labels, top_idx, axis=1)

            w = (1.0 / (best_dists.astype(np.float64) + 1e-9)) if self.weights == "distance" else np.ones_like(best_dists, dtype=np.float64)
            for c_i, cls in enumerate(self.classes_):
                probas[q_start:q_end, c_i] = np.sum(w * (best_labels == cls), axis=1)

        row_sums = np.sum(probas, axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        return probas / row_sums

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class PortableGaussianNB:
    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = var_smoothing
        self.classes_: Optional[np.ndarray] = None
        self.class_priors_: Optional[np.ndarray] = None
        self.theta_: Optional[np.ndarray] = None
        self.var_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableGaussianNB":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)
        n_classes, n_features = len(self.classes_), X_arr.shape[1]

        self.class_priors_ = np.zeros(n_classes, dtype=np.float64)
        self.theta_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.var_ = np.zeros((n_classes, n_features), dtype=np.float64)
        eps = self.var_smoothing * np.var(X_arr, axis=0).max()

        for i, cls in enumerate(self.classes_):
            X_c = X_arr[y_arr == cls]
            self.class_priors_[i] = X_c.shape[0] / float(X_arr.shape[0])
            self.theta_[i] = np.mean(X_c, axis=0)
            self.var_[i] = np.var(X_c, axis=0) + eps
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None and self.class_priors_ is not None
        assert self.theta_ is not None and self.var_ is not None
        X_arr = np.asarray(X, dtype=np.float64)
        jll = []
        for i in range(len(self.classes_)):
            p_log = np.log(self.class_priors_[i])
            g_log = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_[i]))
            g_log -= 0.5 * np.sum(((X_arr - self.theta_[i]) ** 2) / self.var_[i], axis=1)
            jll.append(p_log + g_log)
        jll_mat = np.vstack(jll).T
        max_l = np.max(jll_mat, axis=1, keepdims=True)
        exp_l = np.exp(jll_mat - max_l)
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def create_scaler() -> Any:
    return SklearnStandardScaler() if SKLEARN_AVAILABLE else PortableStandardScaler()


class TorchGPUKNNClassifier:
    """KNN chạy trên GPU (PyTorch CUDA) và tự động dự phòng sang CPU khi mở file .pkl trên máy không có GPU/PyTorch."""

    def __init__(self, n_neighbors: int = 13, weights: str = "distance", algorithm: str = "gpu_cuda") -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm
        self.X_train_t: Any = None
        self.y_train_t: Any = None
        self.train_norm_t: Any = None
        self.X_train_np_: Optional[np.ndarray] = None
        self.y_train_np_: Optional[np.ndarray] = None
        self._cpu_fallback: Any = None
        self.classes_: Optional[np.ndarray] = None

    def _build_cpu_fallback(self, X_np: np.ndarray, y_np: np.ndarray) -> Any:
        if SKLEARN_AVAILABLE:
            model = SklearnKNeighborsClassifier(
                n_neighbors=self.n_neighbors,
                weights=self.weights,
                algorithm="kd_tree",
                leaf_size=40,
                n_jobs=-1,
            )
            return model.fit(X_np, y_np)
        return PortableKNNClassifier(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            algorithm="kd_tree",
        ).fit(X_np, y_np)

    def __getstate__(self) -> Dict[str, Any]:
        x_np = (
            self.X_train_t.detach().cpu().numpy()
            if self.X_train_t is not None
            else self.X_train_np_
        )
        y_np = (
            self.y_train_t.detach().cpu().numpy()
            if self.y_train_t is not None
            else self.y_train_np_
        )
        return {
            "n_neighbors": self.n_neighbors,
            "weights": self.weights,
            "algorithm": self.algorithm,
            "classes_": self.classes_,
            "X_train_np": x_np,
            "y_train_np": y_np,
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.n_neighbors = state["n_neighbors"]
        self.weights = state["weights"]
        self.algorithm = state["algorithm"]
        self.classes_ = state["classes_"]
        self.X_train_np_ = state.get("X_train_np")
        self.y_train_np_ = state.get("y_train_np")
        self.X_train_t = None
        self.y_train_t = None
        self.train_norm_t = None
        self._cpu_fallback = None

        if self.X_train_np_ is not None and self.y_train_np_ is not None:
            if TORCH_GPU_AVAILABLE:
                self.X_train_t = torch.tensor(self.X_train_np_, device="cuda")
                self.y_train_t = torch.tensor(self.y_train_np_, device="cuda")
                self.train_norm_t = torch.sum(self.X_train_t ** 2, dim=1)
            else:
                self._cpu_fallback = self._build_cpu_fallback(self.X_train_np_, self.y_train_np_)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchGPUKNNClassifier":
        self.X_train_np_ = np.asarray(X, dtype=np.float32)
        self.y_train_np_ = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(self.y_train_np_)
        if TORCH_GPU_AVAILABLE:
            self.X_train_t = torch.tensor(self.X_train_np_, device="cuda")
            self.y_train_t = torch.tensor(self.y_train_np_, device="cuda")
            self.train_norm_t = torch.sum(self.X_train_t ** 2, dim=1)
            self._cpu_fallback = None
        else:
            self._cpu_fallback = self._build_cpu_fallback(self.X_train_np_, self.y_train_np_)
        return self

    def kneighbors(self, X: np.ndarray, n_neighbors: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        k = int(n_neighbors or self.n_neighbors)
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), device="cuda")
        n_q = X_t.shape[0]
        all_d = np.empty((n_q, k), dtype=np.float32)
        all_l = np.empty((n_q, k), dtype=np.int64)
        q_batch = 512
        with torch.no_grad():
            for qs in range(0, n_q, q_batch):
                qe = min(qs + q_batch, n_q)
                xb = X_t[qs:qe]
                x_norm = torch.sum(xb ** 2, dim=1, keepdim=True)
                dist_sq = torch.clamp(x_norm + self.train_norm_t.unsqueeze(0) - 2.0 * torch.matmul(xb, self.X_train_t.T), min=0.0)
                vals, idxs = torch.topk(dist_sq, k=k, dim=1, largest=False, sorted=True)
                all_d[qs:qe] = torch.sqrt(vals).cpu().numpy()
                all_l[qs:qe] = self.y_train_t[idxs].cpu().numpy()
        return all_d, all_l

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        if not TORCH_GPU_AVAILABLE or self.X_train_t is None:
            if self._cpu_fallback is None and self.X_train_np_ is not None and self.y_train_np_ is not None:
                self._cpu_fallback = self._build_cpu_fallback(self.X_train_np_, self.y_train_np_)
            assert self._cpu_fallback is not None
            return self._cpu_fallback.predict_proba(X)

        dists, nbr_labels = self.kneighbors(X, self.n_neighbors)
        w = (1.0 / (dists.astype(np.float64) + 1e-9)) if self.weights == "distance" else np.ones_like(dists, dtype=np.float64)
        probas = np.zeros((dists.shape[0], len(self.classes_)), dtype=np.float64)
        for c_i, cls in enumerate(self.classes_):
            probas[:, c_i] = np.sum(w * (nbr_labels == cls), axis=1)
        row_sums = np.sum(probas, axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        return probas / row_sums

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def create_knn(k_val: int) -> Any:
    if TORCH_GPU_AVAILABLE:
        return TorchGPUKNNClassifier(n_neighbors=k_val, weights="distance", algorithm="gpu_cuda")
    if SKLEARN_AVAILABLE:
        return SklearnKNeighborsClassifier(n_neighbors=k_val, weights="distance", algorithm="kd_tree", leaf_size=40, n_jobs=-1)
    return PortableKNNClassifier(n_neighbors=k_val, weights="distance", algorithm="kd_tree")


def create_nb() -> Any:
    if SKLEARN_AVAILABLE:
        return SklearnGaussianNB(var_smoothing=1e-9)
    return PortableGaussianNB(var_smoothing=1e-9)


def save_model_artifact(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if SKLEARN_AVAILABLE:
        joblib.dump(obj, path)
    else:
        with open(path, "wb") as f:
            pickle.dump(obj, f)


def load_model_artifact(path: Path) -> Any:
    if SKLEARN_AVAILABLE:
        try:
            return joblib.load(path)
        except Exception:
            pass
    with open(path, "rb") as f:
        return pickle.load(f)


def measure_single_sample_inference_ms(model: Any, X_test: np.ndarray, n_probe: int = 200) -> float:
    """Đo thời gian suy luận trung bình cho đúng 1 mẫu (Inference / 1 mẫu theo ms)."""
    n_samples = min(n_probe, len(X_test))
    if n_samples == 0:
        return 0.0
    # Warm-up 1 lần để loại bỏ chi phí khởi tạo cache ban đầu
    _ = model.predict(X_test[:1])
    t_start = time.perf_counter()
    for i in range(n_samples):
        _ = model.predict(X_test[i : i + 1])
    t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return round(t_elapsed_ms / n_samples, 4)


# ====================================================================================================
# PHẦN 3: TIỀN XỬ LÝ 4 FILE CSV THỰC TẾ, GHÉP NỐI X (2024, 2025) -> Y (2026) & HUẤN LUYỆN
# ====================================================================================================

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    classes = np.unique(y_true)
    n_total = len(y_true)
    acc = float(np.mean(y_true == y_pred))
    prec_sum, rec_sum, f1_sum = 0.0, 0.0, 0.0
    for c in classes:
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        sup = float(np.sum(y_true == c))
        p_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        prec_sum += p_c * sup
        rec_sum += r_c * sup
        f1_sum += f1_c * sup
    return {
        "accuracy": round(acc * 100.0, 2),
        "precision": round((prec_sum / n_total) * 100.0, 2),
        "recall": round((rec_sum / n_total) * 100.0, 2),
        "f1_score": round((f1_sum / n_total) * 100.0, 2),
    }


def integrate_benchmark_dataframes(
    df_24: pd.DataFrame, df_25: pd.DataFrame, df_26: pd.DataFrame
) -> pd.DataFrame:
    """Kết nối 3 bảng điểm chuẩn 2024, 2025 (đầu vào X) và 2026 (đối chứng đầu ra y)."""
    for df in (df_24, df_25, df_26):
        df["Diem chuan"] = pd.to_numeric(df["Diem chuan"], errors="coerce")

    c24 = df_24.dropna(subset=["Diem chuan"])
    c25 = df_25.dropna(subset=["Diem chuan"])
    c26 = df_26.dropna(subset=["Diem chuan"])

    c24 = c24[(c24["Diem chuan"] >= 12.0) & (c24["Diem chuan"] <= 30.0)]
    c25 = c25[(c25["Diem chuan"] >= 12.0) & (c25["Diem chuan"] <= 30.0)]
    c26 = c26[(c26["Diem chuan"] >= 12.0) & (c26["Diem chuan"] <= 30.0)]

    map_24 = c24.groupby(["Ma truong", "Ma nganh"])["Diem chuan"].mean().to_dict()
    map_25 = c25.groupby(["Ma truong", "Ma nganh"])["Diem chuan"].mean().to_dict()
    school_24 = c24.groupby("Ma truong")["Diem chuan"].mean().to_dict()
    school_25 = c25.groupby("Ma truong")["Diem chuan"].mean().to_dict()

    rows = []
    for _, r in c26.iterrows():
        ma_tr = str(r["Ma truong"]).strip()
        ten_tr = str(r["Ten truong"]).strip()
        ma_ng = str(r["Ma nganh"]).strip()
        ten_ng = str(r["Ten nganh"]).strip()
        dc26 = float(r["Diem chuan"])
        dc25 = float(map_25.get((ma_tr, ma_ng), school_25.get(ma_tr, dc26)))
        dc24 = float(map_24.get((ma_tr, ma_ng), school_24.get(ma_tr, dc25)))

        raw_blocks = re.split(r"[;,/\s]+", str(r["To hop mon"]).strip())
        valid_blocks = [b.strip().upper() for b in raw_blocks if b.strip().upper() in SUBJECT_BLOCKS_26]
        for blk in dict.fromkeys(valid_blocks):
            rows.append(
                {
                    "Ma truong": ma_tr,
                    "Ten truong": ten_tr,
                    "Ma nganh": ma_ng,
                    "Ten nganh": ten_ng,
                    "To hop mon": blk,
                    "Diem_chuan_2024": round(dc24, 2),
                    "Diem_chuan_2025": round(dc25, 2),
                    "Diem_chuan_TB_24_25": round((dc24 + dc25) / 2.0, 2),
                    "Xu_huong_24_25": round(dc25 - dc24, 2),
                    "Diem_chuan_2026": round(dc26, 2),
                }
            )

    df_expanded = pd.DataFrame(rows).drop_duplicates(subset=["Ma truong", "Ma nganh", "To hop mon"])
    return df_expanded.reset_index(drop=True)


def run_training_pipeline(
    project_dir: Path,
    n_training_pairs: int = 120000,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đọc trực tiếp 4 file CSV thực tế, tạo tập huấn luyện (X: 2024, 2025 -> y: 2026), train KNN & NB."""
    data_dir = project_dir / "data"
    models_dir = project_dir / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df_exam, df_24, df_25, df_26, paths_info = load_real_csv_datasets(
        [project_dir, Path.cwd(), Path(__file__).resolve().parent]
    )
    if TORCH_GPU_AVAILABLE:
        print(f"    -> Thiết bị tăng tốc: GPU ({GPU_DEVICE_NAME}) qua PyTorch CUDA", flush=True)
    elif SKLEARN_AVAILABLE:
        print("    -> Thiết bị tăng tốc: CPU đa nhân (Scikit-learn KD-Tree n_jobs=-1)", flush=True)
    else:
        print("    -> Thiết bị tính toán: CPU (NumPy Vectorized Float32 Chunked)", flush=True)

    t_int = time.perf_counter()
    df_expanded = integrate_benchmark_dataframes(df_24, df_25, df_26)
    df_expanded.to_csv(data_dir / "diem_chuan_tich_hop_2024_2026.csv", index=False, encoding="utf-8")
    print(f"       ✓ Tích hợp {len(df_expanded):,} dòng điểm chuẩn 2024–2026 trong {time.perf_counter() - t_int:.2f}s", flush=True)
    print("    -> [3/6] Đang ghép nối toàn bộ thí sinh 2026 thành tập dữ liệu Train/Test...", flush=True)

    # Sử dụng TOÀN BỘ thí sinh hợp lệ trong `du_lieu_diem_thi_2026.csv` (~1.2 triệu mẫu) để tạo tập Train & Test
    valid_blks = [b for b in SUBJECT_BLOCKS_26.keys() if b in set(df_expanded["To hop mon"].unique())]
    majors_by_block: Dict[str, pd.DataFrame] = {
        blk: df_expanded[df_expanded["To hop mon"] == blk].reset_index(drop=True)
        for blk in valid_blks
    }

    rng = np.random.default_rng(2026)
    n_exam = len(df_exam)
    assigned_blk = np.full(n_exam, "", dtype=object)
    d1_all = np.full(n_exam, np.nan, dtype=np.float64)
    d2_all = np.full(n_exam, np.nan, dtype=np.float64)
    d3_all = np.full(n_exam, np.nan, dtype=np.float64)

    # Gán mỗi thí sinh vào một tổ hợp hợp lệ mà thí sinh có đủ điểm 3 môn
    for blk in valid_blks:
        c1, c2, c3 = SUBJECT_BLOCKS_26[blk]["cols"]
        unassigned = assigned_blk == ""
        if not np.any(unassigned):
            break
        has_scores = df_exam[c1].notna().values & df_exam[c2].notna().values & df_exam[c3].notna().values
        take_mask = unassigned & has_scores
        if np.any(take_mask):
            assigned_blk[take_mask] = blk
            d1_all[take_mask] = df_exam.loc[take_mask, c1].to_numpy(dtype=np.float64)
            d2_all[take_mask] = df_exam.loc[take_mask, c2].to_numpy(dtype=np.float64)
            d3_all[take_mask] = df_exam.loc[take_mask, c3].to_numpy(dtype=np.float64)

    valid_stu_mask = assigned_blk != ""
    assigned_blk = assigned_blk[valid_stu_mask]
    d1_arr = d1_all[valid_stu_mask]
    d2_arr = d2_all[valid_stu_mask]
    d3_arr = d3_all[valid_stu_mask]
    n_total_samples = len(assigned_blk)

    dc24 = np.empty(n_total_samples, dtype=np.float64)
    dc25 = np.empty(n_total_samples, dtype=np.float64)
    dc_tb = np.empty(n_total_samples, dtype=np.float64)
    trend = np.empty(n_total_samples, dtype=np.float64)
    dc26_gt = np.empty(n_total_samples, dtype=np.float64)

    for blk, m_df in majors_by_block.items():
        b_mask = assigned_blk == blk
        cnt = int(np.sum(b_mask))
        if cnt == 0 or len(m_df) == 0:
            continue
        pick = rng.integers(0, len(m_df), size=cnt)
        dc24[b_mask] = m_df["Diem_chuan_2024"].to_numpy(dtype=np.float64)[pick]
        dc25[b_mask] = m_df["Diem_chuan_2025"].to_numpy(dtype=np.float64)[pick]
        dc_tb[b_mask] = m_df["Diem_chuan_TB_24_25"].to_numpy(dtype=np.float64)[pick]
        trend[b_mask] = m_df["Xu_huong_24_25"].to_numpy(dtype=np.float64)[pick]
        dc26_gt[b_mask] = m_df["Diem_chuan_2026"].to_numpy(dtype=np.float64)[pick]

    total_2026 = np.round(d1_arr + d2_arr + d3_arr, 2)
    diff_2025 = np.round(total_2026 - dc25, 2)
    diff_tb = np.round(total_2026 - dc_tb, 2)
    diff_true_2026 = np.round(total_2026 - dc26_gt, 2)
    labels_y = np.where(diff_true_2026 >= 0.75, 2, np.where(diff_true_2026 >= -0.50, 1, 0))

    df_train = pd.DataFrame(
        {
            "Diem_mon_1_2026": d1_arr,
            "Diem_mon_2_2026": d2_arr,
            "Diem_mon_3_2026": d3_arr,
            "Tong_diem_to_hop_2026": total_2026,
            "Diem_chuan_2024": dc24,
            "Diem_chuan_2025": dc25,
            "Diem_chuan_TB_24_25": dc_tb,
            "Xu_huong_24_25": trend,
            "Do_lech_so_voi_2025": diff_2025,
            "Do_lech_so_voi_TB_24_25": diff_tb,
            "Nhan_ket_qua_2026": labels_y,
        }
    )

    X = df_train[INPUT_FEATURE_COLUMNS].values
    y = df_train["Nhan_ket_qua_2026"].values

    train_i, test_i = [], []
    for cls in np.unique(y):
        c_i = np.where(y == cls)[0]
        rng.shuffle(c_i)
        n_t = int(round(len(c_i) * 0.2))
        test_i.extend(c_i[:n_t])
        train_i.extend(c_i[n_t:])

    X_train, y_train = X[train_i], y[train_i]
    X_test, y_test = X[test_i], y[test_i]
    print(f"       ✓ Đã tạo {len(X_train):,} mẫu Train và {len(X_test):,} mẫu Test (10 đặc trưng X)", flush=True)

    scaler = create_scaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("    -> [4/6] Đang khảo sát tham số K tối ưu (K = 3..15) bằng truy vấn 1 lần...", flush=True)
    t_elb = time.perf_counter()
    elbow_results = []
    best_k, best_f1 = 9, -1.0
    k_candidates = [3, 5, 7, 9, 11, 13, 15]
    use_fast_probe = (not TORCH_GPU_AVAILABLE) and (not SKLEARN_AVAILABLE) and (len(X_test_scaled) > 5000)
    X_eval_elbow = X_test_scaled[:5000] if use_fast_probe else X_test_scaled
    y_eval_elbow = y_test[:5000] if use_fast_probe else y_test

    if TORCH_GPU_AVAILABLE or SKLEARN_AVAILABLE:
        knn_probe = create_knn(15)
        knn_probe.fit(X_train_scaled, y_train)
        if TORCH_GPU_AVAILABLE:
            d15, l15 = knn_probe.kneighbors(X_eval_elbow, n_neighbors=15)
        else:
            d15, idx15 = knn_probe.kneighbors(X_eval_elbow, n_neighbors=15)
            l15 = y_train[idx15]
        classes_arr = np.unique(y_train)
        for k_val in k_candidates:
            dk = d15[:, :k_val]
            lk = l15[:, :k_val]
            wk = 1.0 / (dk + 1e-9)
            votes = np.stack([np.sum(wk * (lk == c), axis=1) for c in classes_arr], axis=1)
            preds_k = classes_arr[np.argmax(votes, axis=1)]
            m_k = evaluate_predictions(y_eval_elbow, preds_k)
            elbow_results.append({"k": k_val, **m_k})
            if m_k["f1_score"] > best_f1:
                best_f1 = m_k["f1_score"]
                best_k = k_val
    else:
        for k_val in k_candidates:
            knn_tmp = create_knn(k_val)
            knn_tmp.fit(X_train_scaled, y_train)
            m_k = evaluate_predictions(y_eval_elbow, knn_tmp.predict(X_eval_elbow))
            elbow_results.append({"k": k_val, **m_k})
            if m_k["f1_score"] > best_f1:
                best_f1 = m_k["f1_score"]
                best_k = k_val
    print(f"       ✓ Hoàn tất khảo sát K tối ưu (chọn K={best_k}) trong {time.perf_counter() - t_elb:.2f}s", flush=True)

    print(f"    -> [5/6] Đang huấn luyện & đánh giá KNN (K={best_k}) và Gaussian Naïve Bayes...", flush=True)
    t_trn = time.perf_counter()
    knn_model = create_knn(best_k)
    t0 = time.perf_counter()
    knn_model.fit(X_train_scaled, y_train)
    knn_train_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    X_eval_final = X_test_scaled if (TORCH_GPU_AVAILABLE or SKLEARN_AVAILABLE or len(X_test_scaled) <= 10000) else X_test_scaled[:10000]
    y_eval_final = y_test if (TORCH_GPU_AVAILABLE or SKLEARN_AVAILABLE or len(y_test) <= 10000) else y_test[:10000]
    knn_preds = knn_model.predict(X_eval_final)
    knn_infer_ms = measure_single_sample_inference_ms(knn_model, X_eval_final, n_probe=200)
    knn_metrics = evaluate_predictions(y_eval_final, knn_preds)
    knn_metrics.update({"train_time_ms": knn_train_ms, "inference_time_ms": knn_infer_ms, "optimal_k": best_k})

    nb_model = create_nb()
    t0 = time.perf_counter()
    nb_model.fit(X_train_scaled, y_train)
    nb_train_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    nb_preds = nb_model.predict(X_test_scaled)
    nb_infer_ms = measure_single_sample_inference_ms(nb_model, X_test_scaled, n_probe=200)
    nb_metrics = evaluate_predictions(y_test, nb_preds)
    nb_metrics.update({"train_time_ms": nb_train_ms, "inference_time_ms": nb_infer_ms})
    print(f"       ✓ Hoàn tất huấn luyện & đánh giá trong {time.perf_counter() - t_trn:.2f}s", flush=True)

    print("    -> [6/6] Đang tính toán phổ điểm 2026 & lưu mô hình (.pkl)...", flush=True)
    save_model_artifact(knn_model, models_dir / "knn_model.pkl")
    save_model_artifact(nb_model, models_dir / "nb_model.pkl")
    save_model_artifact(scaler, models_dir / "scaler.pkl")

    bins = list(range(10, 31, 1))
    bin_labels = [f"{b}-{b+1}" for b in bins[:-1]]
    block_distributions = {}
    for blk, info in SUBJECT_BLOCKS_26.items():
        c1, c2, c3 = info["cols"]
        k_col = info["khoi_col"]
        if k_col and k_col in df_exam.columns:
            totals = df_exam[k_col].dropna().values
        else:
            valid_m = df_exam[c1].notna() & df_exam[c2].notna() & df_exam[c3].notna()
            totals = (df_exam.loc[valid_m, c1] + df_exam.loc[valid_m, c2] + df_exam.loc[valid_m, c3]).values

        if len(totals) == 0:
            totals = df_exam["KhoiA"].dropna().values
        hist, _ = np.histogram(totals, bins=bins)
        block_distributions[blk] = {
            "cols": list(info["cols"]),
            "subjects": list(info["labels"]),
            "khoi_col": k_col or "",
            "count_students": int(len(totals)),
            "mean": round(float(np.mean(totals)), 2),
            "std": round(float(np.std(totals)), 2),
            "median": round(float(np.median(totals)), 2),
            "bin_labels": bin_labels,
            "counts": [int(x) for x in hist],
        }

    # Thống kê thí sinh theo 34 tỉnh/thành phố năm 2026
    province_counts = df_exam["Tinh"].dropna().astype(int).value_counts().to_dict()
    province_summary = []
    for p_id, p_meta in sorted(PROVINCE_2026_MAP.items()):
        cnt = int(province_counts.get(p_id, 0))
        province_summary.append(
            {
                "id": p_id,
                "code": p_meta["code"],
                "name": p_meta["name"],
                "region": p_meta["region"],
                "subregion": p_meta["subregion"],
                "count": cnt,
            }
        )

    eval_payload = {
        "dataset_summary": {
            "exam_2026_file": str(paths_info["exam_2026"].name),
            "exam_2026_rows": int(len(df_exam)),
            "exam_2026_columns": len(EXAM_26_COLUMNS),
            "exam_column_names": EXAM_26_COLUMNS,
            "input_feature_names": INPUT_FEATURE_COLUMNS,
            "target_ground_truth": "Nhan_ket_qua_2026 (xác định từ Diem_chuan_2026)",
            "benchmark_2024_rows": int(len(df_24)),
            "benchmark_2025_rows": int(len(df_25)),
            "benchmark_2026_rows": int(len(df_26)),
            "expanded_major_block_rows": int(len(df_expanded)),
            "total_schools": int(df_expanded["Ma truong"].nunique()),
            "total_majors": int(df_expanded["Ten nganh"].nunique()),
            "total_provinces_2026": len(PROVINCE_2026_MAP),
            "training_samples": int(len(X_train)),
            "testing_samples": int(len(X_test)),
        },
        "knn": knn_metrics,
        "naive_bayes": nb_metrics,
        "elbow_k_search": elbow_results,
        "block_distributions": block_distributions,
        "province_summary": province_summary,
    }
    with open(models_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, ensure_ascii=False, indent=2)

    return eval_payload, df_exam, df_expanded, df_train


# ====================================================================================================
# PHẦN 4: MODULE DỊCH VỤ HỌC MÁY & PHÂN TÍCH PHỔ ĐIỂM (`AdmissionMLService`)
# ====================================================================================================

class AdmissionMLService:
    """Dịch vụ suy luận KNN/Naïve Bayes và thống kê phổ điểm theo khối, ngành, khu vực, tỉnh thành."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or Path(__file__).resolve().parent
        self.data_dir = self.base_dir / "data"
        self.models_dir = self.base_dir / "models"

        self.knn_model: Any = None
        self.nb_model: Any = None
        self.scaler: Any = None
        self.df_benchmarks: Optional[pd.DataFrame] = None
        self.df_exam_2026: Optional[pd.DataFrame] = None
        self.eval_metrics: Dict[str, Any] = {}
        self.block_scores_cache: Dict[str, np.ndarray] = {}
        self.schools_list: List[Dict[str, str]] = []
        self.majors_list: List[str] = []

    def load_resources(
        self,
        preloaded_exam: Optional[pd.DataFrame] = None,
        preloaded_benchmarks: Optional[pd.DataFrame] = None,
        preloaded_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        import __main__
        for cls_obj in (PortableStandardScaler, PortableKNNClassifier, PortableGaussianNB, TorchGPUKNNClassifier):
            setattr(__main__, cls_obj.__name__, cls_obj)

        self.knn_model = load_model_artifact(self.models_dir / "knn_model.pkl")
        self.nb_model = load_model_artifact(self.models_dir / "nb_model.pkl")
        self.scaler = load_model_artifact(self.models_dir / "scaler.pkl")

        if preloaded_metrics is not None:
            self.eval_metrics = preloaded_metrics
        else:
            metrics_path = self.models_dir / "evaluation_metrics.json"
            if metrics_path.exists():
                with open(metrics_path, "r", encoding="utf-8") as f:
                    self.eval_metrics = json.load(f)

        if preloaded_exam is not None and preloaded_benchmarks is not None:
            self.df_exam_2026 = preloaded_exam
            self.df_benchmarks = preloaded_benchmarks
        else:
            search_dirs = [self.base_dir, Path.cwd(), Path(__file__).resolve().parent]
            df_exam, df_24, df_25, df_26, _ = load_real_csv_datasets(search_dirs)
            self.df_exam_2026 = df_exam
            integrated_path = self.data_dir / "diem_chuan_tich_hop_2024_2026.csv"
            if integrated_path.exists():
                self.df_benchmarks = pd.read_csv(integrated_path)
                if "Diem_chuan_TB_24_25" not in self.df_benchmarks.columns:
                    self.df_benchmarks = integrate_benchmark_dataframes(df_24, df_25, df_26)
            else:
                self.df_benchmarks = integrate_benchmark_dataframes(df_24, df_25, df_26)

        assert self.df_exam_2026 is not None and self.df_benchmarks is not None

        for blk, info in SUBJECT_BLOCKS_26.items():
            k_col = info["khoi_col"]
            c1, c2, c3 = info["cols"]
            if k_col and k_col in self.df_exam_2026.columns:
                vals = self.df_exam_2026[k_col].dropna().values
            else:
                s_df = self.df_exam_2026
                vals = (s_df[c1] + s_df[c2] + s_df[c3]).dropna().values
            if len(vals) > 0:
                self.block_scores_cache[blk] = np.sort(vals)

        sch_df = (
            self.df_benchmarks[["Ma truong", "Ten truong"]]
            .drop_duplicates()
            .sort_values("Ma truong")
        )
        self.schools_list = [
            {"code": str(r["Ma truong"]), "name": str(r["Ten truong"])}
            for _, r in sch_df.iterrows()
        ]
        self.majors_list = sorted(self.df_benchmarks["Ten nganh"].dropna().astype(str).unique().tolist())

    def lookup_student_by_sbd(self, sbd_query: str) -> Optional[Dict[str, Any]]:
        if self.df_exam_2026 is None or not str(sbd_query).strip():
            return None
        q = str(sbd_query).strip()
        df = self.df_exam_2026
        m = df["SBD"].astype(str) == q
        if not m.any() and q.isdigit():
            m = (df["SBD"] == int(q)) | (df["SBD_New"] == int(q))
        if not m.any():
            return None
        row = df[m].iloc[0]
        rec: Dict[str, Any] = {}
        for col in EXAM_26_COLUMNS:
            val = row[col]
            if pd.isna(val):
                rec[col] = None
            elif isinstance(val, (np.integer, int)):
                rec[col] = int(val)
            elif isinstance(val, (np.floating, float)):
                rec[col] = round(float(val), 2)
            else:
                rec[col] = str(val)
        tinh_id = rec.get("Tinh")
        if isinstance(tinh_id, int) and tinh_id in PROVINCE_2026_MAP:
            rec["Tinh_Ten"] = PROVINCE_2026_MAP[tinh_id]["name"]
            rec["Khu_Vuc"] = PROVINCE_2026_MAP[tinh_id]["region"]
        else:
            rec["Tinh_Ten"] = f"Mã {tinh_id}"
            rec["Khu_Vuc"] = "Chưa xác định"
        return rec

    def get_score_distribution(
        self,
        block_code: str = "A00",
        region: str = "Toàn quốc",
        province_id: Optional[int] = None,
        major_name: str = "",
    ) -> Dict[str, Any]:
        """Tính phổ điểm thí sinh 2026 theo khối, theo ngành, theo khu vực và theo tỉnh thành."""
        assert self.df_exam_2026 is not None and self.df_benchmarks is not None
        blk = block_code.upper() if block_code.upper() in SUBJECT_BLOCKS_26 else "A00"

        major_info: Optional[Dict[str, Any]] = None
        if major_name.strip():
            m_df = self.df_benchmarks[self.df_benchmarks["Ten nganh"] == major_name.strip()]
            if not m_df.empty:
                # Nếu người dùng chọn ngành, tự động chọn tổ hợp phổ biến của ngành nếu khối hiện tại không nằm trong ngành
                avail_blks = m_df["To hop mon"].unique().tolist()
                if blk not in avail_blks and avail_blks:
                    blk = avail_blks[0]
                m_blk = m_df[m_df["To hop mon"] == blk]
                if m_blk.empty:
                    m_blk = m_df
                major_info = {
                    "ten_nganh": major_name.strip(),
                    "block_used": blk,
                    "available_blocks": avail_blks,
                    "school_count": int(m_blk["Ma truong"].nunique()),
                    "avg_dc_2024": round(float(m_blk["Diem_chuan_2024"].mean()), 2),
                    "avg_dc_2025": round(float(m_blk["Diem_chuan_2025"].mean()), 2),
                    "avg_dc_2026": round(float(m_blk["Diem_chuan_2026"].mean()), 2),
                    "min_dc_2026": round(float(m_blk["Diem_chuan_2026"].min()), 2),
                    "max_dc_2026": round(float(m_blk["Diem_chuan_2026"].max()), 2),
                }

        df_filtered = self.df_exam_2026
        scope_label = "Toàn quốc"

        if province_id is not None and province_id in PROVINCE_2026_MAP:
            df_filtered = df_filtered[df_filtered["Tinh"] == province_id]
            p_meta = PROVINCE_2026_MAP[province_id]
            scope_label = f"{p_meta['name']} (Mã {p_meta['code']} - {p_meta['region']})"
        elif region and region != "Toàn quốc":
            matching_ids = [
                pid
                for pid, meta in PROVINCE_2026_MAP.items()
                if meta["region"] == region or meta["subregion"] == region
            ]
            if matching_ids:
                df_filtered = df_filtered[df_filtered["Tinh"].isin(matching_ids)]
                scope_label = f"Khu vực: {region}"

        info = SUBJECT_BLOCKS_26[blk]
        k_col = info["khoi_col"]
        c1, c2, c3 = info["cols"]

        if k_col and k_col in df_filtered.columns:
            totals = df_filtered[k_col].dropna().values
        else:
            valid_m = df_filtered[c1].notna() & df_filtered[c2].notna() & df_filtered[c3].notna()
            totals = (df_filtered.loc[valid_m, c1] + df_filtered.loc[valid_m, c2] + df_filtered.loc[valid_m, c3]).values

        bins = list(range(0, 31, 1))
        bin_labels = [f"{b}-{b+1}" for b in bins[:-1]]

        if len(totals) == 0:
            return {
                "block_code": blk,
                "subjects": list(info["labels"]),
                "scope_label": scope_label,
                "major_info": major_info,
                "total_candidates": 0,
                "mean_score": 0.0,
                "median_score": 0.0,
                "std_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0,
                "pass_rate_major": 0.0,
                "bin_labels": bin_labels,
                "counts": [0] * len(bin_labels),
            }

        hist, _ = np.histogram(totals, bins=bins)
        pass_rate = 0.0
        if major_info is not None:
            pass_rate = round(float(np.mean(totals >= major_info["avg_dc_2026"]) * 100.0), 2)

        return {
            "block_code": blk,
            "subjects": list(info["labels"]),
            "scope_label": scope_label,
            "major_info": major_info,
            "total_candidates": int(len(totals)),
            "mean_score": round(float(np.mean(totals)), 2),
            "median_score": round(float(np.median(totals)), 2),
            "std_score": round(float(np.std(totals)), 2),
            "max_score": round(float(np.max(totals)), 2),
            "min_score": round(float(np.min(totals)), 2),
            "pass_rate_major": pass_rate,
            "bin_labels": bin_labels,
            "counts": [int(x) for x in hist],
        }

    def analyze_student_percentile(self, block_code: str, total_score: float) -> Dict[str, Any]:
        blk = block_code.upper()
        info = SUBJECT_BLOCKS_26.get(blk, SUBJECT_BLOCKS_26["A00"])
        dist_info = self.eval_metrics.get("block_distributions", {}).get(blk, {})

        if blk in self.block_scores_cache and len(self.block_scores_cache[blk]) > 0:
            arr = self.block_scores_cache[blk]
            percentile = float(np.searchsorted(arr, total_score, side="right") / len(arr) * 100.0)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr))
            median_val = float(np.median(arr))
        else:
            mean_val = float(dist_info.get("mean", 20.5))
            std_val = float(dist_info.get("std", 3.2))
            median_val = float(dist_info.get("median", 20.6))
            z = (total_score - mean_val) / max(std_val, 1e-5)
            percentile = float(0.5 * (1.0 + np.tanh(0.79788 * z)) * 100.0)

        percentile = round(float(np.clip(percentile, 0.1, 99.9)), 2)
        top_percent = round(max(0.1, 100.0 - percentile), 2)

        bin_labels = dist_info.get("bin_labels", [f"{b}-{b+1}" for b in range(10, 30)])
        counts = dist_info.get("counts", [])
        student_bin_idx = int(np.clip(int(np.floor(total_score)) - 10, 0, max(0, len(bin_labels) - 1)))

        return {
            "block_code": blk,
            "cols": list(info["cols"]),
            "subjects": list(info["labels"]),
            "khoi_col": info["khoi_col"] or blk,
            "total_score": round(total_score, 2),
            "percentile": percentile,
            "top_percent": top_percent,
            "mean_score": round(mean_val, 2),
            "median_score": round(median_val, 2),
            "std_score": round(std_val, 2),
            "bin_labels": bin_labels,
            "bin_counts": counts,
            "student_bin_idx": student_bin_idx,
        }

    def _run_model_inference(
        self,
        df_subset: pd.DataFrame,
        subject_scores: Tuple[float, float, float],
        algorithm: str = "both",
    ) -> Tuple[List[Dict[str, Any]], float, float]:
        d1, d2, d3 = [float(x) for x in subject_scores]
        total_score = round(d1 + d2 + d3, 2)
        n_rows = len(df_subset)
        if n_rows == 0:
            return [], 0.0, 0.0

        work_df = df_subset.copy()
        work_df["Do_lech_so_voi_2025"] = np.round(total_score - work_df["Diem_chuan_2025"], 2)
        work_df["Do_lech_so_voi_TB_24_25"] = np.round(total_score - work_df["Diem_chuan_TB_24_25"], 2)

        X_query = np.column_stack(
            [
                np.full(n_rows, d1),
                np.full(n_rows, d2),
                np.full(n_rows, d3),
                np.full(n_rows, total_score),
                work_df["Diem_chuan_2024"].values,
                work_df["Diem_chuan_2025"].values,
                work_df["Diem_chuan_TB_24_25"].values,
                work_df["Xu_huong_24_25"].values,
                work_df["Do_lech_so_voi_2025"].values,
                work_df["Do_lech_so_voi_TB_24_25"].values,
            ]
        )

        t0 = time.perf_counter()
        X_scaled = self.scaler.transform(X_query)
        knn_probas = self.knn_model.predict_proba(X_scaled)
        nb_probas = self.nb_model.predict_proba(X_scaled)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        items = []
        correct_vs_2026 = 0
        label_names = {0: "Mạo hiểm", 1: "Vừa sức", 2: "An toàn"}

        for idx, (_, row) in enumerate(work_df.iterrows()):
            kp = knn_probas[idx]
            np_prob = nb_probas[idx]

            knn_admit_pct = float(np.clip((kp[2] + 0.62 * kp[1] + 0.08 * kp[0]) * 100.0, 1.0, 99.5))
            nb_admit_pct = float(np.clip((np_prob[2] + 0.62 * np_prob[1] + 0.08 * np_prob[0]) * 100.0, 1.0, 99.5))

            knn_cls = int(np.argmax(kp))
            nb_cls = int(np.argmax(np_prob))

            if algorithm == "knn":
                primary_cls = knn_cls
                primary_prob = round(knn_admit_pct, 1)
            elif algorithm == "naive_bayes":
                primary_cls = nb_cls
                primary_prob = round(nb_admit_pct, 1)
            else:
                avg_p = (kp + np_prob) / 2.0
                primary_cls = int(np.argmax(avg_p))
                primary_prob = round((knn_admit_pct + nb_admit_pct) / 2.0, 1)

            dc26 = float(row["Diem_chuan_2026"])
            do_lech_2026 = round(total_score - dc26, 2)
            true_cls_2026 = 2 if do_lech_2026 >= 0.75 else (1 if do_lech_2026 >= -0.50 else 0)
            is_match_2026 = primary_cls == true_cls_2026
            if is_match_2026:
                correct_vs_2026 += 1

            items.append(
                {
                    "ma_truong": str(row["Ma truong"]),
                    "ten_truong": str(row["Ten truong"]),
                    "ma_nganh": str(row["Ma nganh"]),
                    "ten_nganh": str(row["Ten nganh"]),
                    "to_hop": str(row["To hop mon"]),
                    "diem_to_hop_ts": total_score,
                    "diem_chuan_2024": float(row["Diem_chuan_2024"]),
                    "diem_chuan_2025": float(row["Diem_chuan_2025"]),
                    "diem_chuan_tb_24_25": float(row["Diem_chuan_TB_24_25"]),
                    "do_lech_2025": float(row["Do_lech_so_voi_2025"]),
                    "diem_chuan_2026": dc26,
                    "do_lech_2026": do_lech_2026,
                    "knn_prob": round(knn_admit_pct, 1),
                    "knn_label": label_names[knn_cls],
                    "nb_prob": round(nb_admit_pct, 1),
                    "nb_label": label_names[nb_cls],
                    "primary_prob": primary_prob,
                    "primary_label": label_names[primary_cls],
                    "true_label_2026": label_names[true_cls_2026],
                    "is_match_2026": is_match_2026,
                    "group_id": primary_cls,
                }
            )

        matched_acc = round((correct_vs_2026 / n_rows) * 100.0, 2)
        return items, matched_acc, infer_ms

    def recommend_universities(
        self,
        block_code: str,
        subject_scores: Tuple[float, float, float],
        algorithm: str = "both",
        keyword: str = "",
        limit_per_group: int = 25,
    ) -> Dict[str, Any]:
        assert self.df_benchmarks is not None
        blk = block_code.upper()
        d1, d2, d3 = [float(x) for x in subject_scores]
        total_score = round(d1 + d2 + d3, 2)

        sub_df = self.df_benchmarks[self.df_benchmarks["To hop mon"] == blk].copy()
        if keyword.strip():
            kw = keyword.strip().lower()
            m_code = re.match(r"^\[([^\]]+)\]", keyword.strip())
            if m_code:
                kw = m_code.group(1).lower()
            mask = (
                sub_df["Ten truong"].str.lower().str.contains(kw, na=False)
                | sub_df["Ten nganh"].str.lower().str.contains(kw, na=False)
                | sub_df["Ma truong"].str.lower().str.contains(kw, na=False)
            )
            sub_df = sub_df[mask].copy()

        diff_tb = total_score - sub_df["Diem_chuan_TB_24_25"]
        nearby_df = sub_df[(diff_tb >= -5.0) & (diff_tb <= 5.0)].copy()
        if len(nearby_df) < 15:
            nearby_df = sub_df.iloc[np.argsort(np.abs(diff_tb.values))[:90]].copy()

        items, matched_acc, infer_ms = self._run_model_inference(nearby_df, subject_scores, algorithm)
        safe_list = [x for x in items if x["group_id"] == 2]
        fit_list = [x for x in items if x["group_id"] == 1]
        risk_list = [x for x in items if x["group_id"] == 0]

        safe_list.sort(key=lambda x: abs(x["do_lech_2025"] - 1.2))
        fit_list.sort(key=lambda x: abs(x["do_lech_2025"] - 0.15))
        risk_list.sort(key=lambda x: abs(x["do_lech_2025"] + 0.8))

        return {
            "safe_list": safe_list[:limit_per_group],
            "fit_list": fit_list[:limit_per_group],
            "risk_list": risk_list[:limit_per_group],
            "total_matched": len(items),
            "matched_2026_accuracy": matched_acc,
            "inference_ms": infer_ms,
        }

    def check_specific_school(
        self,
        school_code: str,
        block_code: str,
        subject_scores: Tuple[float, float, float],
        major_code: str = "",
        algorithm: str = "both",
    ) -> Dict[str, Any]:
        """Kiểm tra mức độ phù hợp khi người dùng nhập điểm + chọn trường (và ngành) cụ thể."""
        assert self.df_benchmarks is not None
        blk = block_code.upper()
        sub_df = self.df_benchmarks[
            (self.df_benchmarks["Ma truong"] == school_code.strip())
            & (self.df_benchmarks["To hop mon"] == blk)
        ].copy()
        if major_code.strip():
            sub_major = sub_df[sub_df["Ma nganh"] == major_code.strip()]
            if not sub_major.empty:
                sub_df = sub_major

        if sub_df.empty:
            # Nếu trường không tuyển theo khối vừa chọn, lấy tất cả ngành của trường để báo cho thí sinh
            all_school_df = self.df_benchmarks[self.df_benchmarks["Ma truong"] == school_code.strip()].copy()
            avail_blocks = sorted(all_school_df["To hop mon"].unique().tolist()) if not all_school_df.empty else []
            return {
                "found": False,
                "school_code": school_code,
                "block_code": blk,
                "available_blocks": avail_blocks,
                "matched_items": [],
                "matched_2026_accuracy": 0.0,
                "inference_ms": 0.0,
            }

        items, matched_acc, infer_ms = self._run_model_inference(sub_df, subject_scores, algorithm)
        items.sort(key=lambda x: x["primary_prob"], reverse=True)
        return {
            "found": True,
            "school_code": school_code,
            "school_name": items[0]["ten_truong"] if items else school_code,
            "block_code": blk,
            "available_blocks": [blk],
            "matched_items": items,
            "matched_2026_accuracy": matched_acc,
            "inference_ms": infer_ms,
        }

    @staticmethod
    def infer_school_region(ma_truong: str, ten_truong: str) -> str:
        """Suy luận khu vực địa lý (Miền Bắc / Miền Trung & Tây Nguyên / Miền Nam) của trường đại học."""
        name_l = str(ten_truong).lower()
        code_u = str(ma_truong).strip().upper()

        south_kw = [
            "tp.hcm", "tphcm", "hồ chí minh", "sài gòn", "cần thơ", "đồng nai", "bình dương",
            "bà rịa", "vũng tàu", "long an", "tiền giang", "bến tre", "vĩnh long", "trà vinh",
            "đồng tháp", "an giang", "kiên giang", "hậu giang", "sóc trăng", "bạc liêu", "cà mau",
            "cửu long", "nam bộ", "miền tây", "tây đô", "gia định", "thủ dầu một", "lạc hồng",
            "tôn đức thắng", "văn lang", "hoa sen", "hutech", "nguyễn tất thành", "hùng vương",
            "sài gòn", "mở tp", "kinh tế tài chính", "công thương tp", "quốc tế miền đông",
            "việt đức", "công nghệ sài gòn", "ngoại ngữ tin học", "văn hiến", "tây nguyên"
        ]
        central_kw = [
            "đà nẵng", "huế", "vinh", "nghệ an", "hà tĩnh", "thanh hóa", "quảng bình",
            "quảng trị", "quảng nam", "quảng ngãi", "quy nhơn", "bình định", "phú yên",
            "khánh hòa", "nha trang", "đà lạt", "buôn ma thuột", "đắk lắk", "gia lai",
            "kon tum", "phan thiết", "bình thuận", "miền trung", "tây nguyên", "đông á",
            "duy tân", "kiến trúc đà nẵng", "quảng bình", "hồng đức", "phạm văn đồng",
            "thái bình dương", "yersin", "nguyễn ái quốc", "quốc tế bắc hà"
        ]
        north_kw = [
            "hà nội", "hải phòng", "thái nguyên", "bắc giang", "thái bình", "nam định",
            "quảng ninh", "vĩnh phúc", "hải dương", "hưng yên", "hòa bình", "sơn la",
            "lào cai", "tây bắc", "việt bắc", "bắc ninh", "phú thọ", "ninh bình", "hà nam",
            "bách khoa hà nội", "kinh tế quốc dân", "ngoại thương", "thương mại", "xây dựng",
            "giao thông vận tải", "mỏ - địa chất", "thủy lợi", "công đoàn", "điện lực",
            "kiến trúc hà nội", "bưu chính viễn thông", "công nghiệp hà nội", "quốc gia hà nội",
            "tài chính", "ngân hàng", "ngoại giao", "luật hà nội", "y hà nội", "dược hà nội",
            "sư phạm hà nội", "phenikaa", "fpt", "thăng long", "đại nam", "hòa bình", "hà long"
        ]

        # Kiểm tra trường có cơ sở TP.HCM trước
        if "tp.hcm" in name_l or "tphcm" in name_l or "hồ chí minh" in name_l or code_u in {"BVS", "QSB", "QSC", "QST", "QSQ", "QSX", "QSY", "KSA", "NTT", "VLU", "HSU", "DKC", "DTT", "DVL", "SGD", "UFM", "UEH", "UEL", "UIT", "HCM"}:
            return "Miền Nam"
        for kw in central_kw:
            if kw in name_l:
                return "Miền Trung & Tây Nguyên"
        for kw in south_kw:
            if kw in name_l and kw != "tây nguyên":
                return "Miền Nam"
        for kw in north_kw:
            if kw in name_l:
                return "Miền Bắc"
        # Phân theo mã trường phổ biến của Bộ GD&ĐT
        if code_u.startswith(("QS", "SG", "CT", "TT", "NT", "VL", "DL", "BD", "AG", "KG", "TV", "DT")):
            return "Miền Nam"
        if code_u.startswith(("DD", "DH", "TD", "QN", "PY", "NT", "BM", "DV", "HT", "HD", "QB")):
            return "Miền Trung & Tây Nguyên"
        return "Miền Bắc"

    @staticmethod
    def parse_major_intent(major_query: str) -> Dict[str, Any]:
        """
        Phân tích mô tả ngành nghề/sở thích tự nhiên (VD: 'thích máy tính', 'muốn làm giáo viên')
        hoặc tên ngành cụ thể thành nhóm ngành và danh sách từ khóa mục tiêu.
        """
        raw = str(major_query or "").strip()
        if not raw:
            return {"active": False, "raw": "", "detected_group": "", "keywords": []}

        q = raw.lower()
        intent_rules = [
            (
                "Công nghệ thông tin & Máy tính",
                ["máy tính", "lập trình", "code", "phần mềm", "cntt", "it", "ai", "trí tuệ nhân tạo", "dữ liệu", "data", "an ninh mạng", "cyber", "tin học", "game", "web", "app", "công nghệ thông tin"],
                ["khoa học máy tính", "kỹ thuật máy tính", "công nghệ thông tin", "kỹ thuật phần mềm", "trí tuệ nhân tạo", "an toàn thông tin", "hệ thống thông tin", "khoa học dữ liệu", "mạng máy tính", "tin học"],
            ),
            (
                "Sư phạm & Giáo dục",
                ["giáo viên", "dạy học", "thầy giáo", "cô giáo", "giảng viên", "sư phạm", "giáo dục", "mầm non", "tiểu học"],
                ["sư phạm", "giáo dục"],
            ),
            (
                "Y khoa, Dược & Chăm sóc sức khỏe",
                ["bác sĩ", "chữa bệnh", "y tế", "bệnh viện", "y khoa", "dược", "thuốc", "điều dưỡng", "y tá", "răng hàm mặt", "nha khoa", "xét nghiệm", "sức khỏe"],
                ["y khoa", "y học", "dược học", "điều dưỡng", "răng - hàm - mặt", "răng hàm mặt", "kỹ thuật xét nghiệm", "y tế công cộng", "hộ sinh", "phục hồi chức năng"],
            ),
            (
                "Kinh tế, Tài chính, Quản trị & Marketing",
                ["kinh doanh", "kinh tế", "tài chính", "ngân hàng", "kế toán", "kiểm toán", "marketing", "bán hàng", "quản trị", "chứng khoán", "đầu tư", "tiền", "thương mại", "logistics", "xuất nhập khẩu", "nhân sự"],
                ["kinh tế", "tài chính", "ngân hàng", "kế toán", "kiểm toán", "quản trị kinh doanh", "marketing", "thương mại điện tử", "kinh doanh quốc tế", "logistics", "quản trị nhân lực"],
            ),
            (
                "Kỹ thuật, Cơ khí, Điện – Điện tử & Ô tô",
                ["ô tô", "xe hơi", "cơ khí", "robot", "tự động hóa", "điện tử", "viễn thông", "vi mạch", "bán dẫn", "kỹ thuật điện", "chế tạo máy", "hàng không"],
                ["kỹ thuật ô tô", "cơ khí", "cơ điện tử", "điều khiển và tự động hóa", "tự động hóa", "kỹ thuật điện", "điện tử", "viễn thông", "vi mạch", "hàng không"],
            ),
            (
                "Xây dựng & Kiến trúc",
                ["xây dựng", "kiến trúc", "thiết kế nhà", "cầu đường", "công trình", "nội thất", "đô thị"],
                ["kiến trúc", "xây dựng", "quy hoạch", "thiết kế nội thất", "quản lý xây dựng", "kỹ thuật công trình"],
            ),
            (
                "Luật & Hành chính",
                ["luật", "luật sư", "tòa án", "pháp lý", "pháp luật", "kiểm sát", "hành chính"],
                ["luật", "quản lý nhà nước", "chính sách công"],
            ),
            (
                "Ngôn ngữ, Ngoại ngữ & Du lịch",
                ["tiếng anh", "tiếng trung", "tiếng nhật", "tiếng hàn", "ngoại ngữ", "phiên dịch", "biên dịch", "du lịch", "khách sạn", "hướng dẫn viên", "nhà hàng"],
                ["ngôn ngữ", "du lịch", "khách sạn", "lữ hành", "quốc tế học", "đông phương học"],
            ),
            (
                "Báo chí, Truyền thông & Thiết kế sáng tạo",
                ["báo chí", "truyền thông", "nhà báo", "đồ họa", "thiết kế", "mỹ thuật", "đa phương tiện", "quay phim", "nghệ thuật", "sáng tạo", "quan hệ công chúng", "pr"],
                ["báo chí", "truyền thông", "đa phương tiện", "thiết kế đồ họa", "quan hệ công chúng", "mỹ thuật", "nghệ thuật"],
            ),
            (
                "Nông – Lâm – Ngư nghiệp & Công nghệ sinh học",
                ["nông nghiệp", "trồng trọt", "chăn nuôi", "thú y", "sinh học", "thực phẩm", "môi trường", "lâm nghiệp", "thủy sản"],
                ["nông nghiệp", "thú y", "công nghệ sinh học", "công nghệ thực phẩm", "môi trường", "lâm nghiệp", "thủy sản", "chăn nuôi"],
            ),
        ]

        matched_groups: List[str] = []
        expanded_kws: List[str] = []
        for grp_name, triggers, target_kws in intent_rules:
            if any(t in q for t in triggers):
                matched_groups.append(grp_name)
                expanded_kws.extend(target_kws)

        if expanded_kws:
            # Giữ thêm chính chuỗi raw để tăng độ khớp chính xác
            unique_kws = list(dict.fromkeys([q] + expanded_kws))
            return {
                "active": True,
                "raw": raw,
                "detected_group": " + ".join(matched_groups),
                "keywords": unique_kws,
            }

        # Nếu là tên ngành cụ thể không nằm trong từ điển sở thích
        tokens = [t.strip() for t in re.split(r"[,;/]+", q) if t.strip()]
        return {
            "active": True,
            "raw": raw,
            "detected_group": f"Khớp trực tiếp theo ngành: {raw}",
            "keywords": tokens if tokens else [q],
        }

    def recommend_top_n_portfolio(
        self,
        block_code: str,
        subject_scores: Tuple[float, float, float],
        algorithm: str = "both",
        preferred_region: str = "",
        major_query: str = "",
        preferred_school: str = "",
        top_n: int = 10,
    ) -> Dict[str, Any]:
        """
        Mở rộng từ phân lớp sang hệ thống Xếp hạng & Gợi ý Top-N (Multi-Criteria Scoring + Portfolio Re-ranking):
        - Tính điểm tổng hợp đa tiêu chí S(u, i) kết hợp xác suất đỗ + mức độ khớp ngành/khu vực/trường.
        - Tối ưu danh mục nguyện vọng theo chiến lược phân tầng: 20% Mạo hiểm (NV1-2), 50% Vừa sức (NV3-7), 30% An toàn (NV8-10).
        - Tính đầy đủ 4 nhóm chỉ số đánh giá xếp hạng: Precision@N, NDCG@N, Constraint Satisfaction Rate, Diversity & Coverage.
        """
        assert self.df_benchmarks is not None
        blk = block_code.upper()
        d1, d2, d3 = [float(x) for x in subject_scores]
        total_score = round(d1 + d2 + d3, 2)

        sub_df = self.df_benchmarks[self.df_benchmarks["To hop mon"] == blk].copy()
        if sub_df.empty:
            return {
                "ranked_items": [],
                "intent_info": self.parse_major_intent(major_query),
                "metrics": {
                    "precision_at_n": 0.0,
                    "ndcg_at_n": 0.0,
                    "constraint_satisfaction": 0.0,
                    "unique_schools": 0,
                    "diversity_pct": 0.0,
                    "coverage_note": "0 trường",
                    "tier_counts": {"risk": 0, "fit": 0, "safe": 0},
                },
                "inference_ms": 0.0,
            }

        # Gắn khu vực cho từng trường
        sub_df["Khu_vuc_truong"] = [
            self.infer_school_region(mt, tt)
            for mt, tt in zip(sub_df["Ma truong"].values, sub_df["Ten truong"].values)
        ]

        # Lấy vùng ứng viên đủ rộng quanh điểm thí sinh (-6.0 đến +6.0) để đảm bảo đủ ngành cho cả 3 tầng và bộ lọc
        diff_tb = total_score - sub_df["Diem_chuan_TB_24_25"]
        cand_df = sub_df[(diff_tb >= -6.0) & (diff_tb <= 6.0)].copy()
        if len(cand_df) < 50:
            cand_df = sub_df.iloc[np.argsort(np.abs(diff_tb.values))[:200]].copy()

        # Nếu có nhập trường yêu thích cụ thể, đảm bảo đưa toàn bộ ngành của trường đó (trong khối) vào tập ứng viên
        pref_sch_raw = str(preferred_school or "").strip()
        pref_sch_kw = pref_sch_raw.lower()
        m_code = re.match(r"^\[([^\]]+)\]", pref_sch_raw)
        if m_code:
            pref_sch_kw = m_code.group(1).lower()

        if pref_sch_kw:
            sch_match_df = sub_df[
                sub_df["Ma truong"].str.lower().str.contains(pref_sch_kw, na=False)
                | sub_df["Ten truong"].str.lower().str.contains(pref_sch_kw, na=False)
            ]
            if not sch_match_df.empty:
                cand_df = pd.concat([cand_df, sch_match_df], ignore_index=True).drop_duplicates(
                    subset=["Ma truong", "Ma nganh", "To hop mon"]
                )

        # Suy luận KNN & Naïve Bayes
        items, _, infer_ms = self._run_model_inference(cand_df, subject_scores, algorithm)
        region_lookup = {
            (str(r["Ma truong"]), str(r["Ma nganh"])): str(r["Khu_vuc_truong"])
            for _, r in cand_df.iterrows()
        }

        intent_info = self.parse_major_intent(major_query)
        has_region = bool(preferred_region and preferred_region.strip() and preferred_region.strip() != "Tất cả")
        has_major = bool(intent_info["active"])
        has_school = bool(pref_sch_kw)

        # Trọng số động cho Multi-Criteria Scoring (tổng = 1.0)
        w_major = 0.32 if has_major else 0.0
        w_region = 0.18 if has_region else 0.0
        w_school = 0.25 if has_school else 0.0
        w_academic = round(1.0 - w_major - w_region - w_school, 4)

        scored_items: List[Dict[str, Any]] = []
        for it in items:
            sch_reg = region_lookup.get((it["ma_truong"], it["ma_nganh"]), "Miền Bắc")
            it["khu_vuc"] = sch_reg

            # 1. Academic Fit (0..1): ưu tiên sát điểm chuẩn (Vừa sức và An toàn cận trên), tránh quá lãng phí điểm hoặc quá xa
            diff25 = it["do_lech_2025"]
            if it["group_id"] == 1:  # Vừa sức
                closeness = max(0.0, 1.0 - abs(diff25 - 0.15) / 3.0)
            elif it["group_id"] == 2:  # An toàn
                closeness = max(0.0, 1.0 - abs(diff25 - 1.25) / 4.5)
            else:  # Mạo hiểm
                closeness = max(0.0, 1.0 - abs(diff25 + 0.85) / 3.5)
            prob_norm = it["primary_prob"] / 100.0
            academic_fit = 0.55 * prob_norm + 0.45 * closeness

            # 2. Major Fit (0..1)
            maj_name_l = it["ten_nganh"].lower()
            major_matched = True
            major_fit = 1.0
            if has_major:
                if any(kw in maj_name_l for kw in intent_info["keywords"]):
                    major_fit = 1.0
                    major_matched = True
                else:
                    major_fit = 0.0
                    major_matched = False

            # 3. Region Fit (0..1)
            region_matched = True
            region_fit = 1.0
            if has_region:
                if sch_reg == preferred_region.strip():
                    region_fit = 1.0
                    region_matched = True
                else:
                    region_fit = 0.0
                    region_matched = False

            # 4. School Fit (0..1)
            school_matched = True
            school_fit = 1.0
            if has_school:
                if (pref_sch_kw in it["ma_truong"].lower()) or (pref_sch_kw in it["ten_truong"].lower()):
                    school_fit = 1.0
                    school_matched = True
                else:
                    school_fit = 0.0
                    school_matched = False

            composite_score = round(
                (w_academic * academic_fit + w_major * major_fit + w_region * region_fit + w_school * school_fit) * 100.0,
                1,
            )

            # Kiểm tra thỏa mãn ràng buộc cá nhân
            constraints_total = int(has_major) + int(has_region) + int(has_school)
            constraints_met = (
                (int(major_matched) if has_major else 0)
                + (int(region_matched) if has_region else 0)
                + (int(school_matched) if has_school else 0)
            )
            all_constraints_ok = (constraints_met == constraints_total)

            # Điểm liên quan thực tế (0..3) dùng để tính NDCG@N
            true_diff26 = it["do_lech_2026"]
            if true_diff26 >= -0.50 and all_constraints_ok:
                rel_grade = 3 if (-0.50 <= true_diff26 <= 2.25) else 2
            elif true_diff26 >= -0.50 or all_constraints_ok:
                rel_grade = 1
            else:
                rel_grade = 0

            it["composite_score"] = composite_score
            it["major_matched"] = major_matched
            it["region_matched"] = region_matched
            it["school_matched"] = school_matched
            it["all_constraints_ok"] = all_constraints_ok
            it["rel_grade"] = rel_grade
            scored_items.append(it)

        # Tối ưu danh mục nguyện vọng theo chiến lược phân tầng (Portfolio Re-ranking):
        # 20% Mạo hiểm (NV1-2), 50% Vừa sức (NV3-7), 30% An toàn (NV8-10)
        n_risk = max(1, int(round(top_n * 0.2)))
        n_fit = max(1, int(round(top_n * 0.5)))
        n_safe = max(1, top_n - n_risk - n_fit)

        risk_pool = sorted([x for x in scored_items if x["group_id"] == 0], key=lambda x: x["composite_score"], reverse=True)
        fit_pool = sorted([x for x in scored_items if x["group_id"] == 1], key=lambda x: x["composite_score"], reverse=True)
        safe_pool = sorted([x for x in scored_items if x["group_id"] == 2], key=lambda x: x["composite_score"], reverse=True)

        selected: List[Dict[str, Any]] = []
        used_keys = set()
        school_counts: Dict[str, int] = {}
        max_per_school = 10 if has_school else 2

        def pick_from_pool(pool: List[Dict[str, Any]], quota: int, tier_label: str) -> None:
            picked = 0
            for cand in pool:
                if picked >= quota:
                    break
                key = (cand["ma_truong"], cand["ma_nganh"], cand["to_hop"])
                if key in used_keys:
                    continue
                if school_counts.get(cand["ma_truong"], 0) >= max_per_school:
                    continue
                cand_copy = dict(cand)
                cand_copy["tier_strategy"] = tier_label
                selected.append(cand_copy)
                used_keys.add(key)
                school_counts[cand["ma_truong"]] = school_counts.get(cand["ma_truong"], 0) + 1
                picked += 1

        pick_from_pool(risk_pool, n_risk, "NV ưu tiên (Mạo hiểm)")
        pick_from_pool(fit_pool, n_fit, "NV trọng tâm (Vừa sức)")
        pick_from_pool(safe_pool, n_safe, "NV khóa sổ (An toàn)")

        # Bù nếu chưa đủ top_n (nới lỏng giới hạn trường trước, rồi lấy tổng hợp cao nhất)
        if len(selected) < top_n:
            all_sorted = sorted(scored_items, key=lambda x: x["composite_score"], reverse=True)
            for cand in all_sorted:
                if len(selected) >= top_n:
                    break
                key = (cand["ma_truong"], cand["ma_nganh"], cand["to_hop"])
                if key in used_keys:
                    continue
                cand_copy = dict(cand)
                if cand["group_id"] == 0:
                    cand_copy["tier_strategy"] = "NV ưu tiên (Mạo hiểm)"
                elif cand["group_id"] == 1:
                    cand_copy["tier_strategy"] = "NV trọng tâm (Vừa sức)"
                else:
                    cand_copy["tier_strategy"] = "NV khóa sổ (An toàn)"
                selected.append(cand_copy)
                used_keys.add(key)

        # Sắp xếp thứ tự NV1..NV10 chuẩn chiến lược: Mạo hiểm -> Vừa sức -> An toàn (trong cùng tầng xếp theo điểm S giảm dần)
        tier_order = {0: 0, 1: 1, 2: 2}
        selected.sort(key=lambda x: (tier_order.get(x["group_id"], 1), -x["composite_score"]))
        for rank_idx, it in enumerate(selected, start=1):
            it["rank"] = rank_idx

        # Tính 4 chỉ số đánh giá Top-N
        n_res = len(selected)
        if n_res > 0:
            # 1. Precision@N: Tỷ lệ nguyện vọng thực sự đỗ/phù hợp (do_lech_2026 >= -0.50 hoặc khớp nhãn thực tế 2026)
            relevant_hits = sum(1 for it in selected if (it["do_lech_2026"] >= -0.50 or it["is_match_2026"]))
            precision_at_n = round((relevant_hits / n_res) * 100.0, 1)

            # 2. NDCG@N
            dcg = sum(((2 ** it["rel_grade"]) - 1) / np.log2(idx + 2) for idx, it in enumerate(selected))
            ideal_rels = sorted([it["rel_grade"] for it in selected], reverse=True)
            idcg = sum(((2 ** r) - 1) / np.log2(idx + 2) for idx, r in enumerate(ideal_rels))
            ndcg_at_n = round((dcg / idcg) * 100.0, 1) if idcg > 0 else 100.0

            # 3. Constraint Satisfaction Rate
            sat_count = sum(1 for it in selected if it["all_constraints_ok"])
            constraint_sat = round((sat_count / n_res) * 100.0, 1)

            # 4. Diversity & Coverage
            unique_schools = len({it["ma_truong"] for it in selected})
            unique_majors = len({it["ten_nganh"] for it in selected})
            diversity_pct = round((unique_schools / n_res) * 100.0, 1)
            tier_counts = {
                "risk": sum(1 for it in selected if it["group_id"] == 0),
                "fit": sum(1 for it in selected if it["group_id"] == 1),
                "safe": sum(1 for it in selected if it["group_id"] == 2),
            }
        else:
            precision_at_n = ndcg_at_n = constraint_sat = diversity_pct = 0.0
            unique_schools = unique_majors = 0
            tier_counts = {"risk": 0, "fit": 0, "safe": 0}

        return {
            "ranked_items": selected,
            "intent_info": intent_info,
            "preferred_region": preferred_region,
            "preferred_school": preferred_school,
            "weights_used": {
                "academic": round(w_academic * 100),
                "major": round(w_major * 100),
                "region": round(w_region * 100),
                "school": round(w_school * 100),
            },
            "metrics": {
                "precision_at_n": precision_at_n,
                "ndcg_at_n": ndcg_at_n,
                "constraint_satisfaction": constraint_sat,
                "unique_schools": unique_schools,
                "unique_majors": unique_majors,
                "diversity_pct": diversity_pct,
                "tier_counts": tier_counts,
            },
            "inference_ms": infer_ms,
        }


# ====================================================================================================
# PHẦN 5: BACKEND FASTAPI (4 TABS + API PHỔ ĐIỂM + API DỰ ĐOÁN + LINK SWAGGER UI /docs)
# ====================================================================================================

def render_template(
    templates: Jinja2Templates,
    request: Request,
    template_name: str,
    context: Dict[str, Any],
) -> HTMLResponse:
    """Tương thích cả Starlette cũ và mới để không bị lỗi 500 Internal Server Error."""
    try:
        return templates.TemplateResponse(request=request, name=template_name, context=context)
    except TypeError:
        return templates.TemplateResponse(template_name, {"request": request, **context})


class PredictRequestJSON(BaseModel):
    sbd: Optional[str] = Field(default="")
    block_code: str = Field(default="A00")
    score_1: float = Field(default=10.0, ge=0.0, le=10.0)
    score_2: float = Field(default=8.25, ge=0.0, le=10.0)
    score_3: float = Field(default=7.35, ge=0.0, le=10.0)
    algorithm: str = Field(default="both")
    keyword: Optional[str] = Field(default="")


def create_fastapi_app(
    project_dir: Path,
    preloaded_service: Optional[AdmissionMLService] = None,
) -> FastAPI:
    app_dir = project_dir / "app"
    if preloaded_service is not None:
        ml_service = preloaded_service
    else:
        ml_service = AdmissionMLService(base_dir=project_dir)
        ml_service.load_resources()

    app = FastAPI(
        title="Hệ thống Gợi ý Trường Đại học 2026 (KNN & Naïve Bayes)",
        description="Đọc trực tiếp du_lieu_diem_thi_2026.csv và điểm chuẩn 2024, 2025, 2026.",
        version="3.0.0",
    )

    ic_dir = project_dir / "ic"
    if not ic_dir.exists() and (Path.cwd() / "ic").exists():
        ic_dir = Path.cwd() / "ic"
    ic_dir.mkdir(parents=True, exist_ok=True)
    logo_url = "/ic/graduation-cap.ico"
    for cand in ["graduation-cap.png", "graduation-cap.ico", "logo.png", "logo.ico"]:
        if (ic_dir / cand).exists():
            logo_url = f"/ic/{cand}"
            break
    app.mount("/static", StaticFiles(directory=str(app_dir / "static")), name="static")
    app.mount("/ic", StaticFiles(directory=str(ic_dir)), name="ic")
    templates = Jinja2Templates(directory=str(app_dir / "templates"))



    def build_common_context(active_tab: str = "intro") -> Dict[str, Any]:
        blocks_info = [
            {
                "code": code,
                "label": f"{code} ({info['labels'][0]} - {info['labels'][1]} - {info['labels'][2]})",
                "cols": list(info["cols"]),
                "subjects": list(info["labels"]),
                "khoi_col": info["khoi_col"] or code,
            }
            for code, info in SUBJECT_BLOCKS_26.items()
        ]
        default_dist = ml_service.get_score_distribution(block_code="A00", region="Toàn quốc")
        provinces_list = [
            {"id": pid, **meta} for pid, meta in sorted(PROVINCE_2026_MAP.items())
        ]
        return {
            "active_tab": active_tab,
            "logo_url": logo_url,
            "blocks_info": blocks_info,
            "selected_block": "",
            "selected_algo": "both",
            "sbd": "",
            "student_record": None,
            "score_1": "",
            "score_2": "",
            "score_3": "",
            "keyword": "",
            "analysis": None,
            "recs": None,
            "metrics": ml_service.eval_metrics,
            "exam_26_columns": EXAM_26_COLUMNS,
            "input_feature_columns": INPUT_FEATURE_COLUMNS,
            "provinces_list": provinces_list,
            "region_options": REGION_OPTIONS,
            "schools_list": ml_service.schools_list,
            "majors_list": ml_service.majors_list,
            "default_dist": default_dist,
            "default_school_check": None,
        }

    @app.get("/", response_class=HTMLResponse)
    async def index_page(request: Request, tab: str = Query(default="intro")):
        valid_tabs = {"intro", "stats", "predict", "compare"}
        active_tab = tab if tab in valid_tabs else "intro"
        return render_template(templates, request, "index.html", build_common_context(active_tab))

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard_page(request: Request):
        return render_template(templates, request, "index.html", build_common_context("compare"))

    @app.post("/predict", response_class=HTMLResponse)
    async def predict_htmx(
        request: Request,
        sbd: str = Form(""),
        block_code: str = Form(""),
        score_1: str = Form(""),
        score_2: str = Form(""),
        score_3: str = Form(""),
        algorithm: str = Form("both"),
        keyword: str = Form(""),
    ):
        blk = block_code.strip().upper()
        if not blk or blk not in SUBJECT_BLOCKS_26 or not score_1.strip() or not score_2.strip() or not score_3.strip():
            return HTMLResponse(
                '<div class="bg-white rounded-2xl border border-dashed border-slate-300 p-8 text-center text-sm text-slate-500">'
                'Vui lòng chọn tổ hợp xét tuyển, nhập đầy đủ điểm 3 môn và nhấn <strong>"Dự đoán &amp; Gợi ý trường"</strong> để xem kết quả.'
                '</div>'
            )
        try:
            s1 = float(max(0.0, min(10.0, float(score_1))))
            s2 = float(max(0.0, min(10.0, float(score_2))))
            s3 = float(max(0.0, min(10.0, float(score_3))))
        except ValueError:
            return HTMLResponse(
                '<div class="bg-amber-50 rounded-2xl border border-amber-200 p-6 text-center text-sm text-amber-800">'
                'Điểm nhập vào không hợp lệ. Vui lòng nhập số từ 0.00 đến 10.00.'
                '</div>'
            )
        stu_record = None

        total_score = round(s1 + s2 + s3, 2)
        analysis = ml_service.analyze_student_percentile(blk, total_score)
        recs = ml_service.recommend_universities(
            block_code=blk,
            subject_scores=(s1, s2, s3),
            algorithm=algorithm,
            keyword=keyword,
        )
        return render_template(
            templates,
            request,
            "partials/recommendation_list.html",
            {
                "selected_block": blk,
                "selected_algo": algorithm,
                "sbd": sbd,
                "student_record": stu_record,
                "score_1": s1,
                "score_2": s2,
                "score_3": s3,
                "keyword": keyword,
                "analysis": analysis,
                "chart_uid": "suggest",
                "recs": recs,
            },
        )

    @app.post("/predict-school", response_class=HTMLResponse)
    async def predict_school_htmx(
        request: Request,
        school_code: str = Form(""),
        major_code: str = Form(""),
        block_code: str = Form(""),
        score_1: str = Form(""),
        score_2: str = Form(""),
        score_3: str = Form(""),
        algorithm: str = Form("both"),
    ):
        blk = block_code.strip().upper()
        if not school_code.strip() or not blk or blk not in SUBJECT_BLOCKS_26 or not score_1.strip() or not score_2.strip() or not score_3.strip():
            return HTMLResponse(
                '<div class="bg-white rounded-2xl border border-dashed border-slate-300 p-8 text-center text-sm text-slate-500">'
                'Vui lòng chọn tổ hợp xét tuyển, chọn trường, nhập đầy đủ điểm 3 môn và nhấn <strong>"Kiểm tra mức độ phù hợp"</strong>.'
                '</div>'
            )
        try:
            s1 = float(max(0.0, min(10.0, float(score_1))))
            s2 = float(max(0.0, min(10.0, float(score_2))))
            s3 = float(max(0.0, min(10.0, float(score_3))))
        except ValueError:
            return HTMLResponse(
                '<div class="bg-amber-50 rounded-2xl border border-amber-200 p-6 text-center text-sm text-amber-800">'
                'Điểm nhập vào không hợp lệ. Vui lòng nhập số từ 0.00 đến 10.00.'
                '</div>'
            )
        total_score = round(s1 + s2 + s3, 2)
        analysis = ml_service.analyze_student_percentile(blk, total_score)
        res = ml_service.check_specific_school(
            school_code=school_code,
            block_code=blk,
            subject_scores=(s1, s2, s3),
            major_code=major_code,
            algorithm=algorithm,
        )
        return render_template(
            templates,
            request,
            "partials/school_check_result.html",
            {
                "res": res,
                "analysis": analysis,
                "chart_uid": "school",
                "total_score": total_score,
                "selected_algo": algorithm,
            },
        )

    @app.post("/predict-top-n", response_class=HTMLResponse)
    async def predict_top_n_htmx(
        request: Request,
        block_code: str = Form(""),
        score_1: str = Form(""),
        score_2: str = Form(""),
        score_3: str = Form(""),
        top_n: str = Form("10"),
        algorithm: str = Form("both"),
        preferred_region: str = Form(""),
        major_query: str = Form(""),
        preferred_school: str = Form(""),
    ):
        blk = block_code.strip().upper()
        if not blk or blk not in SUBJECT_BLOCKS_26 or not score_1.strip() or not score_2.strip() or not score_3.strip():
            return HTMLResponse(
                '<div class="bg-white rounded-2xl border border-zinc-200 p-8 text-center body-6 text-zinc-500">'
                'Vui lòng chọn tổ hợp xét tuyển, nhập đầy đủ điểm 3 môn và nhấn <strong class="font-semibold text-zinc-900">Gợi ý Top N trường phù hợp</strong>.'
                '</div>'
            )
        try:
            s1 = float(max(0.0, min(10.0, float(score_1))))
            s2 = float(max(0.0, min(10.0, float(score_2))))
            s3 = float(max(0.0, min(10.0, float(score_3))))
        except ValueError:
            return HTMLResponse(
                '<div class="bg-amber-50 rounded-2xl border border-amber-200 p-6 text-center body-6 text-amber-800">'
                'Điểm nhập vào không hợp lệ. Vui lòng nhập số từ 0.00 đến 10.00.'
                '</div>'
            )

        total_score = round(s1 + s2 + s3, 2)
        analysis = ml_service.analyze_student_percentile(blk, total_score)
        try:
            n_val = max(3, min(30, int(str(top_n).strip() or "10")))
        except ValueError:
            n_val = 10

        top_n_res = ml_service.recommend_top_n_portfolio(
            block_code=blk,
            subject_scores=(s1, s2, s3),
            algorithm=algorithm,
            preferred_region=preferred_region,
            major_query=major_query,
            preferred_school=preferred_school,
            top_n=n_val,
        )
        return render_template(
            templates,
            request,
            "partials/top_n_result.html",
            {
                "analysis": analysis,
                "chart_uid": "topn",
                "top_n": top_n_res,
                "top_n_count": len(top_n_res.get("ranked_items", [])),
                "requested_n": n_val,
                "selected_block": blk,
                "selected_algo": algorithm,
                "total_score": total_score,
            },
        )

    @app.get("/api/schools-by-block", response_class=JSONResponse)
    async def api_schools_by_block(block_code: str = Query(default="")):
        assert ml_service.df_benchmarks is not None
        sub = ml_service.df_benchmarks
        if block_code.strip():
            sub = sub[sub["To hop mon"] == block_code.strip().upper()]
        schools = (
            sub[["Ma truong", "Ten truong"]]
            .drop_duplicates()
            .sort_values("Ma truong")
            .to_dict(orient="records")
        )
        return JSONResponse(content={"block_code": block_code, "schools": [{"code": r["Ma truong"], "name": r["Ten truong"]} for r in schools]})

    @app.get("/api/majors-by-school", response_class=JSONResponse)
    async def api_majors_by_school(school_code: str = Query(...), block_code: str = Query(default="")):
        assert ml_service.df_benchmarks is not None
        sub = ml_service.df_benchmarks[ml_service.df_benchmarks["Ma truong"] == school_code.strip()]
        if block_code.strip():
            sub = sub[sub["To hop mon"] == block_code.strip().upper()]
        majors = (
            sub[["Ma nganh", "Ten nganh", "To hop mon"]]
            .drop_duplicates()
            .sort_values("Ten nganh")
            .to_dict(orient="records")
        )
        return JSONResponse(content={"school_code": school_code, "block_code": block_code, "majors": majors})

    @app.get("/api/suggestions", response_class=JSONResponse)
    async def api_suggestions(block_code: str = Query(default="")):
        assert ml_service.df_benchmarks is not None
        sub = ml_service.df_benchmarks
        if block_code.strip():
            sub = sub[sub["To hop mon"] == block_code.strip().upper()]
        schools = [
            f"[{r['Ma truong']}] {r['Ten truong']}"
            for _, r in sub[["Ma truong", "Ten truong"]].drop_duplicates().sort_values("Ma truong").iterrows()
        ]
        majors = sorted(sub["Ten nganh"].dropna().astype(str).unique().tolist())
        return JSONResponse(content={"block_code": block_code, "items": schools + majors})

    @app.get("/api/distribution", response_class=JSONResponse)
    async def api_score_distribution(
        block_code: str = Query(default="A00"),
        region: str = Query(default="Toàn quốc"),
        province_id: Optional[str] = Query(default=""),
        major_name: str = Query(default=""),
    ):
        pid_int = int(province_id) if (province_id and province_id.strip().isdigit()) else None
        dist = ml_service.get_score_distribution(
            block_code=block_code,
            region=region,
            province_id=pid_int,
            major_name=major_name,
        )
        return JSONResponse(content=dist)

    @app.post("/api/predict", response_class=JSONResponse)
    async def predict_json_api(payload: PredictRequestJSON):
        blk = payload.block_code.upper()
        info = SUBJECT_BLOCKS_26.get(blk, SUBJECT_BLOCKS_26["A00"])
        c1, c2, c3 = info["cols"]
        stu_record = ml_service.lookup_student_by_sbd(payload.sbd or "")
        if stu_record and stu_record.get(c1) is not None and stu_record.get(c2) is not None and stu_record.get(c3) is not None:
            s1, s2, s3 = float(stu_record[c1]), float(stu_record[c2]), float(stu_record[c3])
        else:
            s1, s2, s3 = payload.score_1, payload.score_2, payload.score_3

        total_score = round(s1 + s2 + s3, 2)
        analysis = ml_service.analyze_student_percentile(blk, total_score)
        recs = ml_service.recommend_universities(
            block_code=blk,
            subject_scores=(s1, s2, s3),
            algorithm=payload.algorithm,
            keyword=payload.keyword or "",
        )
        return JSONResponse(
            content={
                "status": "success",
                "input_features_used": INPUT_FEATURE_COLUMNS,
                "ground_truth_source": "Diem_chuan_2026",
                "student_record_26_cols": stu_record,
                "student_analysis": analysis,
                "recommendations": recs,
            }
        )

    @app.get("/privacy", response_class=HTMLResponse)
    async def privacy_page(request: Request):
        return render_template(
            templates,
            request,
            "legal.html",
            {
                "logo_url": logo_url,
                "page_title": "Chính sách bảo mật",
                "page_summary": "Hệ thống xử lý điểm thi trực tiếp trên máy cục bộ và không lưu trữ thông tin cá nhân thí sinh.",
                "sections": [
                    ("Phạm vi dữ liệu", "Dữ liệu điểm thi tốt nghiệp THPT 2026 và điểm chuẩn đại học giai đoạn 2024 đến 2026 được đọc trực tiếp từ tệp CSV lưu trong thư mục dự án."),
                    ("Quyền riêng tư khi tra cứu", "Mọi mức điểm bạn nhập tại mục Dự đoán và Gợi ý trường chỉ phục vụ tính toán xác suất tức thời bằng mô hình KNN và Gaussian Naïve Bayes, không gửi ra máy chủ bên ngoài."),
                    ("Bảo mật cục bộ", "Ứng dụng khởi chạy với mục đích các nhân, nội bộ có thể tắt bất cứ lúc nào."),
                ],
            },
        )

    @app.get("/terms", response_class=HTMLResponse)
    async def terms_page(request: Request):
        return render_template(
            templates,
            request,
            "legal.html",
            {
                "logo_url": logo_url,
                "page_title": "Điều khoản sử dụng",
                "page_summary": "Các kết quả dự đoán mang tính tham khảo học thuật nhằm hỗ trợ thí sinh sắp xếp nguyện vọng hợp lý.",
                "sections": [
                    ("Mục đích học thuật", "Hệ thống được xây dựng trong khuôn khổ đề tài Khai phá Dữ liệu ứng dụng KNN và Gaussian Naïve Bayes."),
                    ("Tính chất dự báo", "Xác suất trúng tuyển và phân nhóm An toàn, Vừa sức, Mạo hiểm được suy luận từ điểm thi 2026 cùng điểm chuẩn 2024 và 2025, không thay thế thông báo tuyển sinh chính thức của các trường."),
                    ("Trách nhiệm đối chiếu", "Thí sinh nên đối chiếu thêm đề án tuyển sinh, tiêu chí phụ và điểm ưu tiên khu vực trước khi chốt nguyện vọng."),
                ],
            },
        )

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc: Any):
        return HTMLResponse(
            content=templates.get_template("404.html").render({"request": request, "logo_url": logo_url}),
            status_code=404,
        )

    return app


# ====================================================================================================
# PHẦN 6: MÃ NGUỒN GIAO DIỆN FRONTEND (4 TABS + PHỔ ĐIỂM ĐA CHIỀU + DỰ ĐOÁN 2 CHẾ ĐỘ + SWAGGER LINK)
# ====================================================================================================

FRONTEND_TEMPLATES: Dict[str, str] = {
    "app/templates/base.html": """<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}UniRecommend 2026 | Hỗ trợ lựa chọn trường đại học bằng KNN và Naïve Bayes{% endblock %}</title>
    <meta name="description" content="Hệ thống phân tích phổ điểm THPT 2026 và gợi ý nguyện vọng đại học bằng thuật toán K Nearest Neighbors và Gaussian Naïve Bayes.">
    <meta property="og:title" content="UniRecommend 2026">
    <meta property="og:description" content="Phân tích phổ điểm và gợi ý trường đại học dựa trên dữ liệu điểm thi THPT 2026 cùng điểm chuẩn 2024 đến 2026.">
    <meta property="og:type" content="website">
    <link rel="icon" type="image/x-icon" href="{{ logo_url }}">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Caveat:wght@600&family=Geist+Mono:wght@400;500;600&family=Manrope:wght@400;500;600;700&display=swap" rel="stylesheet">
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://unpkg.com/htmx.org@1.9.12"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.2/dist/chart.umd.min.js"></script>
    <script src="https://unpkg.com/@phosphor-icons/web@2.1.1"></script>
    <link rel="stylesheet" href="/static/style.css">
</head>
<body class="bg-zinc-50 text-zinc-950 min-h-screen flex flex-col overflow-x-hidden">
    <a href="#main-content" class="skip-link caption-3">Bỏ qua đến nội dung chính</a>

    <!-- Floating Navigation Bar (Part B7) -->
    <header class="sticky top-4 z-50 px-4">
        <div class="max-w-7xl mx-auto">
            <div class="floating-nav bg-white/85 backdrop-blur-md border border-zinc-200 rounded-2xl px-4 py-2 flex items-center justify-between gap-4 shadow-sm">
                <a href="/" class="flex items-center gap-3 focus-ring rounded-lg p-1 motion-color">
                    <div class="w-10 h-10 rounded-lg bg-white border-2 border-black flex items-center justify-center p-1 overflow-hidden shrink-0">
                        <img src="{{ logo_url }}" alt="Biểu tượng mũ tốt nghiệp UniRecommend 2026" class="w-full h-full object-contain" />
                    </div>
                    <div class="min-w-0">
                        <div class="title-3 text-zinc-950 truncate">UniRecommend 2026</div>
                        <div class="caption-5 text-zinc-500 truncate">KNN và Gaussian Naïve Bayes</div>
                    </div>
                </a>

                {% block header_nav %}
                <!-- Desktop 4 Tabs -->
                <nav aria-label="Điều hướng chính" class="hidden lg:flex items-center gap-2" id="main-tabs">
                    <button type="button" onclick="switchTab('intro')" id="tab-btn-intro"
                        class="tab-btn button-sm px-3 py-2 rounded-lg motion-ui focus-ring active:scale-[0.98] inline-flex items-center gap-2 bg-zinc-950 text-white">
                        <i class="ph ph-compass text-base" aria-hidden="true"></i>
                        <span>Giới thiệu chung</span>
                    </button>
                    <button type="button" onclick="switchTab('stats')" id="tab-btn-stats"
                        class="tab-btn button-sm px-3 py-2 rounded-lg motion-ui focus-ring active:scale-[0.98] inline-flex items-center gap-2 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-950">
                        <i class="ph ph-chart-bar text-base" aria-hidden="true"></i>
                        <span>Thống kê bộ dữ liệu</span>
                    </button>
                    <button type="button" onclick="switchTab('predict')" id="tab-btn-predict"
                        class="tab-btn button-sm px-3 py-2 rounded-lg motion-ui focus-ring active:scale-[0.98] inline-flex items-center gap-2 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-950">
                        <i class="ph ph-graduation-cap text-base" aria-hidden="true"></i>
                        <span>Dự đoán và Gợi ý trường</span>
                    </button>
                    <button type="button" onclick="switchTab('compare')" id="tab-btn-compare"
                        class="tab-btn button-sm px-3 py-2 rounded-lg motion-ui focus-ring active:scale-[0.98] inline-flex items-center gap-2 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-950">
                        <i class="ph ph-scales text-base" aria-hidden="true"></i>
                        <span>So sánh KNN và Naïve Bayes</span>
                    </button>
                </nav>

                <!-- Mobile Animated Menu Toggle (Part B7) -->
                <button type="button" id="mobile-menu-toggle" onclick="toggleMobileMenu()" aria-expanded="false" aria-controls="mobile-menu-panel" aria-label="Mở menu điều hướng"
                    class="lg:hidden w-10 h-10 rounded-lg border border-zinc-200 bg-white flex items-center justify-center text-zinc-900 hover:bg-zinc-100 focus-ring active:scale-[0.98] motion-ui">
                    <span class="menu-lines" aria-hidden="true">
                        <span class="menu-line menu-line-top"></span>
                        <span class="menu-line menu-line-bottom"></span>
                    </span>
                </button>
                {% endblock %}
            </div>
        </div>
    </header>

    <!-- Full-Height Mobile Menu Drawer with Staggered Link Entrance (Part B7) -->
    <div id="mobile-menu-panel" class="mobile-menu-panel fixed inset-0 z-40 bg-white/95 backdrop-blur-xl hidden lg:hidden flex-col justify-center px-6 py-16">
        <nav aria-label="Điều hướng di động" class="max-w-md mx-auto w-full flex flex-col gap-4">
            <button type="button" onclick="switchTab('intro'); closeMobileMenu();" class="mobile-nav-item heading-5 text-left px-4 py-3 rounded-xl text-zinc-900 hover:bg-zinc-100 focus-ring flex items-center gap-3" style="--stagger: 0ms;">
                <i class="ph ph-compass text-xl text-zinc-500" aria-hidden="true"></i>
                <span>Giới thiệu chung</span>
            </button>
            <button type="button" onclick="switchTab('stats'); closeMobileMenu();" class="mobile-nav-item heading-5 text-left px-4 py-3 rounded-xl text-zinc-900 hover:bg-zinc-100 focus-ring flex items-center gap-3" style="--stagger: 60ms;">
                <i class="ph ph-chart-bar text-xl text-zinc-500" aria-hidden="true"></i>
                <span>Thống kê bộ dữ liệu</span>
            </button>
            <button type="button" onclick="switchTab('predict'); closeMobileMenu();" class="mobile-nav-item heading-5 text-left px-4 py-3 rounded-xl text-zinc-900 hover:bg-zinc-100 focus-ring flex items-center gap-3" style="--stagger: 120ms;">
                <i class="ph ph-graduation-cap text-xl text-zinc-500" aria-hidden="true"></i>
                <span>Dự đoán và Gợi ý trường</span>
            </button>
            <button type="button" onclick="switchTab('compare'); closeMobileMenu();" class="mobile-nav-item heading-5 text-left px-4 py-3 rounded-xl text-zinc-900 hover:bg-zinc-100 focus-ring flex items-center gap-3" style="--stagger: 180ms;">
                <i class="ph ph-scales text-xl text-zinc-500" aria-hidden="true"></i>
                <span>So sánh KNN và Naïve Bayes</span>
            </button>
        </nav>
    </div>

    <main id="main-content" class="flex-grow max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {% block content %}{% endblock %}
    </main>

    <footer class="mt-12 px-4 pb-8">
        <div class="max-w-7xl mx-auto bg-white border border-zinc-200 rounded-2xl px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-4">
            <p class="caption-5 text-zinc-500">Đề tài: Ứng dụng KNN và Naïve Bayes trong hỗ trợ lựa chọn trường thi đại học 2026.</p>
            <div class="flex flex-wrap items-center gap-4 caption-4">
                <a href="/privacy" class="text-zinc-600 hover:text-zinc-950 focus-ring rounded px-1 motion-color">Chính sách bảo mật</a>
                <a href="/terms" class="text-zinc-600 hover:text-zinc-950 focus-ring rounded px-1 motion-color">Điều khoản sử dụng</a>
                <a href="/docs" target="_blank" rel="noopener" class="text-zinc-950 hover:text-zinc-600 underline underline-offset-4 focus-ring rounded px-1 motion-color inline-flex items-center gap-1">
                    <span>Swagger UI</span>
                    <i class="ph ph-arrow-up-right text-sm" aria-hidden="true"></i>
                </a>
            </div>
        </div>
    </footer>

    <script>
    function toggleMobileMenu() {
        const panel = document.getElementById('mobile-menu-panel');
        const btn = document.getElementById('mobile-menu-toggle');
        if (!panel || !btn) return;
        const isOpen = !panel.classList.contains('hidden');
        if (isOpen) {
            closeMobileMenu();
        } else {
            panel.classList.remove('hidden');
            panel.classList.add('flex');
            requestAnimationFrame(() => panel.classList.add('is-open'));
            btn.classList.add('is-open');
            btn.setAttribute('aria-expanded', 'true');
            document.body.style.overflow = 'hidden';
        }
    }
    function closeMobileMenu() {
        const panel = document.getElementById('mobile-menu-panel');
        const btn = document.getElementById('mobile-menu-toggle');
        if (!panel || !btn) return;
        panel.classList.remove('is-open');
        btn.classList.remove('is-open');
        btn.setAttribute('aria-expanded', 'false');
        document.body.style.overflow = '';
        setTimeout(() => {
            if (!panel.classList.contains('is-open')) {
                panel.classList.add('hidden');
                panel.classList.remove('flex');
            }
        }, 300);
    }
    </script>
</body>
</html>
""",
    "app/templates/404.html": """{% extends "base.html" %}
{% block title %}Không tìm thấy trang | UniRecommend 2026{% endblock %}
{% block header_nav %}
<a href="/" class="btn-primary button-sm inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
    <i class="ph ph-arrow-left text-base" aria-hidden="true"></i>
    <span>Về trang chính</span>
</a>
{% endblock %}
{% block content %}
<section class="max-w-2xl mx-auto my-12 bg-white border border-zinc-200 rounded-2xl p-8 text-center">
    <div class="w-12 h-12 rounded-lg bg-zinc-100 border border-zinc-200 flex items-center justify-center mx-auto mb-4 text-zinc-900">
        <i class="ph ph-compass text-2xl" aria-hidden="true"></i>
    </div>
    <p class="caption-3 text-zinc-500 mb-2">Mã lỗi 404</p>
    <h1 class="heading-4 text-zinc-950 mb-3">Đường dẫn bạn truy cập không tồn tại</h1>
    <p class="body-6 text-zinc-600 mb-6">Trang đã bị thay đổi địa chỉ hoặc chưa được khởi tạo. Bạn có thể quay về màn hình chính để tiếp tục tra cứu phổ điểm và dự đoán nguyện vọng.</p>
    <a href="/" class="btn-primary button-md inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
        <i class="ph ph-house text-base" aria-hidden="true"></i>
        <span>Quay về trang chính</span>
    </a>
</section>
{% endblock %}
""",
    "app/templates/legal.html": """{% extends "base.html" %}
{% block title %}{{ page_title }} | UniRecommend 2026{% endblock %}
{% block header_nav %}
<a href="/" class="btn-secondary button-sm inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
    <i class="ph ph-arrow-left text-base" aria-hidden="true"></i>
    <span>Quay lại ứng dụng</span>
</a>
{% endblock %}
{% block content %}
<article class="max-w-3xl mx-auto bg-white border border-zinc-200 rounded-2xl p-8 space-y-6">
    <div class="space-y-2">
        <p class="caption-3 text-zinc-500">Thông tin hệ thống</p>
        <h1 class="heading-4 text-zinc-950">{{ page_title }}</h1>
        <p class="body-3 text-zinc-600">{{ page_summary }}</p>
    </div>
    <div class="space-y-4">
        {% for sec_title, sec_body in sections %}
        <div class="bg-zinc-50 border border-zinc-200 rounded-xl p-4 space-y-2">
            <h2 class="title-3 text-zinc-950">{{ sec_title }}</h2>
            <p class="body-6 text-zinc-600">{{ sec_body }}</p>
        </div>
        {% endfor %}
    </div>
    <div>
        <a href="/" class="btn-primary button-md inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
            <i class="ph ph-arrow-left text-base" aria-hidden="true"></i>
            <span>Quay về trang chính</span>
        </a>
    </div>
</article>
{% endblock %}
""",
    "app/templates/index.html": """{% extends "base.html" %}
{% block content %}

<!-- ========================================================================= -->
<!-- TAB 1: GIỚI THIỆU CHUNG                                                   -->
<!-- ========================================================================= -->
<section id="tab-panel-intro" class="tab-panel space-y-10">
    <!-- Hero Section (Part B4 flat surface, B5 text gradient + 680px cap + Animated Sketch SVG) -->
    <div class="bg-white border border-zinc-200 rounded-2xl p-6 sm:p-10 reveal-section">
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div class="lg:col-span-7">
                <div class="slide-item inline-flex items-center gap-2 px-3 py-1 rounded-full bg-zinc-100 border border-zinc-200 caption-4 text-zinc-700 mb-6" style="--d: 0ms;">
                    <i class="ph ph-sparkle text-sm text-zinc-900" aria-hidden="true"></i>
                    <span>Đề tài Khai phá Dữ liệu năm 2026</span>
                </div>
                <h1 class="slide-item heading-2 hero-heading-gradient max-w-[680px]" style="--d: 90ms;">
                    Chọn trường đại học bằng dữ liệu,<br class="hidden sm:inline">
                    dự báo cơ hội trúng tuyển rõ ràng
                </h1>
                <p class="slide-item body-3 text-zinc-600 mt-4 max-w-[680px]" style="--d: 180ms;">
                    Hệ thống đọc trực tiếp dữ liệu điểm thi tốt nghiệp THPT năm 2026 gồm <strong class="font-semibold text-zinc-950">{{ "{:,}".format(metrics.dataset_summary.exam_2026_rows) }}</strong> thí sinh trên 34 tỉnh thành, kết hợp điểm chuẩn đại học ba năm 2024, 2025 và 2026 để phân tích phổ điểm, gợi ý nguyện vọng phù hợp và đối chiếu xác suất trúng tuyển.
                </p>
                <div class="slide-item mt-6 flex flex-wrap items-center gap-3" style="--d: 260ms;">
                    <button type="button" onclick="switchTab('predict')" class="btn-primary button-md inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
                        <span>Bắt đầu dự đoán nguyện vọng</span>
                        <i class="ph ph-arrow-right text-base" aria-hidden="true"></i>
                    </button>
                    <button type="button" onclick="switchTab('stats')" class="btn-secondary button-md inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
                        <i class="ph ph-chart-bar text-base" aria-hidden="true"></i>
                        <span>Xem phổ điểm dữ liệu 2026</span>
                    </button>
                </div>
            </div>

            <!-- Hand-drawn Black & White Stroke-Reveal Illustration (replays every time Intro tab opens) -->
            <div class="lg:col-span-5 flex items-center justify-center">
                <div class="w-full max-w-sm bg-zinc-50 border border-zinc-200 rounded-xl p-6 flex flex-col items-center justify-center">
                    <svg id="hero-sketch-svg" viewBox="0 0 360 250" fill="none" xmlns="http://www.w3.org/2000/svg" class="w-full h-auto" role="img" aria-label="Minh họa nét vẽ mũ tốt nghiệp, biểu đồ dữ liệu và chữ viết tay UniRecommend 2026">
                        <!-- Minimalist outer hand-drawn frame -->
                        <rect class="draw-stroke" x="14" y="14" width="332" height="222" rx="14" stroke="#18181B" stroke-width="1.5" stroke-dasharray="4 4" style="--draw-delay: 0ms; --draw-dur: 900ms;" />

                        <!-- Graduation Cap (Top Center) -->
                        <path class="draw-stroke" d="M180 38 L260 72 L180 106 L100 72 Z" stroke="#09090B" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" style="--draw-delay: 150ms; --draw-dur: 950ms;" />
                        <path class="draw-stroke" d="M128 86 V120 C128 134 232 134 232 120 V86" stroke="#09090B" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" style="--draw-delay: 450ms; --draw-dur: 850ms;" />
                        <path class="draw-stroke" d="M248 78 V124" stroke="#09090B" stroke-width="2.5" stroke-linecap="round" style="--draw-delay: 700ms; --draw-dur: 450ms;" />
                        <circle class="draw-stroke" cx="248" cy="130" r="5" stroke="#09090B" stroke-width="2.5" style="--draw-delay: 850ms; --draw-dur: 350ms;" />

                        <!-- Rising Data Bell Curve & KNN Nodes -->
                        <path class="draw-stroke" d="M46 168 C88 168 112 142 152 142 C192 142 204 166 244 152 C272 142 294 126 314 114" stroke="#18181B" stroke-width="2.2" stroke-linecap="round" style="--draw-delay: 950ms; --draw-dur: 950ms;" />
                        <circle class="draw-stroke" cx="152" cy="142" r="4" stroke="#09090B" stroke-width="2.2" style="--draw-delay: 1200ms; --draw-dur: 300ms;" />
                        <circle class="draw-stroke" cx="244" cy="152" r="4" stroke="#09090B" stroke-width="2.2" style="--draw-delay: 1300ms; --draw-dur: 300ms;" />
                        <circle class="draw-stroke" cx="314" cy="114" r="4.5" stroke="#09090B" stroke-width="2.5" style="--draw-delay: 1400ms; --draw-dur: 300ms;" />

                        <!-- Handwritten Script Flourish & Signature -->
                        <path class="draw-stroke" d="M58 214 C122 204 236 204 302 214" stroke="#09090B" stroke-width="1.8" stroke-linecap="round" style="--draw-delay: 1550ms; --draw-dur: 700ms;" />
                        <text x="180" y="198" text-anchor="middle" class="hero-handwriting" fill="#09090B">UniRecommend 2026</text>
                    </svg>
                    <p class="caption-5 text-zinc-500 mt-2"> </p>
                </div>
            </div>
        </div>

        <div class="mt-8 grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div class="slide-item bg-zinc-50 border border-zinc-200 rounded-lg p-3" style="--d: 320ms;">
                <div class="caption-5 text-zinc-500">Thí sinh năm 2026</div>
                <div class="title-2 font-mono text-zinc-950 mt-1">{{ "{:,}".format(metrics.dataset_summary.exam_2026_rows) }}</div>
            </div>
            <div class="slide-item bg-zinc-50 border border-zinc-200 rounded-lg p-3" style="--d: 380ms;">
                <div class="caption-5 text-zinc-500">Tổ hợp và ngành</div>
                <div class="title-2 font-mono text-zinc-950 mt-1">{{ "{:,}".format(metrics.dataset_summary.expanded_major_block_rows) }}</div>
            </div>
            <div class="slide-item bg-zinc-50 border border-zinc-200 rounded-lg p-3" style="--d: 440ms;">
                <div class="caption-5 text-zinc-500">Độ chính xác KNN</div>
                <div class="title-2 font-mono text-zinc-950 mt-1">{{ "%.2f"|format(metrics.knn.accuracy) }}%</div>
            </div>
            <div class="slide-item bg-zinc-50 border border-zinc-200 rounded-lg p-3" style="--d: 500ms;">
                <div class="caption-5 text-zinc-500">Độ chính xác Naïve Bayes</div>
                <div class="title-2 font-mono text-zinc-950 mt-1">{{ "%.2f"|format(metrics.naive_bayes.accuracy) }}%</div>
            </div>
        </div>
    </div>

    <!-- 3 Core Pillars with Slideshow Staggered Scroll Reveals -->
    <div class="grid grid-cols-1 md:grid-cols-3 gap-6 reveal-section">
        <article class="bg-white border border-zinc-200 rounded-2xl p-6 space-y-3 slide-card" style="--d: 0ms;">
            <div class="slide-item w-10 h-10 rounded-lg bg-zinc-100 border border-zinc-200 flex items-center justify-center text-zinc-900" style="--d: 60ms;">
                <i class="ph ph-shield-check text-xl" aria-hidden="true"></i>
            </div>
            <div class="slide-item caption-3 text-zinc-500" style="--d: 120ms;">Nguyên lý Zero Data Leakage</div>
            <h2 class="slide-item title-1 text-zinc-950" style="--d: 180ms;">Tách biệt đầu vào X và đầu ra y</h2>
            <p class="slide-item body-6 text-zinc-600" style="--d: 240ms;">
                Ma trận đặc trưng đầu vào <code class="font-mono text-zinc-900">X</code> chỉ sử dụng điểm thi 2026 của thí sinh cùng điểm chuẩn hai năm 2024 và 2025. Điểm chuẩn 2026 hoàn toàn tách biệt khỏi <code class="font-mono text-zinc-900">X</code> để làm nhãn đối chứng đầu ra <code class="font-mono text-zinc-900">y</code>.
            </p>
        </article>

        <article class="bg-white border border-zinc-200 rounded-2xl p-6 space-y-3 slide-card" style="--d: 120ms;">
            <div class="slide-item w-10 h-10 rounded-lg bg-zinc-100 border border-zinc-200 flex items-center justify-center text-zinc-900" style="--d: 180ms;">
                <i class="ph ph-stack text-xl" aria-hidden="true"></i>
            </div>
            <div class="slide-item caption-3 text-zinc-500" style="--d: 240ms;">Cấu trúc phân lớp ba nhóm</div>
            <h2 class="slide-item title-1 text-zinc-950" style="--d: 300ms;">Phân tầng nguyện vọng rõ ràng</h2>
            <ul class="slide-item body-6 text-zinc-600 space-y-2" style="--d: 360ms;">
                <li><strong class="font-semibold text-emerald-700">An toàn (Lớp 2):</strong> Điểm thí sinh lớn hơn hoặc bằng ĐC 2026 + 0.75.</li>
                <li><strong class="font-semibold text-amber-700">Vừa sức (Lớp 1):</strong> Trong khoảng ĐC 2026 trừ 0.50 đến cộng 0.75.</li>
                <li><strong class="font-semibold text-rose-700">Mạo hiểm (Lớp 0):</strong> Thấp hơn ĐC 2026 trừ 0.50.</li>
            </ul>
        </article>

        <article class="bg-white border border-zinc-200 rounded-2xl p-6 space-y-3 slide-card" style="--d: 240ms;">
            <div class="slide-item w-10 h-10 rounded-lg bg-zinc-100 border border-zinc-200 flex items-center justify-center text-zinc-900" style="--d: 300ms;">
                <i class="ph ph-squares-four text-xl" aria-hidden="true"></i>
            </div>
            <div class="slide-item caption-3 text-zinc-500" style="--d: 360ms;">3 chức năng chính trên hệ thống</div>
            <h2 class="slide-item title-1 text-zinc-950" style="--d: 420ms;">Khám phá và ra quyết định</h2>
            <ul class="slide-item body-6 text-zinc-600 space-y-2" style="--d: 480ms;">
                <li>Xem phổ điểm theo khối xét tuyển, khu vực và 34 tỉnh thành năm 2026.</li>
                <li>Nhập điểm để gợi ý trường, hoặc chọn trường cụ thể để kiểm tra độ phù hợp.</li>
                <li>Đối sánh chi tiết hiệu năng giữa thuật toán KNN và Naïve Bayes.</li>
            </ul>
        </article>
    </div>

    <!-- Mandatory Tagline Reveal Section (Part B11) -->
    <div class="bg-white border border-zinc-200 rounded-2xl px-6 py-12 sm:px-10 sm:py-16" id="tagline-reveal-section">
        <div class="max-w-[680px]">
            <p class="caption-3 text-zinc-500 mb-4">Định hướng ra quyết định</p>
            <p class="heading-3 tagline-reveal-text" id="tagline-reveal-text">
                Chọn nguyện vọng đại học dựa trên dữ liệu thực tế thay vì cảm tính, giúp bạn nhìn rõ vị thế điểm số và cơ hội trúng tuyển trước khi đăng ký.
            </p>
        </div>
    </div>
</section>

<!-- ========================================================================= -->
<!-- TAB 2: THỐNG KÊ BỘ DỮ LIỆU & XEM PHỔ ĐIỂM THEO KHỐI / KHU VỰC / TỈNH THÀNH -->
<!-- ========================================================================= -->
<section id="tab-panel-stats" class="tab-panel hidden space-y-6">
    <div class="grid grid-cols-2 lg:grid-cols-4 gap-4 reveal-section">
        <div class="bg-white p-6 rounded-2xl border border-zinc-200">
            <div class="caption-3 text-zinc-500">Thí sinh THPT 2026</div>
            <div class="heading-5 font-mono text-zinc-950 mt-2">{{ "{:,}".format(metrics.dataset_summary.exam_2026_rows) }}</div>
            <div class="caption-5 text-zinc-500 mt-1">{{ metrics.dataset_summary.exam_2026_columns }} cột chuẩn • {{ metrics.dataset_summary.total_provinces_2026 }} tỉnh thành</div>
        </div>
        <div class="bg-white p-6 rounded-2xl border border-zinc-200">
            <div class="caption-3 text-zinc-500">Điểm chuẩn 2024 đến 2026</div>
            <div class="heading-5 font-mono text-zinc-950 mt-2">{{ "{:,}".format(metrics.dataset_summary.expanded_major_block_rows) }}</div>
            <div class="caption-5 text-zinc-500 mt-1">Tổ hợp và ngành từ {{ metrics.dataset_summary.total_schools }} trường</div>
        </div>
        <div class="bg-white p-6 rounded-2xl border border-zinc-200">
            <div class="caption-3 text-zinc-500">Ngành đào tạo</div>
            <div class="heading-5 font-mono text-zinc-950 mt-2">{{ "{:,}".format(metrics.dataset_summary.total_majors) }}</div>
            <div class="caption-5 text-zinc-500 mt-1">Đa dạng khối A00, A01, B00, C00, D01</div>
        </div>
        <div class="bg-white p-6 rounded-2xl border border-zinc-200">
            <div class="caption-3 text-zinc-500">Mẫu huấn luyện và kiểm thử</div>
            <div class="heading-5 font-mono text-zinc-950 mt-2">{{ "{:,}".format(metrics.dataset_summary.training_samples + metrics.dataset_summary.testing_samples) }}</div>
            <div class="caption-5 text-zinc-500 mt-1">Train: {{ "{:,}".format(metrics.dataset_summary.training_samples) }} • Test: {{ "{:,}".format(metrics.dataset_summary.testing_samples) }}</div>
        </div>
    </div>

    <!-- Bộ lọc xem Phổ điểm thí sinh 2026 -->
    <div class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-6 reveal-section">
        <div>
            <h2 class="heading-5 text-zinc-950">Phổ điểm thí sinh THPT 2026 theo khối, khu vực và tỉnh thành</h2>
        </div>

        <div class="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
                <label for="dist-block" class="block caption-3 text-zinc-600 mb-2">1. Theo khối xét tuyển</label>
                <select id="dist-block" onchange="loadDistributionChart()" class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                    {% for b in blocks_info %}
                    <option value="{{ b.code }}">{{ b.label }}</option>
                    {% endfor %}
                </select>
            </div>
            <div>
                <label for="dist-region" class="block caption-3 text-zinc-600 mb-2">2. Theo khu vực</label>
                <select id="dist-region" onchange="onRegionChange()" class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                    {% for reg in region_options %}
                    <option value="{{ reg }}">{{ reg }}</option>
                    {% endfor %}
                </select>
            </div>
            <div>
                <label for="dist-province" class="block caption-3 text-zinc-600 mb-2">3. Theo tỉnh và thành phố (34 mã 2026)</label>
                <select id="dist-province" onchange="loadDistributionChart()" class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                    <option value="">Tất cả tỉnh và thành phố</option>
                    {% for p in provinces_list %}
                    <option value="{{ p.id }}">[{{ p.code }}] {{ p.name }}</option>
                    {% endfor %}
                </select>
            </div>
        </div>

        <div id="dist-stats-cards" class="grid grid-cols-2 sm:grid-cols-5 gap-3">
            <div class="bg-zinc-50 p-3 rounded-lg border border-zinc-200 text-center">
                <div class="caption-5 text-zinc-500">Số thí sinh có điểm</div>
                <div id="stat-count" class="title-2 font-mono text-zinc-950 mt-1">{{ "{:,}".format(default_dist.total_candidates) }}</div>
            </div>
            <div class="bg-zinc-50 p-3 rounded-lg border border-zinc-200 text-center">
                <div class="caption-5 text-zinc-500">Điểm trung bình</div>
                <div id="stat-mean" class="title-2 font-mono text-zinc-950 mt-1">{{ "%.2f"|format(default_dist.mean_score) }}</div>
            </div>
            <div class="bg-zinc-50 p-3 rounded-lg border border-zinc-200 text-center">
                <div class="caption-5 text-zinc-500">Trung vị (Median)</div>
                <div id="stat-median" class="title-2 font-mono text-zinc-950 mt-1">{{ "%.2f"|format(default_dist.median_score) }}</div>
            </div>
            <div class="bg-zinc-50 p-3 rounded-lg border border-zinc-200 text-center">
                <div class="caption-5 text-zinc-500">Độ lệch chuẩn (σ)</div>
                <div id="stat-std" class="title-2 font-mono text-zinc-950 mt-1">{{ "%.2f"|format(default_dist.std_score) }}</div>
            </div>
            <div class="bg-zinc-50 p-3 rounded-lg border border-zinc-200 text-center">
                <div class="caption-5 text-zinc-500">Cao nhất / Thấp nhất</div>
                <div id="stat-minmax" class="title-2 font-mono text-emerald-700 mt-1">{{ "%.2f"|format(default_dist.max_score) }} / {{ "%.2f"|format(default_dist.min_score) }}</div>
            </div>
        </div>

        <div id="dist-major-banner" class="hidden p-4 rounded-lg bg-zinc-100 border border-zinc-200 caption-2 text-zinc-800"></div>

        <div class="bg-zinc-50 rounded-xl p-4 border border-zinc-200">
            <div id="dist-chart-title" class="caption-3 text-zinc-600 mb-3">
                Phổ điểm khối {{ default_dist.block_code }} • {{ default_dist.scope_label }}
            </div>
            <div class="h-80">
                <canvas id="explorerDistributionChart"></canvas>
            </div>
        </div>
    </div>

    <!-- Bảng 34 tỉnh thành 2026 (No single-sided borders on card) -->
    <div class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-4 reveal-section">
        <h3 class="title-1 text-zinc-950">Danh mục 34 tỉnh thành năm 2026 và số lượng thí sinh</h3>
        <div class="overflow-x-auto max-h-96 rounded-lg border border-zinc-200">
            <table class="min-w-full divide-y divide-zinc-200 body-6">
                <thead class="bg-zinc-100 caption-3 text-zinc-600 sticky top-0">
                    <tr>
                        <th class="px-4 py-3 text-center">Mã 2026</th>
                        <th class="px-4 py-3 text-left">Tỉnh và thành phố</th>
                        <th class="px-4 py-3 text-left">Khu vực</th>
                        <th class="px-4 py-3 text-left">Vùng địa lý</th>
                        <th class="px-4 py-3 text-right">Số thí sinh 2026</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-zinc-100 bg-white">
                    {% for p in metrics.province_summary %}
                    <tr class="hover:bg-zinc-50 motion-color">
                        <td class="px-4 py-2 text-center font-mono font-semibold text-zinc-950">{{ p.code }}</td>
                        <td class="px-4 py-2 font-medium text-zinc-900">{{ p.name }}</td>
                        <td class="px-4 py-2 text-zinc-600">{{ p.region }}</td>
                        <td class="px-4 py-2 text-zinc-500">{{ p.subregion }}</td>
                        <td class="px-4 py-2 text-right font-mono font-semibold text-zinc-900">{{ "{:,}".format(p.count) }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </div>
</section>

<!-- ========================================================================= -->
<!-- TAB 3: CHỨC NĂNG DỰ ĐOÁN (3 TAB CON + ĐỒNG BỘ ĐIỂM + THANH THUẬT TOÁN)    -->
<!-- ========================================================================= -->
<section id="tab-panel-predict" class="tab-panel hidden space-y-6">
    <div class="flex flex-wrap items-center justify-between gap-4">
        <div class="bg-white rounded-2xl border border-zinc-200 p-2 inline-flex flex-wrap gap-2">
            <button type="button" onclick="switchPredictMode('suggest')" id="pmode-btn-suggest"
                class="button-sm px-3 py-2 rounded-lg bg-zinc-950 text-white motion-ui focus-ring active:scale-[0.98]">
                Dự đoán các trường phù hợp
            </button>
            <button type="button" onclick="switchPredictMode('school')" id="pmode-btn-school"
                class="button-sm px-3 py-2 rounded-lg text-zinc-600 hover:bg-zinc-100 hover:text-zinc-950 motion-ui focus-ring active:scale-[0.98]">
                Kiểm tra mức độ phù hợp với Trường/Ngành
            </button>
            <button type="button" onclick="switchPredictMode('topn')" id="pmode-btn-topn"
                class="button-sm px-3 py-2 rounded-lg text-zinc-600 hover:bg-zinc-100 hover:text-zinc-950 motion-ui focus-ring active:scale-[0.98]">
                Gợi ý Top N trường phù hợp (Beta)
            </button>
        </div>

        <div class="bg-white rounded-2xl border border-zinc-200 p-2 flex flex-wrap items-center gap-2">
            <span class="caption-3 text-zinc-500 px-2">Thuật toán:</span>
            <label class="inline-flex items-center gap-2 cursor-pointer bg-zinc-100 hover:bg-zinc-200 px-3 py-2 rounded-lg caption-3 text-zinc-900 motion-color">
                <input type="radio" name="shared_algorithm" value="both" checked onchange="onSharedAlgorithmChange(this.value)" class="accent-zinc-950" />
                <span>Cả 2 (KNN và Naïve Bayes)</span>
            </label>
            <label class="inline-flex items-center gap-2 cursor-pointer bg-zinc-100 hover:bg-zinc-200 px-3 py-2 rounded-lg caption-3 text-zinc-900 motion-color">
                <input type="radio" name="shared_algorithm" value="knn" onchange="onSharedAlgorithmChange(this.value)" class="accent-zinc-950" />
                <span>Chỉ KNN</span>
            </label>
            <label class="inline-flex items-center gap-2 cursor-pointer bg-zinc-100 hover:bg-zinc-200 px-3 py-2 rounded-lg caption-3 text-zinc-900 motion-color">
                <input type="radio" name="shared_algorithm" value="naive_bayes" onchange="onSharedAlgorithmChange(this.value)" class="accent-zinc-950" />
                <span>Chỉ Gaussian Naïve Bayes</span>
            </label>
        </div>
    </div>

    <!-- TAB CON 1: DỰ ĐOÁN CÁC TRƯỜNG PHÙ HỢP -->
    <div id="predict-mode-suggest" class="space-y-6">
        <form
            id="form-suggest"
            hx-post="/predict"
            hx-target="#prediction-results"
            hx-indicator="#skeleton-suggest"
            class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-6"
        >
            <input type="hidden" name="algorithm" id="algo-input-suggest" value="both" />
            <div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
                <div class="md:col-span-4">
                    <label for="block-select" class="block caption-3 text-zinc-600 mb-2">Tổ hợp xét tuyển</label>
                    <select name="block_code" id="block-select" required onchange="syncBlockAcrossTabs(this.value, 'suggest')"
                        class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                        <option value="" disabled {% if not selected_block %}selected{% endif %}>Chọn tổ hợp xét tuyển</option>
                        {% for b in blocks_info %}
                        <option value="{{ b.code }}"
                            data-s1="{{ b.subjects[0] }}"
                            data-s2="{{ b.subjects[1] }}"
                            data-s3="{{ b.subjects[2] }}"
                            {% if b.code == selected_block %}selected{% endif %}>
                            {{ b.label }}
                        </option>
                        {% endfor %}
                    </select>
                </div>
                <div class="md:col-span-2">
                    <label id="label-s1" class="block caption-3 text-zinc-600 mb-2">Điểm môn 1</label>
                    <input type="number" id="suggest-score-1" name="score_1" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="{{ score_1 }}" required oninput="syncScoreAcrossTabs(1, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-2">
                    <label id="label-s2" class="block caption-3 text-zinc-600 mb-2">Điểm môn 2</label>
                    <input type="number" id="suggest-score-2" name="score_2" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="{{ score_2 }}" required oninput="syncScoreAcrossTabs(2, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-2">
                    <label id="label-s3" class="block caption-3 text-zinc-600 mb-2">Điểm môn 3</label>
                    <input type="number" id="suggest-score-3" name="score_3" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="{{ score_3 }}" required oninput="syncScoreAcrossTabs(3, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-2 relative">
                    <label for="keyword-filter-input" class="block caption-3 text-zinc-600 mb-2">Lọc trường hoặc ngành</label>
                    <input type="text" name="keyword" id="keyword-filter-input" placeholder="Gõ tên trường hoặc ngành..." value="{{ keyword }}" autocomplete="off"
                        onfocus="showKeywordSuggestions()" oninput="filterKeywordSuggestions()"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-6 text-zinc-900 focus-ring bg-white motion-color" />
                    <div id="keyword-suggest-box" class="hidden absolute left-0 right-0 mt-1 bg-white border border-zinc-200 rounded-lg shadow-lg max-h-60 overflow-y-auto z-40 body-6 text-zinc-700"></div>
                </div>
            </div>

            <div class="flex items-center justify-end">
                <button type="submit" class="btn-primary button-md inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
                    <i class="ph ph-magnifying-glass text-base" aria-hidden="true"></i>
                    <span>Dự đoán các trường phù hợp</span>
                </button>
            </div>
        </form>

        <div id="skeleton-suggest" class="htmx-indicator space-y-4">
            <div class="bg-white border border-zinc-200 rounded-2xl p-6 space-y-4">
                <div class="skeleton-bar h-6 w-48 rounded"></div>
                <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
                    <div class="lg:col-span-5 space-y-3">
                        <div class="skeleton-bar h-8 w-56 rounded"></div>
                        <div class="skeleton-bar h-4 w-full rounded"></div>
                    </div>
                    <div class="lg:col-span-7"><div class="skeleton-bar h-52 rounded-xl"></div></div>
                </div>
            </div>
        </div>

        <div id="prediction-results">
            {% if recs %}
                {% include 'partials/recommendation_list.html' %}
            {% else %}
                <div class="bg-white rounded-2xl border border-zinc-200 p-10 text-center space-y-3">
                    <div class="w-12 h-12 rounded-lg bg-zinc-100 border border-zinc-200 flex items-center justify-center mx-auto text-zinc-700">
                        <i class="ph ph-graduation-cap text-2xl" aria-hidden="true"></i>
                    </div>
                    <h3 class="title-2 text-zinc-950">Sẵn sàng dự đoán các trường phù hợp</h3>
                    <p class="body-6 text-zinc-500 max-w-md mx-auto">Chọn tổ hợp xét tuyển, nhập điểm ba môn và Dự đoán các trường phù hợp.</p>
                </div>
            {% endif %}
        </div>
    </div>

    <!-- TAB CON 2: KIỂM TRA MỨC ĐỘ PHÙ HỢP VỚI TRƯỜNG/NGÀNH -->
    <div id="predict-mode-school" class="hidden space-y-6">
        <form
            id="form-school"
            hx-post="/predict-school"
            hx-target="#school-check-results"
            hx-indicator="#skeleton-school"
            class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-6"
        >
            <input type="hidden" name="algorithm" id="algo-input-school" value="both" />
            <div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
                <div class="md:col-span-4">
                    <label for="school-block-select" class="block caption-3 text-zinc-600 mb-2">1. Tổ hợp xét tuyển</label>
                    <select name="block_code" id="school-block-select" required onchange="syncBlockAcrossTabs(this.value, 'school')"
                        class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                        <option value="" disabled selected>Chọn tổ hợp xét tuyển</option>
                        {% for b in blocks_info %}
                        <option value="{{ b.code }}"
                            data-s1="{{ b.subjects[0] }}"
                            data-s2="{{ b.subjects[1] }}"
                            data-s3="{{ b.subjects[2] }}">
                            {{ b.label }}
                        </option>
                        {% endfor %}
                    </select>
                </div>
                <div class="md:col-span-4">
                    <label for="school-select" class="block caption-3 text-zinc-600 mb-2">2. Chọn trường đại học</label>
                    <select name="school_code" id="school-select" required onchange="loadMajorsForSchool(this.value)"
                        class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                        <option value="" disabled selected>Vui lòng chọn tổ hợp trước</option>
                    </select>
                </div>
                <div class="md:col-span-4">
                    <label for="school-major-select" class="block caption-3 text-zinc-600 mb-2">3. Chọn ngành (hoặc tất cả ngành)</label>
                    <select name="major_code" id="school-major-select"
                        class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                        <option value="">Tất cả các ngành của trường</option>
                    </select>
                </div>
                <div class="md:col-span-3">
                    <label id="sch-s1" class="block caption-3 text-zinc-600 mb-2">Điểm môn 1</label>
                    <input type="number" id="school-score-1" name="score_1" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="" required oninput="syncScoreAcrossTabs(1, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-3">
                    <label id="sch-s2" class="block caption-3 text-zinc-600 mb-2">Điểm môn 2</label>
                    <input type="number" id="school-score-2" name="score_2" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="" required oninput="syncScoreAcrossTabs(2, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-3">
                    <label id="sch-s3" class="block caption-3 text-zinc-600 mb-2">Điểm môn 3</label>
                    <input type="number" id="school-score-3" name="score_3" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="" required oninput="syncScoreAcrossTabs(3, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-3 flex items-center justify-end">
                    <button type="submit" class="w-full btn-primary button-md inline-flex items-center justify-center gap-2 focus-ring active:scale-[0.98] motion-ui">
                        <i class="ph ph-check-circle text-base" aria-hidden="true"></i>
                        <span>Kiểm tra mức độ phù hợp</span>
                    </button>
                </div>
            </div>
        </form>

        <div id="skeleton-school" class="htmx-indicator">
            <div class="bg-white border border-zinc-200 rounded-2xl p-6 space-y-3">
                <div class="skeleton-bar h-6 w-64 rounded"></div>
                <div class="skeleton-bar h-12 w-full rounded-lg"></div>
                <div class="skeleton-bar h-12 w-full rounded-lg"></div>
            </div>
        </div>

        <div id="school-check-results">
            <div class="bg-white rounded-2xl border border-zinc-200 p-10 text-center space-y-3">
                <div class="w-12 h-12 rounded-lg bg-zinc-100 border border-zinc-200 flex items-center justify-center mx-auto text-zinc-700">
                    <i class="ph ph-buildings text-2xl" aria-hidden="true"></i>
                </div>
                <h3 class="title-2 text-zinc-950">Kiểm tra mức độ phù hợp với Trường/Ngành mục tiêu</h3>
                <p class="body-6 text-zinc-500 max-w-md mx-auto">Hãy chọn trường đại học bạn quan tâm và Kiểm tra mức độ phù hợp.</p>
            </div>
        </div>
    </div>

    <!-- TAB CON 3: GỢI Ý TOP N TRƯỜNG PHÙ HỢP (MULTI-CRITERIA SCORING + PORTFOLIO RE-RANKING) -->
    <div id="predict-mode-topn" class="hidden space-y-6">
        <form
            id="form-topn"
            hx-post="/predict-top-n"
            hx-target="#topn-results"
            hx-indicator="#skeleton-topn"
            class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-6"
        >
            <input type="hidden" name="algorithm" id="algo-input-topn" value="both" />
            <div class="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
                <div class="md:col-span-4">
                    <label for="topn-block-select" class="block caption-3 text-zinc-600 mb-2">Tổ hợp xét tuyển</label>
                    <select name="block_code" id="topn-block-select" required onchange="syncBlockAcrossTabs(this.value, 'topn')"
                        class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                        <option value="" disabled selected>Chọn tổ hợp xét tuyển</option>
                        {% for b in blocks_info %}
                        <option value="{{ b.code }}"
                            data-s1="{{ b.subjects[0] }}"
                            data-s2="{{ b.subjects[1] }}"
                            data-s3="{{ b.subjects[2] }}">
                            {{ b.label }}
                        </option>
                        {% endfor %}
                    </select>
                </div>
                <div class="md:col-span-2">
                    <label id="topn-s1" class="block caption-3 text-zinc-600 mb-2">Điểm môn 1</label>
                    <input type="number" id="topn-score-1" name="score_1" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="" required oninput="syncScoreAcrossTabs(1, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-2">
                    <label id="topn-s2" class="block caption-3 text-zinc-600 mb-2">Điểm môn 2</label>
                    <input type="number" id="topn-score-2" name="score_2" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="" required oninput="syncScoreAcrossTabs(2, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-2">
                    <label id="topn-s3" class="block caption-3 text-zinc-600 mb-2">Điểm môn 3</label>
                    <input type="number" id="topn-score-3" name="score_3" step="0.05" min="0" max="10" placeholder="0.00 đến 10.00" value="" required oninput="syncScoreAcrossTabs(3, this.value)"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring motion-color" />
                </div>
                <div class="md:col-span-2">
                    <label for="topn-region" class="block caption-3 text-zinc-600 mb-2">Khu vực muốn học (Tùy chọn)</label>
                    <select name="preferred_region" id="topn-region"
                        class="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 body-5 text-zinc-900 focus-ring motion-color">
                        <option value="">Tất cả khu vực</option>
                        <option value="Miền Bắc">Miền Bắc</option>
                        <option value="Miền Trung & Tây Nguyên">Miền Trung &amp; Tây Nguyên</option>
                        <option value="Miền Nam">Miền Nam</option>
                    </select>
                </div>

                <div class="md:col-span-5">
                    <label for="topn-major-query" class="block caption-3 text-zinc-600 mb-2">Ngành nghề yêu thích hoặc mô tả sở thích (Tùy chọn)</label>
                    <input type="text" name="major_query" id="topn-major-query"
                        placeholder="VD: Khoa học máy tính, 'thích máy tính', 'giáo viên'..."
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-6 text-zinc-900 focus-ring bg-white motion-color" />
                </div>
                <div class="md:col-span-5 relative">
                    <label for="topn-school-input" class="block caption-3 text-zinc-600 mb-2">Trường học yêu thích (Tùy chọn)</label>
                    <input type="text" name="preferred_school" id="topn-school-input" autocomplete="off"
                        placeholder="Gõ tên hoặc mã trường bạn yêu thích (có thể bỏ trống)..."
                        onfocus="showTopNSchoolSuggestions()" oninput="filterTopNSchoolSuggestions()"
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-6 text-zinc-900 focus-ring bg-white motion-color" />
                    <div id="topn-school-suggest-box" class="hidden absolute left-0 right-0 mt-1 bg-white border border-zinc-200 rounded-lg shadow-lg max-h-60 overflow-y-auto z-40 body-6 text-zinc-700"></div>
                </div>
                <div class="md:col-span-2">
                    <label for="topn-count-input" class="block caption-3 text-zinc-600 mb-2">Số lượng nguyện vọng (N)</label>
                    <input type="number" name="top_n" id="topn-count-input" min="3" max="30" step="1" value="10" required
                        class="w-full rounded-lg border border-zinc-300 px-3 py-2 body-4 font-mono text-zinc-950 focus-ring bg-white motion-color" />
                </div>
            </div>

            <div class="flex flex-wrap items-center justify-between gap-3">
                <p class="caption-5 text-zinc-500">Chiến lược phân tầng Top N: 20% Mạo hiểm (NV ưu tiên) • 50% Vừa sức (NV trọng tâm) • 30% An toàn (NV khóa sổ).</p>
                <button type="submit" class="btn-primary button-md inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
                    <i class="ph ph-ranking text-base" aria-hidden="true"></i>
                    <span>Gợi ý Top N trường phù hợp</span>
                </button>
            </div>
        </form>

        <div id="skeleton-topn" class="htmx-indicator space-y-4">
            <div class="bg-white border border-zinc-200 rounded-2xl p-6 space-y-4">
                <div class="skeleton-bar h-6 w-64 rounded"></div>
                <div class="grid grid-cols-2 lg:grid-cols-4 gap-3">
                    <div class="skeleton-bar h-20 rounded-xl"></div>
                    <div class="skeleton-bar h-20 rounded-xl"></div>
                    <div class="skeleton-bar h-20 rounded-xl"></div>
                    <div class="skeleton-bar h-20 rounded-xl"></div>
                </div>
                <div class="skeleton-bar h-48 rounded-xl"></div>
            </div>
        </div>

        <div id="topn-results">
            <div class="bg-white rounded-2xl border border-zinc-200 p-10 text-center space-y-3">
                <div class="w-12 h-12 rounded-lg bg-zinc-100 border border-zinc-200 flex items-center justify-center mx-auto text-zinc-700">
                    <i class="ph ph-ranking text-2xl" aria-hidden="true"></i>
                </div>
                <h3 class="title-2 text-zinc-950">Xếp hạng đa tiêu chí và tối ưu danh mục Top N nguyện vọng</h3>
                <p class="body-6 text-zinc-500 max-w-lg mx-auto">Nhập thêm khu vực, mô tả ngành nghề yêu thích hoặc trường mong muốn nhập số lượng nguyện vọng N rồi nhấn Gợi ý Top N trường phù hợp.</p>
            </div>
        </div>
    </div>
</section>

<!-- ========================================================================= -->
<!-- TAB 4: TRANG SO SÁNH KNN VÀ NAÏVE BAYES                                   -->
<!-- ========================================================================= -->
<section id="tab-panel-compare" class="tab-panel hidden space-y-6">
    <div class="reveal-section">
        <h2 class="heading-4 text-zinc-950">So sánh hiệu năng thuật toán KNN và Gaussian Naïve Bayes</h2>
        <p class="body-6 text-zinc-600 mt-2 max-w-[680px]">
            Đầu vào <code class="font-mono text-zinc-900">X</code> chỉ xét điểm thi 2026 cùng điểm chuẩn 2024 và 2025; kết quả đầu ra <code class="font-mono text-zinc-900">y</code> được đối chứng với điểm chuẩn năm 2026.
        </p>
    </div>

    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 reveal-section">
        <div class="bg-white p-6 rounded-2xl border border-zinc-200">
            <div class="caption-3 text-zinc-500">Accuracy • KNN (K={{ metrics.knn.optimal_k }})</div>
            <div class="heading-4 font-mono text-zinc-950 mt-2">{{ "%.2f"|format(metrics.knn.accuracy) }}%</div>
            <div class="caption-5 text-zinc-500 mt-1">F1 Score: {{ "%.2f"|format(metrics.knn.f1_score) }}% • KD Tree Weighted</div>
        </div>
        <div class="bg-white p-6 rounded-2xl border border-zinc-200">
            <div class="caption-3 text-zinc-500">Accuracy • Gaussian Naïve Bayes</div>
            <div class="heading-4 font-mono text-zinc-950 mt-2">{{ "%.2f"|format(metrics.naive_bayes.accuracy) }}%</div>
            <div class="caption-5 text-zinc-500 mt-1">F1 Score: {{ "%.2f"|format(metrics.naive_bayes.f1_score) }}% • var_smoothing=1e-9</div>
        </div>
        <div class="bg-white p-6 rounded-2xl border border-zinc-200">
            <div class="caption-3 text-zinc-500">Train Time (ms)</div>
            <div class="title-1 font-mono text-zinc-950 mt-2">KNN: {{ "%.3f"|format(metrics.knn.train_time_ms) }} ms</div>
            <div class="caption-5 text-zinc-500 mt-1">Naïve Bayes: {{ "%.3f"|format(metrics.naive_bayes.train_time_ms) }} ms</div>
        </div>
        <div class="bg-white p-6 rounded-2xl border border-zinc-200">
            <div class="caption-3 text-zinc-500">Inference / 1 mẫu (ms)</div>
            <div class="title-1 font-mono text-zinc-950 mt-2">NB: {{ "%.4f"|format(metrics.naive_bayes.inference_time_ms) }} ms</div>
            <div class="caption-5 text-zinc-500 mt-1">KNN: {{ "%.4f"|format(metrics.knn.inference_time_ms) }} ms</div>
        </div>
    </div>

    <div class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-4 reveal-section">
        <h3 class="title-1 text-zinc-950">Bảng đối chiếu chi tiết các chỉ số đánh giá trên tập Test</h3>
        <div class="overflow-x-auto rounded-lg border border-zinc-200">
            <table class="min-w-full divide-y divide-zinc-200 body-6">
                <thead class="bg-zinc-100 caption-3 text-zinc-600">
                    <tr>
                        <th class="px-4 py-3 text-left">Mô hình học máy</th>
                        <th class="px-4 py-3 text-center">Accuracy (%)</th>
                        <th class="px-4 py-3 text-center">Precision (%)</th>
                        <th class="px-4 py-3 text-center">Recall (%)</th>
                        <th class="px-4 py-3 text-center">F1 Score (%)</th>
                        <th class="px-4 py-3 text-center">Train Time (ms)</th>
                        <th class="px-4 py-3 text-center">Inference / 1 mẫu (ms)</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-zinc-100 bg-white">
                    <tr class="hover:bg-zinc-50 motion-color">
                        <td class="px-4 py-4 font-semibold text-zinc-950">K Nearest Neighbors (K={{ metrics.knn.optimal_k }}, kd_tree, distance)</td>
                        <td class="px-4 py-4 text-center font-mono font-semibold text-zinc-950">{{ "%.2f"|format(metrics.knn.accuracy) }}%</td>
                        <td class="px-4 py-4 text-center font-mono">{{ "%.2f"|format(metrics.knn.precision) }}%</td>
                        <td class="px-4 py-4 text-center font-mono">{{ "%.2f"|format(metrics.knn.recall) }}%</td>
                        <td class="px-4 py-4 text-center font-mono font-semibold text-zinc-950">{{ "%.2f"|format(metrics.knn.f1_score) }}%</td>
                        <td class="px-4 py-4 text-center font-mono">{{ "%.3f"|format(metrics.knn.train_time_ms) }} ms</td>
                        <td class="px-4 py-4 text-center font-mono">{{ "%.4f"|format(metrics.knn.inference_time_ms) }} ms</td>
                    </tr>
                    <tr class="hover:bg-zinc-50 motion-color">
                        <td class="px-4 py-4 font-semibold text-zinc-950">Gaussian Naïve Bayes (var_smoothing=1e-9)</td>
                        <td class="px-4 py-4 text-center font-mono font-semibold text-zinc-950">{{ "%.2f"|format(metrics.naive_bayes.accuracy) }}%</td>
                        <td class="px-4 py-4 text-center font-mono">{{ "%.2f"|format(metrics.naive_bayes.precision) }}%</td>
                        <td class="px-4 py-4 text-center font-mono">{{ "%.2f"|format(metrics.naive_bayes.recall) }}%</td>
                        <td class="px-4 py-4 text-center font-mono font-semibold text-zinc-950">{{ "%.2f"|format(metrics.naive_bayes.f1_score) }}%</td>
                        <td class="px-4 py-4 text-center font-mono">{{ "%.3f"|format(metrics.naive_bayes.train_time_ms) }} ms</td>
                        <td class="px-4 py-4 text-center font-mono">{{ "%.4f"|format(metrics.naive_bayes.inference_time_ms) }} ms</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6 reveal-section">
        <div class="bg-white p-6 rounded-2xl border border-zinc-200 space-y-4">
            <h3 class="title-2 text-zinc-950">1. Biểu đồ so sánh Accuracy, Precision, Recall và F1 Score (%)</h3>
            <div class="h-72"><canvas id="metricsComparisonChart"></canvas></div>
        </div>
        <div class="bg-white p-6 rounded-2xl border border-zinc-200 space-y-4">
            <h3 class="title-2 text-zinc-950">2. Đường cong khảo sát tham số K tối ưu của KNN</h3>
            <div class="h-72"><canvas id="elbowKChart"></canvas></div>
        </div>
    </div>
</section>

<script>
const INITIAL_TAB = "{{ active_tab }}";
let explorerChart = null;
let compareChartsInitialized = false;

function switchTab(tabName) {
    document.querySelectorAll('.tab-panel').forEach(el => el.classList.add('hidden'));
    const target = document.getElementById('tab-panel-' + tabName);
    if (target) {
        target.classList.remove('hidden');
        target.querySelectorAll('.reveal-section').forEach(s => s.classList.add('is-visible'));
        if (tabName === 'intro') {
            replayHeroSketch();
        }
    }

    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('bg-zinc-950', 'text-white');
        btn.classList.add('text-zinc-600', 'hover:bg-zinc-100', 'hover:text-zinc-950');
        btn.removeAttribute('aria-current');
    });
    const activeBtn = document.getElementById('tab-btn-' + tabName);
    if (activeBtn) {
        activeBtn.classList.add('bg-zinc-950', 'text-white');
        activeBtn.classList.remove('text-zinc-600', 'hover:bg-zinc-100', 'hover:text-zinc-950');
        activeBtn.setAttribute('aria-current', 'page');
    }

    if (tabName === 'stats' && !explorerChart) {
        renderExplorerChart(
            {{ default_dist.bin_labels | tojson }},
            {{ default_dist.counts | tojson }},
            'Khối {{ default_dist.block_code }} • {{ default_dist.scope_label }}'
        );
    }
    if (tabName === 'compare' && !compareChartsInitialized) {
        initCompareCharts();
        compareChartsInitialized = true;
    }
}

let currentPredictMode = 'suggest';
let currentBlockSchoolsList = [];

function onSharedAlgorithmChange(algoVal) {
    ['algo-input-suggest', 'algo-input-school', 'algo-input-topn'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.value = algoVal;
    });

    const formMap = { suggest: 'form-suggest', school: 'form-school', topn: 'form-topn' };
    const activeForm = document.getElementById(formMap[currentPredictMode] || 'form-suggest');
    if (activeForm && activeForm.checkValidity()) {
        htmx.trigger(activeForm, 'submit');
    }
}

function switchPredictMode(mode) {
    currentPredictMode = mode;
    const modes = ['suggest', 'school', 'topn'];
    modes.forEach(m => {
        const panel = document.getElementById('predict-mode-' + m);
        const btn = document.getElementById('pmode-btn-' + m);
        if (panel) panel.classList.toggle('hidden', m !== mode);
        if (btn) {
            btn.className = (m === mode)
                ? 'button-sm px-3 py-2 rounded-lg bg-zinc-950 text-white motion-ui focus-ring active:scale-[0.98]'
                : 'button-sm px-3 py-2 rounded-lg text-zinc-600 hover:bg-zinc-100 hover:text-zinc-950 motion-ui focus-ring active:scale-[0.98]';
        }
    });
}

function syncScoreAcrossTabs(idx, val) {
    const ids = [
        'suggest-score-' + idx,
        'school-score-' + idx,
        'topn-score-' + idx
    ];
    ids.forEach(id => {
        const el = document.getElementById(id);
        if (el && el.value !== val) {
            el.value = val;
        }
    });
}

async function syncBlockAcrossTabs(blockVal, sourceTab) {
    const selectConfigs = [
        { id: 'block-select', l1: 'label-s1', l2: 'label-s2', l3: 'label-s3' },
        { id: 'school-block-select', l1: 'sch-s1', l2: 'sch-s2', l3: 'sch-s3' },
        { id: 'topn-block-select', l1: 'topn-s1', l2: 'topn-s2', l3: 'topn-s3' }
    ];
    selectConfigs.forEach(cfg => {
        const sel = document.getElementById(cfg.id);
        if (sel) {
            sel.value = blockVal;
            updateSubjectLabels(sel, cfg.l1, cfg.l2, cfg.l3);
        }
    });

    if (!blockVal) {
        currentBlockSuggestions = [];
        currentBlockSchoolsList = [];
        return;
    }

    // 1. Nạp đề xuất trường + ngành cho Tab 1
    try {
        const respSug = await fetch(`/api/suggestions?block_code=${encodeURIComponent(blockVal)}`);
        const dataSug = await respSug.json();
        currentBlockSuggestions = dataSug.items || [];
    } catch (e) {}

    // 2. Nạp danh sách trường theo tổ hợp cho Tab 2 và gợi ý trường cho Tab 3
    try {
        const respSch = await fetch(`/api/schools-by-block?block_code=${encodeURIComponent(blockVal)}`);
        const dataSch = await respSch.json();
        const schools = dataSch.schools || [];
        currentBlockSchoolsList = schools.map(s => `[${s.code}] ${s.name}`);

        const schSel = document.getElementById('school-select');
        const majSel = document.getElementById('school-major-select');
        if (schSel) {
            const prevSchool = schSel.value;
            schSel.innerHTML = '<option value="" disabled selected>Chọn trường đại học</option>';
            let stillExists = false;
            schools.forEach(s => {
                const opt = document.createElement('option');
                opt.value = s.code;
                opt.textContent = `[${s.code}] ${s.name}`;
                schSel.appendChild(opt);
                if (s.code === prevSchool) stillExists = true;
            });
            if (stillExists && prevSchool) {
                schSel.value = prevSchool;
                loadMajorsForSchool(prevSchool);
            } else if (majSel) {
                majSel.innerHTML = '<option value="">Tất cả các ngành của trường</option>';
            }
        }
    } catch (e) {}
}

function showTopNSchoolSuggestions() {
    const blkEl = document.getElementById('topn-block-select');
    const box = document.getElementById('topn-school-suggest-box');
    if (!box) return;
    if (blkEl && !blkEl.value) {
        box.innerHTML = '<div class="px-3 py-2 caption-4 text-amber-800 bg-amber-50">Vui lòng chọn tổ hợp xét tuyển trước để hệ thống đề xuất trường phù hợp.</div>';
        box.classList.remove('hidden');
        return;
    }
    if (currentBlockSchoolsList.length > 0) {
        filterTopNSchoolSuggestions();
        box.classList.remove('hidden');
    }
}

function filterTopNSchoolSuggestions() {
    const inp = document.getElementById('topn-school-input');
    const box = document.getElementById('topn-school-suggest-box');
    if (!inp || !box) return;
    const q = inp.value.trim().toLowerCase();
    const matched = currentBlockSchoolsList.filter(it => !q || it.toLowerCase().includes(q)).slice(0, 40);
    if (matched.length === 0) {
        box.classList.add('hidden');
        return;
    }
    box.innerHTML = '';
    matched.forEach(item => {
        const div = document.createElement('div');
        div.className = 'px-3 py-2 hover:bg-zinc-100 hover:text-zinc-950 cursor-pointer truncate motion-color';
        div.textContent = item;
        div.onmousedown = () => {
            inp.value = item;
            box.classList.add('hidden');
        };
        box.appendChild(div);
    });
    box.classList.remove('hidden');
}

function exportTopNWishlistExcel() {
    const table = document.getElementById('topn-wishlist-table');
    if (!table) return;
    const metaBlock = table.getAttribute('data-block') || '';
    const metaScore = table.getAttribute('data-score') || '';
    const metaCount = table.getAttribute('data-count') || 'N';

    const bodyRows = Array.from(table.querySelectorAll('tbody tr'));
    const rowsHtml = bodyRows.map((tr, idx) => {
        const tds = tr.querySelectorAll('td');
        const colRank = tds[0] ? tds[0].innerText.trim() : '';
        const colTier = tds[1] ? tds[1].innerText.trim() : '';
        const colSchool = tds[2] ? tds[2].innerText.replace(/\\n+/g, ' - ').replace(/\\s+/g, ' ').trim() : '';
        const colMajor = tds[3] ? tds[3].innerText.replace(/\\n+/g, ' • ').replace(/\\s+/g, ' ').trim() : '';
        const colFit = tds[4] ? tds[4].innerText.trim() : '';

        let tierBg = '#ECFDF5';
        let tierColor = '#065F46';
        if (colTier.includes('Vừa sức')) {
            tierBg = '#FFFBEB';
            tierColor = '#92400E';
        } else if (colTier.includes('Mạo hiểm')) {
            tierBg = '#FFF1F2';
            tierColor = '#9F1239';
        }
        const rowBg = (idx % 2 === 1) ? '#FAFAFA' : '#FFFFFF';

        return `<tr style="background:${rowBg};">
            <td style="border:1px solid #D4D4D8;padding:10px 12px;text-align:center;font-weight:bold;color:#09090B;">${colRank}</td>
            <td style="border:1px solid #D4D4D8;padding:10px 14px;text-align:left;font-weight:bold;background:${tierBg};color:${tierColor};">${colTier}</td>
            <td style="border:1px solid #D4D4D8;padding:10px 16px;text-align:left;color:#09090B;">${colSchool}</td>
            <td style="border:1px solid #D4D4D8;padding:10px 16px;text-align:left;color:#18181B;">${colMajor}</td>
            <td style="border:1px solid #D4D4D8;padding:10px 14px;text-align:center;font-weight:bold;color:#09090B;">${colFit}</td>
        </tr>`;
    }).join('');

    const excelHtml = `<!DOCTYPE html>
<html xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:x="urn:schemas-microsoft-com:office:excel" xmlns="http://www.w3.org/TR/REC-html40">
<head>
<meta charset="UTF-8">
<style>
    body { font-family: 'Times New Roman', Arial, sans-serif; color: #09090B; }
    table { border-collapse: collapse; width: 100%; }
</style>
</head>
<body>
    <table>
        <tr>
            <td colspan="5" style="font-size:15pt;font-weight:bold;padding:12px 8px;text-align:center;background:#18181B;color:#FFFFFF;">
                DANH SÁCH TOP ${metaCount} NGUYỆN VỌNG ĐẠI HỌC PHÙ HỢP NĂM 2026
            </td>
        </tr>
        <tr>
            <td colspan="5" style="font-size:11pt;padding:8px 12px;text-align:center;background:#F4F4F5;color:#27272A;border:1px solid #D4D4D8;">
                Tổ hợp xét tuyển: <b>${metaBlock}</b> &nbsp;|&nbsp; Tổng điểm 3 môn: <b>${metaScore} / 30.0</b> &nbsp;|&nbsp; Hệ thống UniRecommend 2026
            </td>
        </tr>
        <tr><td colspan="5" style="height:8px;"></td></tr>
        <tr style="background:#E4E4E7;color:#09090B;font-weight:bold;font-size:11pt;">
            <th style="border:1px solid #A1A1AA;padding:10px 12px;width:90px;text-align:center;">Thứ tự</th>
            <th style="border:1px solid #A1A1AA;padding:10px 14px;width:210px;text-align:left;">Chiến lược NV</th>
            <th style="border:1px solid #A1A1AA;padding:10px 16px;width:360px;text-align:left;">Mã và Tên trường</th>
            <th style="border:1px solid #A1A1AA;padding:10px 16px;width:340px;text-align:left;">Ngành học và Khu vực</th>
            <th style="border:1px solid #A1A1AA;padding:10px 14px;width:150px;text-align:center;">Điểm độ phù hợp</th>
        </tr>
        ${rowsHtml}
    </table>
</body>
</html>`;

    const blob = new Blob(['\\uFEFF' + excelHtml], { type: 'application/vnd.ms-excel;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Danh_sach_Top${metaCount}_Nguyen_vong_2026.xls`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function updateSubjectLabels(selectEl, id1, id2, id3) {
    const opt = selectEl.options[selectEl.selectedIndex];
    if (!opt) return;
    const s1 = opt.getAttribute('data-s1');
    const s2 = opt.getAttribute('data-s2');
    const s3 = opt.getAttribute('data-s3');
    if (s1) document.getElementById(id1).textContent = s1;
    if (s2) document.getElementById(id2).textContent = s2;
    if (s3) document.getElementById(id3).textContent = s3;
}

const ALL_PROVINCES_2026 = {{ provinces_list | tojson }};

function populateProvincesByRegion(regionVal) {
    const provSel = document.getElementById('dist-province');
    if (!provSel) return;
    provSel.innerHTML = '<option value="">Tất cả tỉnh và thành phố</option>';
    const filtered = (!regionVal || regionVal === 'Toàn quốc')
        ? ALL_PROVINCES_2026
        : ALL_PROVINCES_2026.filter(p => p.region === regionVal || p.subregion === regionVal);
    filtered.forEach(p => {
        const opt = document.createElement('option');
        opt.value = String(p.id);
        opt.textContent = `[${p.code}] ${p.name}`;
        provSel.appendChild(opt);
    });
    provSel.value = '';
}

function onRegionChange() {
    const regionVal = document.getElementById('dist-region').value;
    populateProvincesByRegion(regionVal);
    loadDistributionChart();
}

async function loadDistributionChart() {
    const blk = document.getElementById('dist-block').value;
    const region = document.getElementById('dist-region').value;
    const prov = document.getElementById('dist-province').value;
    const url = `/api/distribution?block_code=${encodeURIComponent(blk)}&region=${encodeURIComponent(region)}&province_id=${encodeURIComponent(prov)}`;
    const resp = await fetch(url);
    const data = await resp.json();

    document.getElementById('stat-count').textContent = data.total_candidates.toLocaleString('en-US');
    document.getElementById('stat-mean').textContent = data.mean_score.toFixed(2);
    document.getElementById('stat-median').textContent = data.median_score.toFixed(2);
    document.getElementById('stat-std').textContent = data.std_score.toFixed(2);
    document.getElementById('stat-minmax').textContent = `${data.max_score.toFixed(2)} / ${data.min_score.toFixed(2)}`;
    document.getElementById('dist-chart-title').textContent = `Phổ điểm khối ${data.block_code} (${data.subjects.join(' + ')}) • ${data.scope_label}`;

    renderExplorerChart(data.bin_labels, data.counts, `Số thí sinh (${data.scope_label})`);
}

function renderExplorerChart(labels, counts, datasetLabel) {
    const ctx = document.getElementById('explorerDistributionChart');
    if (!ctx) return;
    if (explorerChart) explorerChart.destroy();
    explorerChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: datasetLabel,
                data: counts,
                backgroundColor: 'rgba(16, 185, 129, 0.82)',
                borderColor: 'rgb(5, 150, 105)',
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true }, x: { ticks: { font: { size: 11 } } } }
        }
    });
}

let currentBlockSuggestions = [];

async function onMode1BlockChange(selectEl) {
    updateSubjectLabels(selectEl, 'label-s1', 'label-s2', 'label-s3');
    const blk = selectEl.value;
    document.getElementById('keyword-filter-input').value = '';
    if (!blk) {
        currentBlockSuggestions = [];
        return;
    }
    const resp = await fetch(`/api/suggestions?block_code=${encodeURIComponent(blk)}`);
    const data = await resp.json();
    currentBlockSuggestions = data.items || [];
    filterKeywordSuggestions();
}

function showKeywordSuggestions() {
    const blkEl = document.getElementById('block-select');
    const box = document.getElementById('keyword-suggest-box');
    if (blkEl && !blkEl.value) {
        box.innerHTML = '<div class="px-3 py-2 caption-4 text-amber-800 bg-amber-50">Vui lòng chọn tổ hợp xét tuyển trước để hệ thống đề xuất trường và ngành phù hợp.</div>';
        box.classList.remove('hidden');
        return;
    }
    if (currentBlockSuggestions.length > 0) {
        filterKeywordSuggestions();
        box.classList.remove('hidden');
    }
}

function filterKeywordSuggestions() {
    const inp = document.getElementById('keyword-filter-input');
    const box = document.getElementById('keyword-suggest-box');
    if (!inp || !box) return;
    const q = inp.value.trim().toLowerCase();
    const matched = currentBlockSuggestions.filter(it => !q || it.toLowerCase().includes(q)).slice(0, 40);
    if (matched.length === 0) {
        box.classList.add('hidden');
        return;
    }
    box.innerHTML = '';
    matched.forEach(item => {
        const div = document.createElement('div');
        div.className = 'px-3 py-2 hover:bg-zinc-100 hover:text-zinc-950 cursor-pointer truncate motion-color';
        div.textContent = item;
        div.onmousedown = () => {
            inp.value = item;
            box.classList.add('hidden');
        };
        box.appendChild(div);
    });
    box.classList.remove('hidden');
}

document.addEventListener('click', (e) => {
    const box = document.getElementById('keyword-suggest-box');
    const inp = document.getElementById('keyword-filter-input');
    if (box && inp && e.target !== inp && !box.contains(e.target)) {
        box.classList.add('hidden');
    }
    const tBox = document.getElementById('topn-school-suggest-box');
    const tInp = document.getElementById('topn-school-input');
    if (tBox && tInp && e.target !== tInp && !tBox.contains(e.target)) {
        tBox.classList.add('hidden');
    }
});

async function onMode2BlockChange(selectEl) {
    updateSubjectLabels(selectEl, 'sch-s1', 'sch-s2', 'sch-s3');
    const blk = selectEl.value;
    const schSel = document.getElementById('school-select');
    const majSel = document.getElementById('school-major-select');
    schSel.innerHTML = '<option value="" disabled selected>Chọn trường đại học</option>';
    majSel.innerHTML = '<option value="">Tất cả các ngành của trường</option>';
    if (!blk) return;
    const resp = await fetch(`/api/schools-by-block?block_code=${encodeURIComponent(blk)}`);
    const data = await resp.json();
    (data.schools || []).forEach(s => {
        const opt = document.createElement('option');
        opt.value = s.code;
        opt.textContent = `[${s.code}] ${s.name}`;
        schSel.appendChild(opt);
    });
}

async function loadMajorsForSchool(schoolCode) {
    const sel = document.getElementById('school-major-select');
    const blkEl = document.getElementById('school-block-select');
    const blk = blkEl ? blkEl.value : '';
    sel.innerHTML = '<option value="">Tất cả các ngành của trường</option>';
    if (!schoolCode) return;
    const resp = await fetch(`/api/majors-by-school?school_code=${encodeURIComponent(schoolCode)}&block_code=${encodeURIComponent(blk)}`);
    const data = await resp.json();
    (data.majors || []).forEach(m => {
        const opt = document.createElement('option');
        opt.value = m['Ma nganh'];
        opt.textContent = `[${m['Ma nganh']}] ${m['Ten nganh']} (${m['To hop mon']})`;
        sel.appendChild(opt);
    });
}

function initCompareCharts() {
    const knnM = {{ metrics.knn | tojson }};
    const nbM = {{ metrics.naive_bayes | tojson }};
    const elbowData = {{ metrics.elbow_k_search | tojson }};

    new Chart(document.getElementById('metricsComparisonChart'), {
        type: 'bar',
        data: {
            labels: ['Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1 Score (%)'],
            datasets: [
                { label: 'K Nearest Neighbors (KNN)', data: [knnM.accuracy, knnM.precision, knnM.recall, knnM.f1_score], backgroundColor: 'rgba(16, 185, 129, 0.85)', borderRadius: 6 },
                { label: 'Gaussian Naïve Bayes', data: [nbM.accuracy, nbM.precision, nbM.recall, nbM.f1_score], backgroundColor: 'rgba(239, 68, 68, 0.82)', borderRadius: 6 }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 60, max: 100 } } }
    });

    new Chart(document.getElementById('elbowKChart'), {
        type: 'line',
        data: {
            labels: elbowData.map(d => 'K = ' + d.k),
            datasets: [
                { label: 'F1 Score (%) theo K', data: elbowData.map(d => d.f1_score), borderColor: 'rgb(24, 24, 27)', backgroundColor: 'rgba(24, 24, 27, 0.08)', fill: true, tension: 0.3 },
                { label: 'Accuracy (%) theo K', data: elbowData.map(d => d.accuracy), borderColor: 'rgb(16, 185, 129)', borderDash: [5, 5], tension: 0.3 }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false }
    });
}

/* Scroll Reveal (Part B7) + Word-by-Word Tagline Reveal (Part B11) */
function initScrollAnimations() {
    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const sections = document.querySelectorAll('.reveal-section');
    if (prefersReduced || !('IntersectionObserver' in window)) {
        sections.forEach(s => s.classList.add('is-visible'));
    } else {
        const secObs = new IntersectionObserver((entries, obs) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('is-visible');
                    obs.unobserve(entry.target);
                }
            });
        }, { threshold: 0.12 });
        sections.forEach(s => secObs.observe(s));
    }

    const taglineEl = document.getElementById('tagline-reveal-text');
    if (!taglineEl) return;
    const rawText = taglineEl.textContent.trim();
    const words = rawText.split(/\\s+/);
    taglineEl.innerHTML = words.map(w => `<span class="reveal-word">${w}</span>`).join(' ');
    const wordSpans = Array.from(taglineEl.querySelectorAll('.reveal-word'));

    if (prefersReduced) {
        wordSpans.forEach(w => w.classList.add('is-revealed'));
        return;
    }

    let rafPending = false;
    function updateTaglineWords() {
        rafPending = false;
        const rect = taglineEl.getBoundingClientRect();
        const vh = window.innerHeight || 800;
        const startY = vh * 0.96;
        const endY = vh * 0.52;
        const docBottom = (window.scrollY + vh) >= (document.documentElement.scrollHeight - 36);
        let progress = docBottom ? 1 : Math.min(1, Math.max(0, (startY - rect.top) / Math.max(1, startY - endY)));
        if (rect.bottom <= vh - 20) progress = 1;
        const activeCount = Math.ceil(progress * wordSpans.length);
        wordSpans.forEach((span, idx) => {
            if (idx < activeCount) {
                span.classList.add('is-revealed');
            }
        });
    }

    const tagObs = new IntersectionObserver((entries) => {
        if (entries[0] && entries[0].isIntersecting) {
            updateTaglineWords();
        }
    }, { threshold: 0.05 });
    tagObs.observe(taglineEl);

    window.addEventListener('scroll', () => {
        if (!rafPending) {
            rafPending = true;
            requestAnimationFrame(updateTaglineWords);
        }
    }, { passive: true });
    updateTaglineWords();
}

function replayHeroSketch() {
    const svg = document.getElementById('hero-sketch-svg');
    if (!svg) return;
    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const paths = svg.querySelectorAll('.draw-stroke');
    paths.forEach(el => {
        const len = el.getTotalLength ? Math.ceil(el.getTotalLength()) : 400;
        el.style.setProperty('--path-len', String(len));
        el.classList.remove('is-drawn');
        if (prefersReduced) {
            el.classList.add('is-drawn');
        }
    });
    const hw = svg.querySelector('.hero-handwriting');
    if (hw) {
        hw.classList.remove('is-drawn');
        if (prefersReduced) hw.classList.add('is-drawn');
    }
    if (!prefersReduced) {
        void svg.getBoundingClientRect();
        requestAnimationFrame(() => {
            paths.forEach(el => el.classList.add('is-drawn'));
            if (hw) hw.classList.add('is-drawn');
        });
    }
}

document.addEventListener('DOMContentLoaded', () => {
    switchTab(INITIAL_TAB);
    initScrollAnimations();
});
</script>
{% endblock %}
""",
    "app/templates/partials/score_analysis.html": """<div class="bg-white rounded-2xl border border-zinc-200 p-6 mb-6">
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        <div class="lg:col-span-5 space-y-4">
            <div class="inline-flex items-center px-3 py-1 rounded-full caption-4 bg-zinc-100 text-zinc-800 border border-zinc-200">
                Vị thế thí sinh trên phổ điểm 2026 • Tổ hợp {{ analysis.block_code }}
            </div>
            <h3 class="heading-5 text-zinc-950">
                Tổng điểm 3 môn: <span class="font-mono text-zinc-950">{{ "%.2f"|format(analysis.total_score) }}</span> / 30.0
            </h3>
            <p class="body-6 text-zinc-600">
                Tổ hợp <strong class="font-semibold text-zinc-950">{{ analysis.block_code }}</strong> ({{ analysis.subjects|join(" + ") }}):
                Điểm nằm trong <strong class="font-semibold text-emerald-700">Top {{ "%.2f"|format(analysis.top_percent) }}%</strong>
                toàn quốc, vượt qua <strong class="font-semibold text-zinc-950">{{ "%.2f"|format(analysis.percentile) }}%</strong> thí sinh năm 2026.
            </p>
            <div class="grid grid-cols-3 gap-3 pt-2">
                <div class="bg-zinc-50 p-3 rounded-lg border border-zinc-200 text-center">
                    <div class="caption-5 text-zinc-500">Điểm TB 2026</div>
                    <div class="title-3 font-mono text-zinc-950 mt-1">{{ "%.2f"|format(analysis.mean_score) }}</div>
                </div>
                <div class="bg-zinc-50 p-3 rounded-lg border border-zinc-200 text-center">
                    <div class="caption-5 text-zinc-500">Trung vị</div>
                    <div class="title-3 font-mono text-zinc-950 mt-1">{{ "%.2f"|format(analysis.median_score) }}</div>
                </div>
                <div class="bg-zinc-50 p-3 rounded-lg border border-zinc-200 text-center">
                    <div class="caption-5 text-zinc-500">Độ lệch chuẩn</div>
                    <div class="title-3 font-mono text-zinc-950 mt-1">{{ "%.2f"|format(analysis.std_score) }}</div>
                </div>
            </div>
        </div>
        <div class="lg:col-span-7">
            <div class="bg-zinc-50 rounded-xl p-4 border border-zinc-200">
                <div class="flex items-center justify-between mb-2">
                    <span class="caption-3 text-zinc-600">Phổ điểm 2026 ({{ analysis.khoi_col }})</span>
                    <span class="caption-4 text-amber-700">Cột cam biểu thị vị trí của bạn</span>
                </div>
                <div class="h-52"><canvas id="scoreDistributionChart-{{ chart_uid|default('main') }}"></canvas></div>
            </div>
        </div>
    </div>
</div>

<script>
(function() {
    const uid = "{{ chart_uid|default('main') }}";
    const ctx = document.getElementById('scoreDistributionChart-' + uid);
    if (!ctx) return;
    window.scoreCharts = window.scoreCharts || {};
    if (window.scoreCharts[uid]) window.scoreCharts[uid].destroy();
    const labels = {{ analysis.bin_labels | tojson }};
    const counts = {{ analysis.bin_counts | tojson }};
    const studentIdx = {{ analysis.student_bin_idx }};
    window.scoreCharts[uid] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Số thí sinh',
                data: counts,
                backgroundColor: labels.map((_, i) => i === studentIdx ? 'rgba(234, 88, 12, 0.92)' : 'rgba(16, 185, 129, 0.72)'),
                borderRadius: 4
            }]
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
    });
})();
</script>
""",
    "app/templates/partials/recommendation_list.html": """{% include 'partials/score_analysis.html' %}

<div class="flex flex-wrap items-center justify-between gap-4 mb-6 bg-white px-6 py-4 rounded-2xl border border-zinc-200">
    <div class="body-4 text-zinc-900">
        Kết quả dự đoán ({{ 'KNN và Gaussian Naïve Bayes' if selected_algo == 'both' else ('Chỉ K Nearest Neighbors (KNN)' if selected_algo == 'knn' else 'Chỉ Gaussian Naïve Bayes') }})
    </div>
    <div class="caption-4 text-zinc-500">
        Khớp thực tế ĐC 2026: <strong class="font-mono font-semibold text-emerald-700">{{ "%.2f"|format(recs.matched_2026_accuracy) }}%</strong> ({{ recs.total_matched }} ngành) • Suy luận: <strong class="font-mono font-semibold text-zinc-900">{{ "%.3f"|format(recs.inference_ms) }} ms</strong>
    </div>
</div>

<div class="space-y-6">
    {% for grp_title, grp_color, grp_items in [
        ('Nhóm 1: Nguyện vọng An toàn (Xác suất cao)', 'emerald', recs.safe_list),
        ('Nhóm 2: Nguyện vọng Vừa sức (Cân nhắc trọng tâm)', 'amber', recs.fit_list),
        ('Nhóm 3: Nguyện vọng Mạo hiểm (Thử sức NV1)', 'rose', recs.risk_list)
    ] %}
    <section class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
            <h4 class="title-2 text-zinc-950">{{ grp_title }}</h4>
            <span class="px-3 py-1 rounded-full caption-3 bg-{{ grp_color }}-50 text-{{ grp_color }}-800 border border-{{ grp_color }}-200 whitespace-nowrap">{{ grp_items|length }} ngành</span>
        </div>
        <div class="overflow-x-auto rounded-lg border border-zinc-200">
            <table class="min-w-full divide-y divide-zinc-200 body-6">
                <thead class="bg-zinc-100 caption-3 text-zinc-600">
                    <tr>
                        <th class="px-4 py-3 text-left">Mã và Tên trường</th>
                        <th class="px-4 py-3 text-left">Mã và Tên ngành</th>
                        <th class="px-3 py-3 text-center whitespace-nowrap">ĐC 2024</th>
                        <th class="px-3 py-3 text-center whitespace-nowrap">ĐC 2025</th>
                        <th class="px-3 py-3 text-center whitespace-nowrap">Lệch 2025</th>
                        {% if selected_algo in ('both', 'knn') %}
                        <th class="px-4 py-3 text-center whitespace-nowrap">Dự đoán KNN</th>
                        {% endif %}
                        {% if selected_algo in ('both', 'naive_bayes') %}
                        <th class="px-4 py-3 text-center whitespace-nowrap">Dự đoán Naïve Bayes</th>
                        {% endif %}
                        <th class="px-4 py-3 text-center whitespace-nowrap">Đối chứng ĐC 2026 (y)</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-zinc-100 bg-white">
                    {% for item in grp_items %}
                    <tr class="hover:bg-zinc-50 motion-color">
                        <td class="px-4 py-3"><div class="font-semibold text-zinc-950">{{ item.ma_truong }}</div><div class="caption-5 text-zinc-600">{{ item.ten_truong }}</div></td>
                        <td class="px-4 py-3"><div class="font-medium text-zinc-900">{{ item.ten_nganh }}</div><div class="caption-5 text-zinc-500">Mã: {{ item.ma_nganh }} • {{ item.to_hop }}</div></td>
                        <td class="px-3 py-3 text-center font-mono text-zinc-600">{{ "%.2f"|format(item.diem_chuan_2024) }}</td>
                        <td class="px-3 py-3 text-center font-mono font-semibold text-zinc-900">{{ "%.2f"|format(item.diem_chuan_2025) }}</td>
                        <td class="px-3 py-3 text-center font-mono font-semibold">{{ "%+.2f"|format(item.do_lech_2025) }}</td>
                        {% if selected_algo in ('both', 'knn') %}
                        <td class="px-4 py-3 text-center">
                            {% set kc = 'emerald' if item.knn_label == 'An toàn' else ('amber' if item.knn_label == 'Vừa sức' else 'rose') %}
                            <div class="font-mono font-semibold text-zinc-950">{{ "%.1f"|format(item.knn_prob) }}%</div>
                            <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-3 bg-{{ kc }}-50 text-{{ kc }}-800 border border-{{ kc }}-200">{{ item.knn_label }}</span>
                        </td>
                        {% endif %}
                        {% if selected_algo in ('both', 'naive_bayes') %}
                        <td class="px-4 py-3 text-center">
                            {% set nc = 'emerald' if item.nb_label == 'An toàn' else ('amber' if item.nb_label == 'Vừa sức' else 'rose') %}
                            <div class="font-mono font-semibold text-zinc-950">{{ "%.1f"|format(item.nb_prob) }}%</div>
                            <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-3 bg-{{ nc }}-50 text-{{ nc }}-800 border border-{{ nc }}-200">{{ item.nb_label }}</span>
                        </td>
                        {% endif %}
                        <td class="px-4 py-3 text-center">
                            <div class="font-mono font-semibold text-zinc-950 whitespace-nowrap">{{ "%.2f"|format(item.diem_chuan_2026) }} ({{ "%+.2f"|format(item.do_lech_2026) }})</div>
                            {% set tc = 'emerald' if item.true_label_2026 == 'An toàn' else ('amber' if item.true_label_2026 == 'Vừa sức' else 'rose') %}
                            <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-4 bg-{{ tc }}-50 text-{{ tc }}-800 border border-{{ tc }}-200">{{ item.true_label_2026 }}</span>
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </section>
    {% endfor %}
</div>
""",
    "app/templates/partials/school_check_result.html": """{% if analysis %}
    {% include 'partials/score_analysis.html' %}
{% endif %}

<div class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-4">
    {% if not res.found %}
    <div class="p-4 text-center space-y-2">
        <div class="title-3 text-amber-800">Trường {{ res.school_code }} không có dữ liệu tuyển sinh cho tổ hợp {{ res.block_code }}.</div>
        {% if res.available_blocks %}
        <p class="caption-2 text-zinc-600">Các tổ hợp trường này có xét tuyển: <strong class="font-semibold text-zinc-950">{{ res.available_blocks | join(', ') }}</strong>. Vui lòng chọn lại tổ hợp phù hợp.</p>
        {% endif %}
    </div>
    {% else %}
    <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
            <h4 class="title-2 text-zinc-950">Đánh giá mức độ phù hợp: [{{ res.school_code }}] {{ res.school_name }}</h4>
            <p class="caption-2 text-zinc-600 mt-1">
                Thuật toán: <strong class="font-semibold text-zinc-950">{{ 'KNN và Gaussian Naïve Bayes' if selected_algo == 'both' else ('Chỉ KNN' if selected_algo == 'knn' else 'Chỉ Gaussian Naïve Bayes') }}</strong> • Tổng điểm {{ res.block_code }}: <strong class="font-mono font-semibold text-zinc-950">{{ "%.2f"|format(total_score) }} điểm</strong> • Suy luận: <span class="font-mono">{{ "%.3f"|format(res.inference_ms) }} ms</span>
            </p>
        </div>
        <span class="px-3 py-1 rounded-full caption-3 bg-zinc-100 text-zinc-900 border border-zinc-200 whitespace-nowrap">{{ res.matched_items|length }} ngành đối chiếu</span>
    </div>
    <div class="overflow-x-auto rounded-lg border border-zinc-200">
        <table class="min-w-full divide-y divide-zinc-200 body-6">
            <thead class="bg-zinc-100 caption-3 text-zinc-600">
                <tr>
                    <th class="px-4 py-3 text-left">Mã và Tên ngành</th>
                    <th class="px-3 py-3 text-center whitespace-nowrap">ĐC 2024</th>
                    <th class="px-3 py-3 text-center whitespace-nowrap">ĐC 2025</th>
                    <th class="px-3 py-3 text-center whitespace-nowrap">Lệch 2025</th>
                    {% if selected_algo in ('both', 'knn') %}
                    <th class="px-4 py-3 text-center whitespace-nowrap">Kết luận KNN</th>
                    {% endif %}
                    {% if selected_algo in ('both', 'naive_bayes') %}
                    <th class="px-4 py-3 text-center whitespace-nowrap">Kết luận Naïve Bayes</th>
                    {% endif %}
                    <th class="px-4 py-3 text-center whitespace-nowrap">Đối chứng ĐC 2026 (y)</th>
                </tr>
            </thead>
            <tbody class="divide-y divide-zinc-100 bg-white">
                {% for item in res.matched_items %}
                <tr class="hover:bg-zinc-50 motion-color">
                    <td class="px-4 py-3"><div class="font-semibold text-zinc-950">{{ item.ten_nganh }}</div><div class="caption-5 text-zinc-500">Mã: {{ item.ma_nganh }} • Khối {{ item.to_hop }}</div></td>
                    <td class="px-3 py-3 text-center font-mono text-zinc-600">{{ "%.2f"|format(item.diem_chuan_2024) }}</td>
                    <td class="px-3 py-3 text-center font-mono font-semibold text-zinc-900">{{ "%.2f"|format(item.diem_chuan_2025) }}</td>
                    <td class="px-3 py-3 text-center font-mono font-semibold">{{ "%+.2f"|format(item.do_lech_2025) }}</td>
                    {% if selected_algo in ('both', 'knn') %}
                    <td class="px-4 py-3 text-center">
                        {% set kc = 'emerald' if item.knn_label == 'An toàn' else ('amber' if item.knn_label == 'Vừa sức' else 'rose') %}
                        <div class="font-mono font-semibold text-zinc-950">{{ "%.1f"|format(item.knn_prob) }}%</div>
                        <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-3 bg-{{ kc }}-50 text-{{ kc }}-800 border border-{{ kc }}-200">{{ item.knn_label }}</span>
                    </td>
                    {% endif %}
                    {% if selected_algo in ('both', 'naive_bayes') %}
                    <td class="px-4 py-3 text-center">
                        {% set nc = 'emerald' if item.nb_label == 'An toàn' else ('amber' if item.nb_label == 'Vừa sức' else 'rose') %}
                        <div class="font-mono font-semibold text-zinc-950">{{ "%.1f"|format(item.nb_prob) }}%</div>
                        <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-3 bg-{{ nc }}-50 text-{{ nc }}-800 border border-{{ nc }}-200">{{ item.nb_label }}</span>
                    </td>
                    {% endif %}
                    <td class="px-4 py-3 text-center">
                        <div class="font-mono font-semibold text-zinc-950 whitespace-nowrap">{{ "%.2f"|format(item.diem_chuan_2026) }} ({{ "%+.2f"|format(item.do_lech_2026) }})</div>
                        {% set tc = 'emerald' if item.true_label_2026 == 'An toàn' else ('amber' if item.true_label_2026 == 'Vừa sức' else 'rose') %}
                        <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-4 bg-{{ tc }}-50 text-{{ tc }}-800 border border-{{ tc }}-200">{{ item.true_label_2026 }}</span>
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
    {% endif %}
</div>
""",
    "app/templates/partials/top_n_result.html": """{% if analysis %}
    {% include 'partials/score_analysis.html' %}
{% endif %}

{% if top_n.intent_info.active %}
<div class="bg-zinc-100 border border-zinc-200 rounded-2xl px-6 py-4 mb-6 flex flex-wrap items-center justify-between gap-3">
    <div class="body-5 text-zinc-900">
        <i class="ph ph-sparkle text-base mr-1" aria-hidden="true"></i>
        Phân tích sở thích ngành nghề: <strong class="font-semibold text-zinc-950">{{ top_n.intent_info.detected_group }}</strong>
    </div>
    <div class="caption-5 text-zinc-600">
        Từ khóa mở rộng: {{ top_n.intent_info.keywords[:6] | join(', ') }}
    </div>
</div>
{% endif %}

<!-- 4 Chỉ số đánh giá chất lượng danh sách xếp hạng Top N -->
<div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
    <div class="bg-white p-5 rounded-2xl border border-zinc-200">
        <div class="caption-3 text-zinc-500">Độ chính xác xếp hạng (Precision@{{ top_n_count }})</div>
        <div class="heading-5 font-mono text-emerald-700 mt-1">{{ "%.1f"|format(top_n.metrics.precision_at_n) }}%</div>
        <div class="caption-5 text-zinc-500 mt-1">Tỷ lệ nguyện vọng phù hợp/đỗ trong Top {{ top_n_count }}</div>
    </div>
    <div class="bg-white p-5 rounded-2xl border border-zinc-200">
        <div class="caption-3 text-zinc-500">Chất lượng thứ tự ưu tiên (NDCG@{{ top_n_count }})</div>
        <div class="heading-5 font-mono text-zinc-950 mt-1">{{ "%.1f"|format(top_n.metrics.ndcg_at_n) }}%</div>
        <div class="caption-5 text-zinc-500 mt-1">Mức tối ưu sắp xếp thứ tự NV1 đến NV{{ top_n_count }}</div>
    </div>
    <div class="bg-white p-5 rounded-2xl border border-zinc-200">
        <div class="caption-3 text-zinc-500">Thỏa mãn ràng buộc cá nhân</div>
        <div class="heading-5 font-mono text-zinc-950 mt-1">{{ "%.1f"|format(top_n.metrics.constraint_satisfaction) }}%</div>
        <div class="caption-5 text-zinc-500 mt-1">Khớp khu vực, ngành và trường đã chọn</div>
    </div>
    <div class="bg-white p-5 rounded-2xl border border-zinc-200">
        <div class="caption-3 text-zinc-500">Độ đa dạng và Độ phủ</div>
        <div class="heading-5 font-mono text-zinc-950 mt-1">{{ top_n.metrics.unique_schools }}/{{ top_n_count }} trường</div>
        <div class="caption-5 text-zinc-500 mt-1">{{ top_n.metrics.tier_counts.risk }} Mạo hiểm • {{ top_n.metrics.tier_counts.fit }} Vừa sức • {{ top_n.metrics.tier_counts.safe }} An toàn</div>
    </div>
</div>

<!-- Bảng Top N trường phù hợp + Nút lưu danh sách nguyện vọng (.XLS) -->
<div class="bg-white rounded-2xl border border-zinc-200 p-6 space-y-4">
    <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
            <h4 class="title-1 text-zinc-950">Bảng xếp hạng Top {{ top_n_count }} trường phù hợp</h4>
            <p class="caption-4 text-zinc-500 mt-1">
                Trọng số áp dụng: Học lực {{ top_n.weights_used.academic }}%
                {% if top_n.weights_used.major > 0 %} • Ngành nghề {{ top_n.weights_used.major }}%{% endif %}
                {% if top_n.weights_used.region > 0 %} • Khu vực {{ top_n.weights_used.region }}%{% endif %}
                {% if top_n.weights_used.school > 0 %} • Trường yêu thích {{ top_n.weights_used.school }}%{% endif %}
                • Suy luận: {{ "%.3f"|format(top_n.inference_ms) }} ms
            </p>
        </div>
        <div class="flex flex-wrap items-center gap-2">
            <button type="button" onclick="exportTopNWishlistExcel()" class="btn-primary button-sm inline-flex items-center gap-2 focus-ring active:scale-[0.98] motion-ui">
                <i class="ph ph-download-simple text-base" aria-hidden="true"></i>
                <span>Lưu danh sách nguyện vọng (.XLS)</span>
            </button>
        </div>
    </div>

    <div class="overflow-x-auto rounded-lg border border-zinc-200">
        <table id="topn-wishlist-table" data-block="{{ selected_block }}" data-score="{{ '%.2f'|format(total_score) }}" data-count="{{ top_n_count }}" class="min-w-full divide-y divide-zinc-200 body-6">
            <thead class="bg-zinc-100 caption-3 text-zinc-600">
                <tr>
                    <th class="px-3 py-3 text-center whitespace-nowrap">Thứ tự</th>
                    <th class="px-3 py-3 text-left whitespace-nowrap">Chiến lược NV</th>
                    <th class="px-4 py-3 text-left">Mã và Tên trường</th>
                    <th class="px-4 py-3 text-left">Ngành học và Khu vực</th>
                    <th class="px-3 py-3 text-center whitespace-nowrap">Điểm độ phù hợp</th>
                    <th class="px-3 py-3 text-center whitespace-nowrap">ĐC 2024 / 2025</th>
                    {% if selected_algo in ('both', 'knn') %}
                    <th class="px-3 py-3 text-center whitespace-nowrap">Dự đoán KNN</th>
                    {% endif %}
                    {% if selected_algo in ('both', 'naive_bayes') %}
                    <th class="px-3 py-3 text-center whitespace-nowrap">Dự đoán Naïve Bayes</th>
                    {% endif %}
                    <th class="px-3 py-3 text-center whitespace-nowrap">Đối chứng ĐC 2026</th>
                </tr>
            </thead>
            <tbody class="divide-y divide-zinc-100 bg-white">
                {% for item in top_n.ranked_items %}
                {% set sc = 'emerald' if item.group_id == 2 else ('amber' if item.group_id == 1 else 'rose') %}
                <tr class="hover:bg-zinc-50 motion-color">
                    <td class="px-3 py-3 text-center font-mono font-semibold text-zinc-950 whitespace-nowrap">NV{{ item.rank }}</td>
                    <td class="px-3 py-3">
                        <span class="inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-3 bg-{{ sc }}-50 text-{{ sc }}-800 border border-{{ sc }}-200">{{ item.tier_strategy }}</span>
                    </td>
                    <td class="px-4 py-3">
                        <div class="font-semibold text-zinc-950">{{ item.ma_truong }}</div>
                        <div class="caption-5 text-zinc-600">{{ item.ten_truong }}</div>
                    </td>
                    <td class="px-4 py-3">
                        <div class="font-medium text-zinc-900">{{ item.ten_nganh }}</div>
                        <div class="caption-5 text-zinc-500">Mã: {{ item.ma_nganh }} • {{ item.khu_vuc }}</div>
                    </td>
                    <td class="px-3 py-3 text-center font-mono font-semibold text-zinc-950">{{ "%.1f"|format(item.composite_score) }}</td>
                    <td class="px-3 py-3 text-center font-mono text-zinc-700 whitespace-nowrap">{{ "%.2f"|format(item.diem_chuan_2024) }} / {{ "%.2f"|format(item.diem_chuan_2025) }}</td>
                    {% if selected_algo in ('both', 'knn') %}
                    <td class="px-3 py-3 text-center">
                        {% set kc = 'emerald' if item.knn_label == 'An toàn' else ('amber' if item.knn_label == 'Vừa sức' else 'rose') %}
                        <div class="font-mono font-semibold text-zinc-950">{{ "%.1f"|format(item.knn_prob) }}%</div>
                        <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-3 bg-{{ kc }}-50 text-{{ kc }}-800 border border-{{ kc }}-200">{{ item.knn_label }}</span>
                    </td>
                    {% endif %}
                    {% if selected_algo in ('both', 'naive_bayes') %}
                    <td class="px-3 py-3 text-center">
                        {% set nc = 'emerald' if item.nb_label == 'An toàn' else ('amber' if item.nb_label == 'Vừa sức' else 'rose') %}
                        <div class="font-mono font-semibold text-zinc-950">{{ "%.1f"|format(item.nb_prob) }}%</div>
                        <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-3 bg-{{ nc }}-50 text-{{ nc }}-800 border border-{{ nc }}-200">{{ item.nb_label }}</span>
                    </td>
                    {% endif %}
                    <td class="px-3 py-3 text-center">
                        <div class="font-mono font-semibold text-zinc-950 whitespace-nowrap">{{ "%.2f"|format(item.diem_chuan_2026) }} ({{ "%+.2f"|format(item.do_lech_2026) }})</div>
                        {% set tc = 'emerald' if item.true_label_2026 == 'An toàn' else ('amber' if item.true_label_2026 == 'Vừa sức' else 'rose') %}
                        <span class="mt-1 inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full caption-4 bg-{{ tc }}-50 text-{{ tc }}-800 border border-{{ tc }}-200">{{ item.true_label_2026 }}</span>
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
</div>
""",
    "app/static/style.css": """/* ==========================================================================
   PART B VISUAL SYSTEM — Typography, Spacing, Radius, Motion & States
   ========================================================================== */
:root {
    --font-sans: 'Manrope', system-ui, -apple-system, sans-serif;
    --font-mono: 'Geist Mono', ui-monospace, SFMono-Regular, monospace;
    --ease-base: cubic-bezier(0.22, 1, 0.36, 1);
}

html, body {
    font-family: var(--font-sans);
    font-style: normal;
    -webkit-font-smoothing: antialiased;
}

.font-mono, code {
    font-family: var(--font-mono);
}

/* B1. No italics anywhere; balanced headings & pretty body copy */
* {
    font-style: normal !important;
}

h1, h2, h3, h4, h5, h6,
.heading-1, .heading-2, .heading-3, .heading-4, .heading-5, .heading-6 {
    text-wrap: balance;
}

p, li, .body-1, .body-2, .body-3, .body-4, .body-5, .body-6 {
    text-wrap: pretty;
}

/* B1. Named Text Styles (strictly mapped to Tailwind scale steps, capped at Semibold 600) */
.heading-1 { font-size: 3.75rem; line-height: 1; font-weight: 600; letter-spacing: -0.025em; }
.heading-2 { font-size: 3rem; line-height: 1.08; font-weight: 600; letter-spacing: -0.02em; }
.heading-3 { font-size: 2.25rem; line-height: 2.5rem; font-weight: 600; letter-spacing: -0.02em; }
.heading-4 { font-size: 1.875rem; line-height: 2.25rem; font-weight: 600; letter-spacing: -0.015em; }
.heading-5 { font-size: 1.5rem; line-height: 2rem; font-weight: 600; letter-spacing: -0.01em; }
.heading-6 { font-size: 1.25rem; line-height: 1.75rem; font-weight: 600; }

.title-1 { font-size: 1.25rem; line-height: 1.75rem; font-weight: 500; }
.title-2 { font-size: 1.125rem; line-height: 1.75rem; font-weight: 500; }
.title-3 { font-size: 1rem; line-height: 1.5rem; font-weight: 500; }
.title-4 { font-size: 0.875rem; line-height: 1.25rem; font-weight: 500; }
.title-5 { font-size: 0.75rem; line-height: 1rem; font-weight: 500; }

.body-1 { font-size: 1rem; line-height: 1.5rem; font-weight: 600; }
.body-2 { font-size: 1rem; line-height: 1.5rem; font-weight: 500; }
.body-3 { font-size: 1rem; line-height: 1.5rem; font-weight: 400; }
.body-4 { font-size: 0.875rem; line-height: 1.25rem; font-weight: 600; }
.body-5 { font-size: 0.875rem; line-height: 1.25rem; font-weight: 500; }
.body-6 { font-size: 0.875rem; line-height: 1.25rem; font-weight: 400; }

.button-lg { font-size: 1.125rem; line-height: 1.75rem; font-weight: 600; }
.button-md { font-size: 1rem; line-height: 1.5rem; font-weight: 600; }
.button-sm { font-size: 0.875rem; line-height: 1.25rem; font-weight: 600; }
.button-xsm { font-size: 0.75rem; line-height: 1rem; font-weight: 600; }

.caption-1 { font-size: 0.875rem; line-height: 1.25rem; font-weight: 500; }
.caption-2 { font-size: 0.875rem; line-height: 1.25rem; font-weight: 400; }
.caption-3 { font-size: 0.75rem; line-height: 1rem; font-weight: 600; }
.caption-4 { font-size: 0.75rem; line-height: 1rem; font-weight: 500; }
.caption-5 { font-size: 0.75rem; line-height: 1rem; font-weight: 400; }

/* Responsive snap for Heading 2 on 390px mobile */
@media (max-width: 640px) {
    .heading-2 { font-size: 2.25rem; line-height: 2.5rem; }
    .heading-3 { font-size: 1.5rem; line-height: 2rem; }
}

/* B5. Hero Text Gradient (Light Theme: #000000 -> #666666, the ONLY gradient used) */
.hero-heading-gradient {
    background: linear-gradient(90deg, #000000 0%, #666666 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

/* B2. Main Buttons: 8px vertical, 12px horizontal padding */
.btn-primary {
    padding: 8px 12px;
    border-radius: 0.5rem;
    background-color: #09090B;
    color: #FFFFFF;
    border: 1px solid #09090B;
}
.btn-primary:hover {
    background-color: #27272A;
}

.btn-secondary {
    padding: 8px 12px;
    border-radius: 0.5rem;
    background-color: #FFFFFF;
    color: #09090B;
    border: 1px solid #D4D4D8;
}
.btn-secondary:hover {
    background-color: #F4F4F5;
}

/* B7. Motion Curves (only transform and opacity / color >= 300ms) */
.motion-ui {
    transition-property: transform, opacity, background-color, color, border-color;
    transition-duration: 300ms;
    transition-timing-function: var(--ease-base);
}
.motion-color {
    transition-property: background-color, color, border-color, opacity;
    transition-duration: 300ms;
    transition-timing-function: var(--ease-base);
}

/* B9. Focus ring */
.focus-ring:focus-visible {
    outline: 2px solid #09090B;
    outline-offset: 2px;
}

/* B10. Skip link */
.skip-link {
    position: absolute;
    left: -9999px;
    top: 8px;
    z-index: 100;
    background: #09090B;
    color: #FFFFFF;
    padding: 8px 12px;
    border-radius: 0.5rem;
}
.skip-link:focus {
    left: 16px;
}

/* B7. Animated Mobile Menu Toggle */
.menu-lines {
    display: flex;
    flex-direction: column;
    gap: 6px;
    width: 18px;
}
.menu-line {
    display: block;
    height: 2px;
    width: 100%;
    background-color: #09090B;
    border-radius: 2px;
    transition: transform 500ms var(--ease-base), opacity 300ms var(--ease-base);
}
#mobile-menu-toggle.is-open .menu-line-top {
    transform: translateY(4px) rotate(45deg);
}
#mobile-menu-toggle.is-open .menu-line-bottom {
    transform: translateY(-4px) rotate(-45deg);
}

.mobile-menu-panel {
    opacity: 0;
    transition: opacity 500ms var(--ease-base);
}
.mobile-menu-panel.is-open {
    opacity: 1;
}
.mobile-nav-item {
    opacity: 0;
    transform: translateY(24px);
    transition: transform 500ms var(--ease-base) var(--stagger, 0ms), opacity 500ms var(--ease-base) var(--stagger, 0ms), background-color 300ms var(--ease-base);
}
.mobile-menu-panel.is-open .mobile-nav-item {
    opacity: 1;
    transform: translateY(0);
}

/* B7. Scroll Reveals (32px rise, 700ms on base curve) */
.reveal-section {
    opacity: 0;
    transform: translateY(32px);
    transition: transform 700ms var(--ease-base), opacity 700ms var(--ease-base);
}
.reveal-section.is-visible {
    opacity: 1;
    transform: translateY(0);
}

/* B11. Tagline Word-by-Word Reveal */
.reveal-word {
    color: rgba(9, 9, 11, 0.28);
    transition: color 500ms var(--ease-base);
    display: inline;
}
.reveal-word.is-revealed {
    color: #09090B;
}

/* B9. Skeleton Loaders for HTMX */
.htmx-indicator {
    display: none;
}
.htmx-request .htmx-indicator,
.htmx-request.htmx-indicator {
    display: block;
}
.skeleton-bar {
    background-color: #E4E4E7;
    animation: skeletonPulse 1.4s var(--ease-base) infinite;
}
@keyframes skeletonPulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.45; }
}

/* Slideshow staggered reveal items inside reveal-section */
.slide-item {
    opacity: 0;
    transform: translateY(24px);
    transition: transform 650ms var(--ease-base) var(--d, 0ms), opacity 650ms var(--ease-base) var(--d, 0ms);
}
.reveal-section.is-visible .slide-item {
    opacity: 1;
    transform: translateY(0);
}

/* Hand-drawn SVG stroke reveal animation */
.draw-stroke {
    stroke-dasharray: var(--path-len, 400);
    stroke-dashoffset: var(--path-len, 400);
    transition: none;
}
.draw-stroke.is-drawn {
    stroke-dashoffset: 0;
    transition: stroke-dashoffset var(--draw-dur, 900ms) var(--ease-base) var(--draw-delay, 0ms);
}
.hero-handwriting {
    font-family: 'Caveat', cursive;
    font-size: 30px;
    font-weight: 600;
    letter-spacing: 0.02em;
    opacity: 0;
    transform: translateY(8px);
    transition: none;
}
.hero-handwriting.is-drawn {
    opacity: 1;
    transform: translateY(0);
    transition: opacity 700ms var(--ease-base) 1350ms, transform 700ms var(--ease-base) 1350ms;
}

/* B7 & B11. Reduced Motion */
@media (prefers-reduced-motion: reduce) {
    .reveal-section,
    .mobile-nav-item {
        transform: none !important;
        transition: opacity 300ms var(--ease-base) !important;
    }
    .reveal-word {
        color: #09090B !important;
        transition: none !important;
    }
    .skeleton-bar {
        animation: none !important;
    }
}
""",
}


def materialize_project_tree(target_dir: Path) -> None:
    """Tự động xuất các file giao diện Frontend (HTML/Tailwind/HTMX/Chart.js)."""
    for rel_path, content in FRONTEND_TEMPLATES.items():
        full_p = target_dir / rel_path
        full_p.parent.mkdir(parents=True, exist_ok=True)
        with open(full_p, "w", encoding="utf-8") as f:
            f.write(content)


# ====================================================================================================
# PHẦN 7: HÀM MAIN — ĐỌC CSV, HUẤN LUYỆN MÔ HÌNH & KHỞI CHẠY WEB SERVER
# ====================================================================================================

def has_saved_training_results(project_dir: Path) -> bool:
    models_dir = project_dir / "models"
    needed = [
        models_dir / "knn_model.pkl",
        models_dir / "nb_model.pkl",
        models_dir / "scaler.pkl",
        models_dir / "evaluation_metrics.json",
    ]
    return all(fp.exists() and fp.stat().st_size > 0 for fp in needed)


def load_saved_training_results(project_dir: Path) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    print("    -> Đang nạp lại mô hình và kết quả từ lần chạy gần nhất (bỏ qua bước huấn luyện)...", flush=True)
    with open(project_dir / "models" / "evaluation_metrics.json", "r", encoding="utf-8") as f:
        eval_payload = json.load(f)
    df_exam, df_24, df_25, df_26, _ = load_real_csv_datasets([project_dir, Path.cwd(), Path(__file__).resolve().parent])
    integrated_path = project_dir / "data" / "diem_chuan_tich_hop_2024_2026.csv"
    if integrated_path.exists():
        df_expanded = pd.read_csv(integrated_path)
    else:
        df_expanded = integrate_benchmark_dataframes(df_24, df_25, df_26)
    return eval_payload, df_exam, df_expanded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hệ thống Gợi ý Trường Đại học 2026 (Đọc trực tiếp 4 file CSV + Chạy Web Frontend & Backend)"
    )
    parser.add_argument("--no-serve", action="store_true", help="Chỉ chạy train & in kết quả [1]->[4], không bật Web Server")
    parser.add_argument("--reuse", action="store_true", help="Tự động dùng lại kết quả cũ nếu có mà không hỏi")
    parser.add_argument("--retrain", action="store_true", help="Bắt buộc huấn luyện lại từ đầu mà không hỏi")
    parser.add_argument("--port", type=int, default=8000, help="Cổng chạy Web Server (mặc định: 8000)")
    args, _ = parser.parse_known_args()

    default_proj = Path("/working_dir/c_1568829ccac93c2b/artifacts/file_generation/ttl=63d/intermediate/university_recommendation_2026")
    project_dir = default_proj if default_proj.exists() else Path(__file__).resolve().parent
    materialize_project_tree(project_dir)

    print("=" * 135)
    print("CHƯƠNG TRÌNH GỢI Ý TRƯỜNG ĐẠI HỌC 2026: ĐỌC TRỰC TIẾP 4 FILE CSV, HUẤN LUYỆN KNN & NAÏVE BAYES, KHỞI CHẠY WEB")
    print("=" * 135)

    use_cached = False
    if has_saved_training_results(project_dir):
        if args.reuse:
            use_cached = True
        elif args.retrain:
            use_cached = False
        else:
            print("\nĐã tìm thấy kết quả huấn luyện từ lần chạy gần nhất trong thư mục `models/`.")
            print("  [1] Dùng lại kết quả cũ (bỏ qua bước train, khởi chạy Web nhanh)")
            print("  [2] Chạy lại (huấn luyện lại KNN và Naïve Bayes từ đầu)")
            try:
                choice = input("Chọn chế độ chạy (nhập 1 hoặc 2, mặc định 1): ").strip()
            except EOFError:
                choice = "1"
            use_cached = (choice != "2")

    if use_cached:
        eval_payload, df_exam, df_expanded = load_saved_training_results(project_dir)
    else:
        eval_payload, df_exam, df_expanded, _ = run_training_pipeline(project_dir, n_training_pairs=120000)

    print(
        f"\n[1] ĐỌC TRỰC TIẾP FILE `du_lieu_diem_thi_2026.csv` "
        f"(Tổng số: {len(df_exam):,} thí sinh, đầy đủ {len(df_exam.columns)} cột chuẩn A->Z):"
    )
    print("    Danh sách 26 cột:", list(df_exam.columns))
    print("    Hiển thị 25 thí sinh đầu tiên:")
    print(format_wide_table(df_exam.head(25), padding=1, align_left_cols=["MaMonNgoaiNgu"]))

    ds_info = eval_payload["dataset_summary"]
    print("\n[2] TÁCH BIỆT ĐẶC TRƯNG ĐẦU VÀO X (2024, 2025) & NHÃN KẾT QUẢ ĐẦU RA Y (ĐIỂM CHUẨN 2026):")
    print(
        f"    • Số bản ghi đọc từ file: 2024 = {ds_info['benchmark_2024_rows']:,} | "
        f"2025 = {ds_info['benchmark_2025_rows']:,} | 2026 = {ds_info['benchmark_2026_rows']:,} "
        f"-> Tích hợp: {ds_info['expanded_major_block_rows']:,} dòng."
    )
    print("    • 10 Cột đầu vào X:", INPUT_FEATURE_COLUMNS)
    print("    • Nhãn đầu ra y    : 'Nhan_ket_qua_2026' (xác định từ 'Diem_chuan_2026')")
    print("\n    [2.1] Bảng tích hợp Điểm chuẩn 2024, 2025 -> 2026 (20 ngành đầu tiên):")
    print(
        format_wide_table(
            df_expanded.head(20),
            padding=2,
            align_left_cols=["Ma truong", "Ten truong", "Ma nganh", "Ten nganh", "To hop mon"],
        )
    )

    print("\n[3] KHẢO SÁT CHỌN THAM SỐ K TỐI ƯU CHO THUẬT TOÁN KNN (K = 3..15):")
    for row_k in eval_payload["elbow_k_search"]:
        print(
            f"    - K = {row_k['k']:2d} | Accuracy = {row_k['accuracy']:.2f}% | "
            f"Precision = {row_k['precision']:.2f}% | Recall = {row_k['recall']:.2f}% | F1-Score = {row_k['f1_score']:.2f}%"
        )
    print(f"    => Chọn K tối ưu: K = {eval_payload['knn']['optimal_k']} (F1-Score đạt {eval_payload['knn']['f1_score']:.2f}%)")

    print("\n[4] BẢNG ĐÁNH GIÁ HIỆU NĂNG MÔ HÌNH TRÊN TẬP TEST (ĐỐI CHỨNG ĐẦU RA Y TỪ ĐIỂM CHUẨN 2026):")
    knn_m = eval_payload["knn"]
    nb_m = eval_payload["naive_bayes"]
    df_eval_summary = pd.DataFrame(
        [
            {
                "Thuật toán": f"K-Nearest Neighbors (K={knn_m['optimal_k']}, kd_tree, Weighted)",
                "Accuracy": f"{knn_m['accuracy']:.2f}%",
                "Precision": f"{knn_m['precision']:.2f}%",
                "Recall": f"{knn_m['recall']:.2f}%",
                "F1-Score": f"{knn_m['f1_score']:.2f}%",
                "Train Time (ms)": f"{knn_m['train_time_ms']:.3f}",
                "Inference/1 mẫu (ms)": f"{knn_m['inference_time_ms']:.4f}",
            },
            {
                "Thuật toán": "Gaussian Naïve Bayes (var_smoothing=1e-9)",
                "Accuracy": f"{nb_m['accuracy']:.2f}%",
                "Precision": f"{nb_m['precision']:.2f}%",
                "Recall": f"{nb_m['recall']:.2f}%",
                "F1-Score": f"{nb_m['f1_score']:.2f}%",
                "Train Time (ms)": f"{nb_m['train_time_ms']:.3f}",
                "Inference/1 mẫu (ms)": f"{nb_m['inference_time_ms']:.4f}",
            },
        ]
    )
    print(format_wide_table(df_eval_summary, padding=2, align_left_cols=["Thuật toán"]))

    if not args.no_serve:
        service = AdmissionMLService(base_dir=project_dir)
        service.load_resources(
            preloaded_exam=df_exam,
            preloaded_benchmarks=df_expanded,
            preloaded_metrics=eval_payload,
        )
        run_port = args.port
        for cand_port in range(args.port, args.port + 20):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", cand_port)) != 0:
                    run_port = cand_port
                    break
        if run_port != args.port:
            print(f"\n[!] Cổng {args.port} đang được sử dụng, tự động chuyển sang cổng {run_port}.")

        print("\n" + "=" * 135)
        print(f"[5] ĐANG KHỞI CHẠY WEB SERVER (FRONTEND 4 TABS + BACKEND) TẠI: http://localhost:{run_port}")
        print(f"    • Giao diện Web chính (4 Tabs)              : http://localhost:{run_port}/")
        print(f"    • Tài liệu JSON REST API (Swagger UI)       : http://localhost:{run_port}/docs")
        print("=" * 135)
        app = create_fastapi_app(project_dir, preloaded_service=service)
        uvicorn.run(app, host="localhost", port=run_port)


if __name__ == "__main__":
    main()