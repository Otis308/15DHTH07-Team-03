"""Chia dữ liệu, chuẩn hóa, lấy mẫu con và tiêm ngoại lai."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.nap import doc_va_kiem_ke
from experiments.cau_hinh import HAT_GIONG as SEED_MAC_DINH


TEN_COT_MAC_DINH = (
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
)


def chia_phan_tang(X, y, ty_le_test=0.2, seed=SEED_MAC_DINH):
    """Chia 80/20 phân tầng theo giống, làm trước mọi phép biến đổi."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)
    idx_all = np.arange(len(y_arr), dtype=np.int64)
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=ty_le_test, stratify=y_arr, random_state=int(seed)
    )
    return X_arr[idx_tr], X_arr[idx_te], y_arr[idx_tr], y_arr[idx_te], idx_tr, idx_te


def khop_chuan_hoa(X_tr):
    """Học trung bình và độ lệch chuẩn chỉ trên tập Train."""
    scaler = StandardScaler()
    scaler.fit(np.asarray(X_tr, dtype=np.float64))
    return scaler


def ap_chuan_hoa(scaler, X):
    return scaler.transform(np.asarray(X, dtype=float))


def chuan_bi(X, y, seed=SEED_MAC_DINH, chuan_hoa=True, ty_le_test=0.2):
    """Chia 80/20 trước rồi mới khớp scaler trên Train (tránh rò rỉ từ Test)."""
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = chia_phan_tang(
        X, y, ty_le_test=ty_le_test, seed=seed
    )
    if chuan_hoa:
        scaler = khop_chuan_hoa(X_tr)
        Z_tr = ap_chuan_hoa(scaler, X_tr)
        Z_te = ap_chuan_hoa(scaler, X_te)
    else:
        scaler = None
        Z_tr = X_tr.copy()
        Z_te = X_te.copy()
    return {
        "X_tr": X_tr, "X_te": X_te,
        "y_tr": y_tr, "y_te": y_te,
        "idx_tr": idx_tr, "idx_te": idx_te,
        "scaler": scaler, "Z_tr": Z_tr, "Z_te": Z_te,
    }


def lay_mau_con(y, n_mau=3000, seed=SEED_MAC_DINH):
    """Lấy mẫu con phân tầng `n_mau` hạt (giữ tỷ lệ 7 giống) để chạy PAM."""
    y_arr = np.asarray(y)
    n = len(y_arr)
    if n_mau >= n:
        return np.arange(n, dtype=np.int64)
    idx_sub, _ = train_test_split(
        np.arange(n, dtype=np.int64),
        train_size=int(n_mau),
        stratify=y_arr,
        random_state=int(seed),
    )
    return np.sort(idx_sub).astype(np.int64)


def tiem_ngoai_lai(X, ty_le=0.01, he_so=(8.0, 12.0), cot=0, seed=SEED_MAC_DINH, ten_cot=None):
    """Nhân cột `cot` lên ngẫu nhiên trong khoảng `he_so` lần ở `ty_le` số hạt (trên bản sao)."""
    X_moi = np.array(X, dtype=np.float64, copy=True)
    if isinstance(cot, str):
        if isinstance(X, pd.DataFrame):
            ds_cot = list(X.columns)
        else:
            ds_cot = list(ten_cot or TEN_COT_MAC_DINH)
        cot_idx = ds_cot.index(cot)
        ten_cot_dung = cot
    else:
        cot_idx = int(cot)
        ten_cot_dung = f"col_{cot_idx}"

    rng = np.random.default_rng(int(seed))
    so_tiem = max(1, int(round(len(X_moi) * float(ty_le))))
    chi_so = np.sort(rng.choice(len(X_moi), size=so_tiem, replace=False)).astype(np.int64)
    he_so_nhan = rng.uniform(float(he_so[0]), float(he_so[1]), size=so_tiem)
    X_moi[chi_so, cot_idx] *= he_so_nhan

    return X_moi, {
        "seed": int(seed),
        "cot_idx": cot_idx,
        "ten_cot": ten_cot_dung,
        "so_luong": so_tiem,
        "idx": chi_so.tolist(),
        "chi_so": chi_so.tolist(),
        "he_so": he_so_nhan.tolist(),
    }


def ma_hoa_nhan(y):
    """Đổi tên giống đậu thành số 0..6 theo thứ tự chữ cái."""
    y_str = np.asarray(y, dtype=str)
    ten_lop = sorted(np.unique(y_str).tolist())
    bang = {ten: i for i, ten in enumerate(ten_lop)}
    nhan_so = np.array([bang[ten] for ten in y_str], dtype=np.int64)
    return nhan_so, ten_lop


if __name__ == "__main__":

    _, X, y = doc_va_kiem_ke(in_log=False)
    kq = chuan_bi(X, y)
    sub = lay_mau_con(kq["y_tr"], n_mau=3000)
    print(f"[OK] data/tien_xu_ly.py: Train={kq['Z_tr'].shape}, Test={kq['Z_te'].shape}, Mau PAM={len(sub)}")
