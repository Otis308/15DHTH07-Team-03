"""PCA tự viết qua SVD: khớp trên Train, chiếu xuống d chiều và dựng ngược."""

from pathlib import Path
import sys

import numpy as np

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.cau_hinh import bat_utf8_console


def _chuan_hoa_dau(Vt):
    """Cố định dấu mỗi trục: phần tử có trị tuyệt đối lớn nhất luôn dương (SVD trả dấu tùy ý)."""
    ket_qua = Vt.copy()
    for i in range(len(ket_qua)):
        vi_tri = np.argmax(np.abs(ket_qua[i]))
        if ket_qua[i, vi_tri] < 0:
            ket_qua[i] *= -1
    return ket_qua


def khop_pca(Z_tr):
    """Học PCA trên Train: trừ trung bình, SVD, tính phương sai từng trục."""
    Z = np.asarray(Z_tr, dtype=float)
    n, p = Z.shape
    trung_binh = Z.mean(axis=0)
    Z_da_tru = Z - trung_binh
    _, S, Vt = np.linalg.svd(Z_da_tru, full_matrices=False)
    Vt = _chuan_hoa_dau(Vt)

    phuong_sai = S ** 2 / (n - 1)
    tong = float(phuong_sai.sum())
    if tong > 0:
        ty_le = phuong_sai / tong
    else:
        ty_le = np.zeros_like(phuong_sai)
    return {
        "mean": trung_binh,
        "Vt": Vt,
        "S": S,
        "phuong_sai": phuong_sai,
        "ty_le": ty_le,
        "n_mau": int(n),
        "n_dac_trung": int(p),
    }


def chieu(mo_hinh, X, d):
    """Chiếu dữ liệu xuống d chiều bằng các trục PCA đã lưu."""
    Vt = mo_hinh["Vt"]
    if d < 1 or d > len(Vt):
        raise ValueError(f"d={d} phải nằm trong [1, {len(Vt)}].")
    X_da_tru = np.asarray(X, dtype=float) - mo_hinh["mean"]
    truc_giu_lai = Vt[:d]
    return X_da_tru @ truc_giu_lai.T


def dung_nguoc(mo_hinh, Zd, d):
    """Dựng lại dữ liệu từ tọa độ PCA và cộng lại trung bình Train."""
    Vt = mo_hinh["Vt"]
    if d < 1 or d > len(Vt):
        raise ValueError(f"d={d} phải nằm trong [1, {len(Vt)}].")
    truc_giu_lai = Vt[:d]
    X_da_tru = np.asarray(Zd, dtype=float) @ truc_giu_lai
    return X_da_tru + mo_hinh["mean"]


def phuong_sai_tich_luy(mo_hinh):
    return np.cumsum(mo_hinh["ty_le"])


def k_giu(mo_hinh, nguong):
    """Số PC ít nhất để đạt ngưỡng phương sai (nhận 0.95 hoặc 95)."""
    nguong_giu = float(nguong)
    if nguong_giu > 1:
        nguong_giu /= 100
    nguong_giu = min(max(nguong_giu, 0.0), 1.0)
    tich_luy = phuong_sai_tich_luy(mo_hinh)
    for i in range(len(tich_luy)):
        if tich_luy[i] >= nguong_giu:
            return i + 1
    return len(tich_luy)


if __name__ == "__main__":


    bat_utf8_console()
    rng = np.random.default_rng(0)
    Z_mau = rng.normal(size=(40, 6))
    Z_mau[:, 1] = Z_mau[:, 0] * 0.98 + rng.normal(scale=0.05, size=40)
    mh = khop_pca(Z_mau)
    k95 = k_giu(mh, 0.95)
    Z_rec = dung_nguoc(mh, chieu(mh, Z_mau, k95), k95)
    print(f"[OK] models/giam_chieu.py: giữ 95% phương sai cần d={k95}/6, MSE={np.mean((Z_mau-Z_rec)**2):.5f}")
