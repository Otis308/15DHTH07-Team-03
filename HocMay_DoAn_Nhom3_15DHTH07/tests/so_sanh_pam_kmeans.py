"""Đối chiếu trực tiếp 2 thuật toán tự viết với 2 thư viện có sẵn trên cùng mẫu Dry Bean."""

from pathlib import Path
import sys

import kmedoids
import numpy as np

# Thêm thư mục gốc đồ án để chạy trực tiếp file Python này.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.nap import doc_va_kiem_ke
from data.tien_xu_ly import chuan_bi, lay_mau_con
from experiments.cau_hinh import bat_utf8_console
from models.doi_chieu import kmeans_sklearn
from models.khoang_cach import ma_tran_khoang_cach
from models.kmeans import kmeans
from models.pam import pam
from tests.test_thuat_toan import _ty_le_trung_hoan_vi


def main():
    bat_utf8_console()

    seed_goc = 20262027
    n_mau = 1000
    k = 7
    seed_init_km = 123
    max_iter_pam = 500
    max_iter_km = 300
    tol_km = 1e-4

    # 1. Chuẩn bị cùng 1 bộ dữ liệu đầu vào.
    arff_path = ROOT_DIR / "data" / "raw" / "DryBeanDataset" / "Dry_Bean_Dataset.arff"
    _, X_df, y_df = doc_va_kiem_ke(arff_path, in_log=False)
    X_all = X_df.to_numpy(dtype=np.float64)
    y_all = y_df.to_numpy(dtype=str)

    split = chuan_bi(X_all, y_all, seed=seed_goc, chuan_hoa=True)
    idx_mau = lay_mau_con(split["y_tr"], n_mau=n_mau, seed=seed_goc)
    X_mau = split["Z_tr"][idx_mau]
    D = ma_tran_khoang_cach(X_mau, co_khoi=512)

    idx_tam_0 = np.random.default_rng(seed_init_km).choice(len(X_mau), size=k, replace=False)
    tam_0 = X_mau[idx_tam_0].copy()

    print("=== ĐẦU VÀO DÙNG CHUNG ===")
    print(f"Bộ dữ liệu     : Dry Bean ({X_all.shape[0]} hạt x {X_all.shape[1]} đặc trưng)")
    print(f"Tập Train      : {split['Z_tr'].shape[0]} hạt (chuẩn hóa Z-score, seed={seed_goc})")
    print(f"Mẫu đối chiếu  : n = {X_mau.shape[0]} hạt (phân tầng), k = {k} cụm, shape = {X_mau.shape}")
    print(f"Ma trận D (PAM): shape = {D.shape} (khoảng cách Euclid)")
    print(f"Tâm đầu K-Means: chỉ số mẫu = {idx_tam_0.tolist()} (seed={seed_init_km}), max_iter={max_iter_km}, tol={tol_km}")
    print(f"Ví dụ dòng đầu : {np.round(X_mau[0], 3).tolist()}")

    # 2. Chạy 2 bản PAM (tự viết vs thư viện kmedoids).
    pam_tu_viet = pam(D, k=k, max_iter=max_iter_pam)
    pam_thu_vien = kmedoids.pam(D, k, max_iter=max_iter_pam, init="build")

    med_tv = sorted(int(i) for i in pam_tu_viet["medoid"])
    med_lib = sorted(int(i) for i in pam_thu_vien.medoids)
    chi_phi_tv = float(pam_tu_viet["chi_phi"])
    chi_phi_lib = float(pam_thu_vien.loss)
    lech_pam = abs(chi_phi_tv - chi_phi_lib)
    trung_pam = _ty_le_trung_hoan_vi(pam_tu_viet["nhan"], np.asarray(pam_thu_vien.labels)) * 100.0

    print("\n=== 1. PAM TỰ VIẾT (models/pam.py) ===")
    print(f"Medoid (chỉ số mẫu) : {med_tv}")
    print(f"Tổng khoảng cách    : {chi_phi_tv:.6f}")
    print(f"Số bước đổi SWAP    : {pam_tu_viet['n_swap']}")
    print(f"Cỡ từng cụm         : {sorted(np.bincount(pam_tu_viet['nhan']).tolist())}")

    print("\n=== 2. PAM THƯ VIỆN (kmedoids.pam) ===")
    print(f"Medoid (chỉ số mẫu) : {med_lib}")
    print(f"Tổng khoảng cách    : {chi_phi_lib:.6f}")
    print(f"Cỡ từng cụm         : {sorted(np.bincount(np.asarray(pam_thu_vien.labels)).tolist())}")

    print(f"--> SO SÁNH PAM     : lệch chi phí = {lech_pam:.2e} | trùng phân hoạch = {trung_pam:.2f}%")

    # 3. Chạy 2 bản K-Means (tự viết vs scikit-learn).
    km_tu_viet = kmeans(X_mau, k=k, max_iter=max_iter_km, tol=tol_km, init=tam_0)
    km_thu_vien = kmeans_sklearn(X_mau, k=k, init=tam_0, max_iter=max_iter_km, tol=tol_km)

    sse_tv = float(km_tu_viet["sse"])
    sse_lib = float(km_thu_vien["sse"])
    lech_km = abs(sse_tv - sse_lib)
    trung_km = _ty_le_trung_hoan_vi(km_tu_viet["nhan"], km_thu_vien["nhan"]) * 100.0

    print("\n=== 3. K-MEANS TỰ VIẾT (models/kmeans.py) ===")
    print(f"Tổng bình phương SSE: {sse_tv:.6f}")
    print(f"Số vòng lặp Lloyd   : {km_tu_viet['n_iter']}")
    print(f"Cỡ từng cụm         : {sorted(np.bincount(km_tu_viet['nhan']).tolist())}")

    print("\n=== 4. K-MEANS THƯ VIỆN (sklearn.cluster.KMeans) ===")
    print(f"Tổng bình phương SSE: {sse_lib:.6f}")
    print(f"Cỡ từng cụm         : {sorted(np.bincount(km_thu_vien['nhan']).tolist())}")

    print(f"--> SO SÁNH K-MEANS : lệch SSE = {lech_km:.2e} | trùng phân hoạch = {trung_km:.2f}%")


if __name__ == "__main__":
    main()
