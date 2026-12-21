"""K-Medoids PAM (pha BUILD + pha SWAP) và biến thể CLARA tự viết bằng NumPy."""

from pathlib import Path
import sys

import numpy as np

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.tien_xu_ly import lay_mau_con
from models.khoang_cach import gan_gan_nhat, ma_tran_khoang_cach


def chi_phi(D, medoid):
    """Tổng khoảng cách từ mọi điểm tới medoid gần nhất."""
    return float(D[:, medoid].min(axis=1).sum())


def build(D, k):
    """BUILD: chọn từng medoid để tổng khoảng cách còn lại nhỏ nhất."""
    D = np.asarray(D, dtype=float)
    n = len(D)
    if k < 1 or k > n:
        raise ValueError("Số medoid phải từ 1 đến số điểm dữ liệu.")

    # Điểm đầu tiên có tổng khoảng cách tới mọi điểm nhỏ nhất.
    dau_tien = int(np.argmin(D.sum(axis=1)))
    medoids = [dau_tien]
    gan_nhat = D[:, dau_tien].copy()

    while len(medoids) < k:
        diem_chon = None
        giam_tot_nhat = -1.0
        for diem in range(n):
            if diem in medoids:
                continue
            # Thêm điểm này: mỗi hạt chọn tâm cũ hoặc điểm mới, tùy bên nào gần hơn.
            muc_giam = np.maximum(gan_nhat - D[:, diem], 0.0)
            tong_giam = float(muc_giam.sum())
            if tong_giam > giam_tot_nhat:
                giam_tot_nhat = tong_giam
                diem_chon = diem
        medoids.append(diem_chon)
        gan_nhat = np.minimum(gan_nhat, D[:, diem_chon])
    return medoids


def swap_tho(D, medoid, max_iter=500):
    """SWAP bản vòng lặp trực tiếp (chậm), chỉ dùng để đối chiếu với `swap` trong kiểm thử."""
    D_arr = np.asarray(D, dtype=np.float64)
    n = len(D_arr)
    hien_tai = [int(m) for m in medoid]
    chi_phi_ht = chi_phi(D_arr, hien_tai)
    lich_su = [chi_phi_ht]

    for _ in range(int(max_iter)):
        medoid_set = set(hien_tai)
        best_cost = chi_phi_ht - 1e-12
        best_swap = None

        for r in range(len(hien_tai)):
            for h in range(n):
                if h in medoid_set:
                    continue
                thu = list(hien_tai)
                thu[r] = h
                c_moi = chi_phi(D_arr, thu)
                if c_moi < best_cost:
                    best_cost = c_moi
                    best_swap = (r, h)

        if best_swap is None:
            break
        r_chon, h_chon = best_swap
        hien_tai[r_chon] = h_chon
        chi_phi_ht = best_cost
        lich_su.append(chi_phi_ht)

    return hien_tai, chi_phi_ht, lich_su


def swap(D, medoid, max_iter=500):
    """SWAP: thử thay từng medoid, chỉ nhận phép đổi giảm chi phí nhiều nhất."""
    D = np.asarray(D, dtype=float)
    n = len(D)
    medoids = list(medoid)
    chi_phi_cu = chi_phi(D, medoids)
    lich_su = [chi_phi_cu]

    for lan in range(max_iter):
        vi_tri_doi = None
        diem_thay = None
        chi_phi_tot_nhat = chi_phi_cu - 1e-12

        for vi_tri in range(len(medoids)):
            con_lai = medoids.copy()
            con_lai.pop(vi_tri)
            if len(con_lai) == 0:
                gan_tam_con_lai = np.full(n, np.inf)
            else:
                gan_tam_con_lai = D[:, con_lai].min(axis=1)

            for diem in range(n):
                if diem in medoids:
                    continue
                gan_tam_moi = np.minimum(gan_tam_con_lai, D[:, diem])
                chi_phi_moi = float(gan_tam_moi.sum())
                if chi_phi_moi < chi_phi_tot_nhat:
                    chi_phi_tot_nhat = chi_phi_moi
                    vi_tri_doi = vi_tri
                    diem_thay = diem

        if vi_tri_doi is None:
            break  # Không còn phép đổi nào tốt hơn: dừng.
        medoids[vi_tri_doi] = diem_thay
        chi_phi_cu = chi_phi_tot_nhat
        lich_su.append(chi_phi_cu)
    return medoids, chi_phi_cu, lich_su


def pam(D, k, init=None, max_iter=500):
    """PAM đầy đủ: BUILD (hoặc `init` cho trước) -> SWAP -> gán mỗi điểm về medoid gần nhất."""
    D_arr = np.asarray(D, dtype=np.float64)
    if init is None:
        medoids_0 = build(D_arr, k)
    else:
        medoids_0 = []
        for diem in init:
            medoids_0.append(int(diem))
    medoids, chi_phi_cuoi, lich_su = swap(D_arr, medoids_0, max_iter=max_iter)
    nhan = np.argmin(D_arr[:, medoids], axis=1).astype(np.int64)
    return {
        "medoid": medoids,
        "nhan": nhan,
        "chi_phi": float(chi_phi_cuoi),
        "lich_su_chi_phi": lich_su,
        "n_swap": len(lich_su) - 1,
    }


def gan_medoid(X, X_medoid, co_khoi=2048):
    """Gán các hạt ngoài mẫu con về medoid gần nhất."""
    nhan, _ = gan_gan_nhat(X, X_medoid, co_khoi=co_khoi)
    return nhan


def clara(X, k, n_mau=3000, so_lan=5, seed=0, y=None):
    """CLARA: chạy PAM trên nhiều mẫu con, giữ bộ medoid có chi phí nhỏ nhất trên toàn tập."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    rng = np.random.default_rng(int(seed))
    ket_qua_tot_nhat = None

    for lan in range(int(so_lan)):
        if y is not None:
            idx_sub = lay_mau_con(y, n_mau=min(n_mau, n), seed=int(seed) + lan)
        else:
            idx_sub = np.sort(rng.choice(n, size=min(n_mau, n), replace=False)).astype(np.int64)

        D_mau = ma_tran_khoang_cach(X_arr[idx_sub])
        res_sub = pam(D_mau, k)
        med_goc = idx_sub[res_sub["medoid"]].tolist()
        nhan_all, d_all = gan_gan_nhat(X_arr, X_arr[med_goc])
        chi_phi_all = float(np.sum(d_all))
        if ket_qua_tot_nhat is None or chi_phi_all < ket_qua_tot_nhat["chi_phi"]:
            ket_qua_tot_nhat = {
                "medoid": med_goc,
                "nhan": nhan_all,
                "chi_phi": chi_phi_all,
                "lich_su_chi_phi": res_sub["lich_su_chi_phi"],
                "n_swap": res_sub["n_swap"],
            }

    assert ket_qua_tot_nhat is not None
    return ket_qua_tot_nhat


if __name__ == "__main__":
    pam_k7_path = ROOT_DIR / "app" / "models" / "pam_k7.joblib"
    if pam_k7_path.exists():
        import joblib

        pam_data = joblib.load(pam_k7_path)
        print("=== KET QUA PAM TREN DRY BEAN (k = 7, n = 3.000) ===")
        for key, label in [("d4", "PCA d = 4 (95,0% phuong sai)"), ("d16", "Goc d = 16 (100% phuong sai)")]:
            hist = pam_data[key]["lich_su_chi_phi"]
            giam = hist[0] - hist[-1]
            pct = (giam / hist[0]) * 100.0 if hist[0] > 0 else 0.0
            chuoi = " -> ".join(f"{v:.1f}" for v in hist)
            print(f"[{label}] {len(hist) - 1} buoc SWAP | giam {giam:.1f} ({pct:.2f}%)")
            print(f"  lich_su_chi_phi: {chuoi}")
    else:
        rng = np.random.default_rng(0)
        X_mau = np.vstack([rng.normal(0.0, 0.4, (10, 3)), rng.normal(5.0, 0.4, (10, 3))])
        kq = pam(ma_tran_khoang_cach(X_mau), k=2)
        print(f"[OK] models/pam.py: medoids={kq['medoid']}, chi phí={kq['chi_phi']:.4f}, SWAP={kq['n_swap']} bước")
