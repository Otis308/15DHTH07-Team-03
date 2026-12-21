"""K-Means (Lloyd) với khởi tạo K-Means++ tự viết bằng NumPy."""

from pathlib import Path
import sys

import numpy as np

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.cau_hinh import bat_utf8_console
from models.khoang_cach import gan_gan_nhat


def kmeanspp(X, k, rng):
    """Chọn tâm đầu ngẫu nhiên; tâm sau ưu tiên điểm ở xa các tâm đã có."""
    X_arr = np.asarray(X, dtype=float)
    n, d = X_arr.shape
    tam = np.empty((k, d))
    vi_tri = int(rng.integers(0, n))
    tam[0] = X_arr[vi_tri]
    d2_min = np.sum((X_arr - tam[0]) ** 2, axis=1)

    for cum in range(1, k):
        tong = float(d2_min.sum())
        if tong == 0:
            vi_tri = int(rng.integers(0, n))
        else:
            xac_suat = d2_min / tong
            vi_tri = int(rng.choice(n, p=xac_suat))
        tam[cum] = X_arr[vi_tri]
        d2_moi = np.sum((X_arr - tam[cum]) ** 2, axis=1)
        d2_min = np.minimum(d2_min, d2_moi)
    return tam


def _cap_nhat_tam(X, nhan, k, tam_cu, rng):
    """Tâm mới = trung bình mỗi cụm; cụm rỗng thì lấy điểm đang xa tâm của nó nhất."""
    tam_moi = np.zeros((k, X.shape[1]), dtype=np.float64)
    cum_rong = []
    for c in range(k):
        diem_trong_cum = X[nhan == c]
        if len(diem_trong_cum) > 0:
            tam_moi[c] = diem_trong_cum.mean(axis=0)
        else:
            cum_rong.append(c)

    if len(cum_rong) > 0:
        xa_nhat = np.argsort(np.sum((X - tam_cu[nhan]) ** 2, axis=1))[::-1]
        for j, c in enumerate(cum_rong):
            if j < len(xa_nhat):
                idx = int(xa_nhat[j])
            else:
                idx = int(rng.integers(0, len(X)))
            tam_moi[c] = X[idx]
    return tam_moi


def kmeans(X, k, n_init=10, max_iter=300, tol=0.0001, seed=0, init=None):
    """Chạy Lloyd `n_init` lần (hoặc 1 lần nếu truyền `init`), giữ lần có SSE nhỏ nhất."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = X_arr.shape[0]
    if k < 1 or k > n:
        raise ValueError(f"k={k} không hợp lệ với n={n}.")

    rng = np.random.default_rng(int(seed))
    # Ngưỡng dừng tương đối theo phương sai dữ liệu, giống cách scikit-learn dùng `tol`.
    phuong_sai_tb = max(float(np.mean(np.var(X_arr, axis=0))), 1e-12)
    tol_eff = float(tol) * phuong_sai_tb
    if init is not None:
        so_lan = 1
    else:
        so_lan = max(1, int(n_init))
    ket_qua_tot_nhat = None

    for lan in range(so_lan):
        if init is not None:
            tam = np.array(init, dtype=np.float64, copy=True)
        else:
            tam = kmeanspp(X_arr, k, rng)
        nhan_cu = None
        lich_su_sse = []
        n_iter = 0

        for it in range(1, int(max_iter) + 1):
            nhan, khoang_cach = gan_gan_nhat(X_arr, tam)
            lich_su_sse.append(float(np.sum(khoang_cach ** 2)))
            n_iter = it
            if nhan_cu is not None and np.array_equal(nhan, nhan_cu):
                break
            tam_moi = _cap_nhat_tam(X_arr, nhan, k, tam, rng)
            dich = float(np.sum((tam_moi - tam) ** 2))
            tam = tam_moi
            nhan_cu = nhan
            if dich <= tol_eff:
                break

        nhan_cuoi, d_cuoi = gan_gan_nhat(X_arr, tam)
        sse_cuoi = float(np.sum(d_cuoi ** 2))
        if ket_qua_tot_nhat is None or sse_cuoi < ket_qua_tot_nhat["sse"]:
            ket_qua_tot_nhat = {"tam": tam, "nhan": nhan_cuoi, "sse": sse_cuoi, "n_iter": n_iter, "lich_su_sse": lich_su_sse}

    assert ket_qua_tot_nhat is not None
    return ket_qua_tot_nhat


if __name__ == "__main__":
    bat_utf8_console()
    km_k7_path = ROOT_DIR / "app" / "models" / "kmeans_k7.joblib"
    if km_k7_path.exists():
        import joblib

        km_data = joblib.load(km_k7_path)
        print("=== KET QUA K-MEANS++ TREN DRY BEAN (k = 7, n = 10.888, n_init = 10) ===")
        for key, label in [
            ("d4", "PCA d = 4 (95,0% phuong sai)"),
            ("d7", "PCA d = 7 (99,0% phuong sai)"),
            ("d16", "Goc d = 16 (100% phuong sai)"),
        ]:
            info = km_data[key]
            print(f"[{label}] shape tam = {info['tam'].shape} | SSE = {info['sse']:.1f}")
    else:
        rng = np.random.default_rng(0)
        X_mau = np.vstack([rng.normal(0.0, 0.4, (20, 3)), rng.normal(5.0, 0.4, (20, 3))])
        kq = kmeans(X_mau, k=2, n_init=3, seed=0)
        print(f"[OK] models/kmeans.py: 2 cụm sau {kq['n_iter']} vòng, SSE={kq['sse']:.4f}")
