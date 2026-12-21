"""Khoảng cách Euclid theo khối, Silhouette tự viết và đo RAM ma trận khoảng cách."""

import gc
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import psutil

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.cau_hinh import HAT_GIONG


DEFAULT_MEMORY_CSV = ROOT_DIR / "results" / "bang" / "bo_nho_ma_tran.csv"


def euclid_theo_khoi(A, B=None, co_khoi=1024, binh_phuong=False):
    """Sinh lần lượt từng khối dòng của ma trận khoảng cách A–B (không giữ cả ma trận trong RAM)."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = A_arr if B is None else np.asarray(B, dtype=np.float64)
    so_dong_A = len(A_arr)
    so_dong_B = len(B_arr)
    so_cot = A_arr.shape[1]

    # Mỗi khối tối đa ~2 triệu ô float64 (~16 MB).
    gioi_han = max(1, 2_000_000 // max(so_dong_B, 1))
    buoc = min(max(1, int(co_khoi)), gioi_han)

    if so_dong_B > 2000:
        # Nhiều điểm: dùng a² + b² - 2ab, trừ trung bình trước để giảm sai số làm tròn.
        mu = B_arr.mean(axis=0)
        Ac = A_arr - mu
        Bc = B_arr - mu
        a2 = np.sum(Ac * Ac, axis=1).reshape(-1, 1)
        b2 = np.sum(Bc * Bc, axis=1).reshape(1, -1)

    for dau in range(0, so_dong_A, buoc):
        cuoi = min(dau + buoc, so_dong_A)
        if so_dong_B > 2000:
            d2 = Ac[dau:cuoi] @ Bc.T
            d2 *= -2.0
            d2 += a2[dau:cuoi]
            d2 += b2
            d2[d2 < 0] = 0
        else:
            # Ít điểm: cộng bình phương độ lệch từng cột (chính xác hơn a² + b² - 2ab).
            d2 = np.zeros((cuoi - dau, so_dong_B))
            for cot in range(so_cot):
                chenh_lech = A_arr[dau:cuoi, cot].reshape(-1, 1) - B_arr[:, cot].reshape(1, -1)
                d2 += chenh_lech * chenh_lech
        if binh_phuong:
            khoang_cach = d2
        else:
            khoang_cach = np.sqrt(d2)
        yield dau, cuoi, khoang_cach


def ma_tran_khoang_cach(X, co_khoi=1024, max_n=6000):
    """Dựng ma trận khoảng cách n x n theo khối, chặn n > `max_n` để không tràn RAM."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    if max_n is not None and n > max_n:
        raise MemoryError(f"Ma trận {n}x{n} tốn ~{n*n*8/1e9:.2f} GB, vượt giới hạn max_n={max_n}.")

    D = np.empty((n, n), dtype=np.float64)
    for i0, i1, khoi in euclid_theo_khoi(X_arr, None, co_khoi=co_khoi):
        D[i0:i1] = khoi
    np.fill_diagonal(D, 0.0)
    # Ép đối xứng tuyệt đối (công thức a² + b² - 2ab có thể lệch ở chữ số cuối).
    return 0.5 * (D + D.T)


def gan_gan_nhat(X, tam, co_khoi=2048):
    """Gán mỗi điểm vào tâm gần nhất, trả về nhãn và khoảng cách tới tâm đó."""
    X_arr = np.asarray(X, dtype=np.float64)
    tam_arr = np.asarray(tam, dtype=np.float64)
    n = len(X_arr)
    nhan = np.empty(n, dtype=np.int64)
    d_min = np.empty(n, dtype=np.float64)

    for i0, i1, khoi_d2 in euclid_theo_khoi(X_arr, tam_arr, co_khoi=co_khoi, binh_phuong=True):
        chi_so = np.argmin(khoi_d2, axis=1)
        nhan[i0:i1] = chi_so
        d2_min = khoi_d2[np.arange(i1 - i0), chi_so]
        d_min[i0:i1] = np.sqrt(np.maximum(d2_min, 0.0))
    return nhan, d_min


def _chuan_bi_sil(nh):
    _, inv = np.unique(np.asarray(nh), return_inverse=True)
    k = 0
    if len(inv) > 0:
        k = int(inv.max()) + 1
    return {
        "nhan": inv,
        "so_cum": k,
        "so_luong": np.bincount(inv, minlength=max(k, 1)).astype(np.float64),
        "sil": np.zeros(len(inv), dtype=np.float64),
    }


def _cap_nhat_sil_khoi(khoi, meta_item, i0, i1):
    """Tính Silhouette cho các dòng i0..i1 từ khối khoảng cách `khoi`."""
    inv = meta_item["nhan"]
    k = meta_item["so_cum"]
    counts = meta_item["so_luong"]
    s_i = meta_item["sil"]
    if k < 2:
        return
    so_dong = i1 - i0
    tong_cum = np.zeros((so_dong, k))
    for cum in range(k):
        tong_cum[:, cum] = khoi[:, inv == cum].sum(axis=1)

    # a: khoảng cách trung bình trong cụm (trừ chính nó); b: trung bình nhỏ nhất tới cụm khác.
    # Cụm chỉ có 1 điểm thì s = 0 theo định nghĩa.
    for dong in range(so_dong):
        vi_tri = i0 + dong
        cum_hien_tai = inv[vi_tri]
        if counts[cum_hien_tai] <= 1:
            continue
        a = tong_cum[dong, cum_hien_tai] / (counts[cum_hien_tai] - 1)
        b = np.inf
        for cum in range(k):
            if cum != cum_hien_tai:
                trung_binh = tong_cum[dong, cum] / counts[cum]
                if trung_binh < b:
                    b = trung_binh
        mau = max(a, b)
        if mau > 0:
            s_i[vi_tri] = (b - a) / mau


def silhouette_theo_khoi(X, nhan, co_khoi=256):
    """Silhouette trung bình (và từng điểm) tính theo khối trên đúng không gian `X`."""
    X_arr = np.asarray(X, dtype=np.float64)
    item = _chuan_bi_sil(nhan)
    if item["so_cum"] < 2 or len(X_arr) < 2:
        return item["sil"], 0.0

    for i0, i1, khoi in euclid_theo_khoi(X_arr, None, co_khoi=co_khoi):
        _cap_nhat_sil_khoi(khoi, item, i0, i1)
    return item["sil"], float(np.mean(item["sil"]))


def silhouette_nhieu_phan_hoach(X, ds_nhan, co_khoi=256):
    """Silhouette của nhiều phân hoạch trên cùng `X`, chỉ quét ma trận khoảng cách một lần."""
    X_arr = np.asarray(X, dtype=np.float64)
    ds_arr = [np.asarray(nh) for nh in ds_nhan]
    if len(X_arr) < 2 or not ds_arr:
        return [0.0] * len(ds_arr)

    meta = [_chuan_bi_sil(nh) for nh in ds_arr]
    for i0, i1, khoi in euclid_theo_khoi(X_arr, None, co_khoi=co_khoi):
        for item in meta:
            _cap_nhat_sil_khoi(khoi, item, i0, i1)
    ket_qua = []
    for item in meta:
        if item["so_cum"] >= 2:
            diem_trung_binh = float(np.mean(item["sil"]))
        else:
            diem_trung_binh = 0.0
        ket_qua.append(diem_trung_binh)
    return ket_qua


def do_bo_nho(cac_n=(1000, 2000, 3000, 5000), d=16, duong_dan_luu=DEFAULT_MEMORY_CSV):
    """Đo RAM tăng thêm khi dựng ma trận n x n (căn cứ chọn mẫu n = 3.000 cho PAM)."""

    proc = psutil.Process(os.getpid())
    rng = np.random.default_rng(HAT_GIONG)
    ket_qua = []

    for n in cac_n:
        n_int = int(n)
        X_tmp = rng.normal(size=(n_int, d))
        gc.collect()
        rss_truoc = proc.memory_info().rss
        D = ma_tran_khoang_cach(X_tmp, max_n=None)
        _ = float(D[0, 0] + D[-1, -1])
        rss_sau = proc.memory_info().rss
        ram_trong = psutil.virtual_memory().available
        byte_lt = n_int * n_int * 8

        ket_qua.append({
            "n": n_int,
            "byte_ly_thuyet": byte_lt,
            "mb_ly_thuyet": round(byte_lt / (1024 ** 2), 2),
            "rss_do_duoc": max(rss_sau - rss_truoc, 0),
            "mb_rss_do_duoc": round(max(rss_sau - rss_truoc, 0) / (1024 ** 2), 2),
            "rss_tong_tien_trinh": rss_sau,
            "ram_con_trong": ram_trong,
            "gb_ram_con_trong": round(ram_trong / (1024 ** 3), 2),
        })
        del D, X_tmp
        gc.collect()

    df = pd.DataFrame(ket_qua)
    if duong_dan_luu is not None:
        out_path = Path(duong_dan_luu)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    X_mau = np.vstack([np.zeros((6, 4)), np.full((6, 4), 5.0)])
    D_mau = ma_tran_khoang_cach(X_mau)
    _, sil = silhouette_theo_khoi(X_mau, np.array([0] * 6 + [1] * 6))
    print(f"[OK] models/khoang_cach.py: D={D_mau.shape}, Silhouette mẫu={sil:.4f}")
