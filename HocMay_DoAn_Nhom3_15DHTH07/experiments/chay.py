"""Chạy thực nghiệm DA-14: PAM vs K-Means trên các không gian PCA, tiêm ngoại lai,
kiểm định Wilcoxon, mốc Random Forest, Ward (hướng B) và lưu mô hình cho app."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.nap import doc_va_kiem_ke
from data.tien_xu_ly import (
    ap_chuan_hoa,
    chia_phan_tang,
    khop_chuan_hoa,
    lay_mau_con,
    ma_hoa_nhan,
    tiem_ngoai_lai,
)
from experiments.cau_hinh import (
    CAC_CHIEU_LUU_MO_HINH,
    COT_NGOAI_LAI,
    CO_MAU_DO_BO_NHO,
    CO_MAU_DO_BO_NHO_NHANH,
    CV_SO_PHAN,
    HAT_GIONG,
    HE_SO_NGOAI_LAI,
    KMEANS_MAX_ITER,
    KMEANS_TOL,
    LUOI_D_TNA,
    LUOI_D_TNB,
    LUOI_KC_NHANH,
    LUOI_KC_TNB,
    LUOI_KC_WARD,
    N_INIT_KMEANS,
    N_MAU_DAY_DU,
    N_MAU_NHANH,
    RF_CAC_CHIEU_PCA,
    RF_SO_CAY,
    SEEDS_DAY_DU,
    SEEDS_NHANH,
    TY_LE_KIEM_TRA,
    TY_LE_NGOAI_LAI,
)
from models.doi_chieu import ward_scipy
from models.giam_chieu import chieu, khop_pca
from models.khoang_cach import (
    do_bo_nho,
    gan_gan_nhat,
    ma_tran_khoang_cach,
    silhouette_nhieu_phan_hoach,
    silhouette_theo_khoi,
)
from models.kmeans import kmeans
from models.pam import gan_medoid, pam
from models.phan_cap import cat_cay, cophenetic, quet_ward, ward


THU_MUC_BANG = ROOT_DIR / "results" / "bang"
THU_MUC_MO_HINH = ROOT_DIR / "app" / "models"


def _comb2(x):
    """C(x, 2) = x(x - 1) / 2."""
    return x * (x - 1.0) / 2.0


def bang_cheo(y, nhan, ten_lop=None, ten_cot_prefix='Cum_'):
    """Bảng đếm chéo: hàng là giống thật, cột là cụm."""
    df_tmp = pd.DataFrame({"Class": np.asarray(y, dtype=str), "Cum": np.asarray(nhan)})
    df_bc = pd.crosstab(df_tmp["Class"], df_tmp["Cum"])
    hang_chuan = list(ten_lop) if ten_lop is not None else sorted(df_bc.index)
    df_bc = df_bc.reindex(hang_chuan, axis=0, fill_value=0)
    df_bc = df_bc.reindex(sorted(df_bc.columns), axis=1, fill_value=0)
    df_bc.columns = [f"{ten_cot_prefix}{c}" for c in df_bc.columns]
    df_bc.index.name = None
    return df_bc


def ari(y, nhan):
    """ARI tự viết từ bảng đếm chéo (công thức Hubert–Arabie)."""
    bang = bang_cheo(y, nhan).to_numpy(dtype=np.float64)
    n = float(bang.sum())
    if n < 2.0:
        return 0.0
    sum_c = float(_comb2(bang).sum())
    a = float(_comb2(bang.sum(axis=1)).sum())
    b = float(_comb2(bang.sum(axis=0)).sum())
    tot = float(_comb2(n))
    ky_vong = (a * b) / tot
    mau = 0.5 * (a + b) - ky_vong
    if abs(mau) < 1e-12:
        return 1.0
    return float((sum_c - ky_vong) / mau)


def nmi(y, nhan):
    """NMI tự viết: MI / trung bình cộng (H(y) + H(cụm)), cùng cách chuẩn hóa mặc định của sklearn."""
    bang = bang_cheo(y, nhan).to_numpy(dtype=np.float64)
    n = float(bang.sum())
    if n == 0.0:
        return 0.0
    pxy = bang / n
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    mi = 0.0
    hx = 0.0
    hy = 0.0
    for i in range(len(px)):
        for j in range(len(py)):
            if pxy[i, j] > 0:
                ti_so = pxy[i, j] / (px[i] * py[j])
                mi += pxy[i, j] * np.log(ti_so)
    for xac_suat in px:
        if xac_suat > 0:
            hx -= xac_suat * np.log(xac_suat)
    for xac_suat in py:
        if xac_suat > 0:
            hy -= xac_suat * np.log(xac_suat)
    mau = 0.5 * (hx + hy)
    if mau < 1e-12:
        return 0.0
    return float(mi / mau)


def _chuan_bi_khong_gian(X_tr, y_tr, n_mau, seed, co_ngoai_lai=False, chuan_hoa=True):
    """Tập Train (sạch hoặc đã tiêm 1% ngoại lai); scaler và PCA khớp lại trên chính tập đó."""
    X_lam = np.array(X_tr, dtype=np.float64, copy=True)
    if co_ngoai_lai:
        X_lam, info = tiem_ngoai_lai(X_lam, ty_le=TY_LE_NGOAI_LAI, he_so=HE_SO_NGOAI_LAI, cot=COT_NGOAI_LAI, seed=seed)
    else:
        info = {"idx": np.empty(0, dtype=np.int64), "he_so": np.empty(0, dtype=np.float64)}

    if chuan_hoa:
        scaler = khop_chuan_hoa(X_lam)
        Z_tr = ap_chuan_hoa(scaler, X_lam)
        pca_mh = khop_pca(Z_tr)
    else:
        scaler, pca_mh = None, None
        Z_tr = X_lam

    return {
        "X_tr": X_lam,
        "y_tr": y_tr,
        "Z_tr": Z_tr,
        "scaler": scaler,
        "pca_mh": pca_mh,
        "idx_mau": lay_mau_con(y_tr, n_mau=n_mau, seed=seed),
        "idx_ngoai_lai": info["idx"],
        "he_so_ngoai_lai": info["he_so"],
    }


def _lay_ma_tran_d_chieu(du_lieu, d):
    """Train chuẩn hóa 16 chiều, hoặc chiếu xuống d chiều PCA."""
    Z_tr = du_lieu["Z_tr"]
    if d >= Z_tr.shape[1] or du_lieu["pca_mh"] is None:
        return Z_tr
    return chieu(du_lieu["pca_mh"], Z_tr, d)


def chay_mot(du_lieu, d, kc, seed, thuat_toan, co_ngoai_lai=False, D_sub=None, t_dist=0.0, tinh_sil=True):
    """Một lần chạy: pam / kmeans / mot_cum (mốc sàn) / kmeans_chua_chuan_hoa."""
    # 1. Lấy cùng mẫu con. 2. Chạy thuật toán. 3. Gán toàn Train. 4. Chấm điểm.
    y_tr = du_lieu["y_tr"]
    idx_mau = du_lieu["idx_mau"]
    dk_ten = "ngoai_lai" if co_ngoai_lai else "sach"

    if thuat_toan == "mot_cum":
        nhan_all = np.zeros(len(y_tr), dtype=np.int64)
        return {
            "dieu_kien": dk_ten, "thuat_toan": thuat_toan, "d": int(d), "kc": 1, "seed": int(seed),
            "ari": 0.0, "nmi": 0.0, "sil": 0.0, "sil_goc16": 0.0, "thoi_gian_s": 0.0,
            "chi_phi": float("nan"), "medoid_toan_cuc": None, "nhan_toan_bo": nhan_all,
        }

    space = du_lieu["X_tr"] if thuat_toan == "kmeans_chua_chuan_hoa" else _lay_ma_tran_d_chieu(du_lieu, d)
    med_list = None
    t0 = time.perf_counter()

    if thuat_toan == "pam":
        D_use = ma_tran_khoang_cach(space[idx_mau], co_khoi=1024) if D_sub is None else D_sub
        res = pam(D_use, k=int(kc))
        med_g = idx_mau[res["medoid"]]
        nhan_all = gan_medoid(space, space[med_g])
        tg = time.perf_counter() - t0
        if D_sub is not None:
            tg += float(t_dist)
        chi_phi_val = float(res["chi_phi"])
        med_list = med_g.tolist()
    elif thuat_toan in ("kmeans", "kmeans_chua_chuan_hoa"):
        # Khớp trên cùng mẫu con với PAM rồi gán toàn bộ Train, để hai thuật toán so sánh công bằng.
        res = kmeans(
            space[idx_mau], k=int(kc), n_init=N_INIT_KMEANS,
            max_iter=KMEANS_MAX_ITER, tol=KMEANS_TOL, seed=int(seed),
        )
        nhan_all, _ = gan_gan_nhat(space, res["tam"])
        tg = time.perf_counter() - t0
        chi_phi_val = float(res["sse"])
    else:
        raise ValueError(f"Thuật toán không hợp lệ: {thuat_toan}")

    sil_val = float("nan")
    if tinh_sil:
        _, sil_val = silhouette_theo_khoi(space, nhan_all, co_khoi=1024)
    sil_goc16 = sil_val
    if tinh_sil and d < du_lieu["Z_tr"].shape[1] and thuat_toan != "kmeans_chua_chuan_hoa":
        _, sil_goc16 = silhouette_theo_khoi(du_lieu["Z_tr"], nhan_all, co_khoi=1024)
    return {
        "dieu_kien": dk_ten,
        "thuat_toan": thuat_toan,
        "d": int(space.shape[1]),
        "kc": int(kc),
        "seed": int(seed),
        "ari": ari(y_tr, nhan_all),
        "nmi": nmi(y_tr, nhan_all),
        "sil": float(sil_val),
        "sil_goc16": float(sil_goc16),
        "thoi_gian_s": float(tg),
        "chi_phi": chi_phi_val,
        "medoid_toan_cuc": med_list,
        "nhan_toan_bo": nhan_all,
    }


def _chay_mot_seed_dk(X_tr, y_tr, theo_d, n_mau, seed, co_out, chay_baseline):
    """Chạy hết lưới (d, k) cho một cặp (điều kiện sạch/ngoại lai, seed)."""
    t_s = time.perf_counter()
    ten_dk = "ngoai_lai" if co_out else "sach"
    du_lieu = _chuan_bi_khong_gian(X_tr, y_tr, n_mau=n_mau, seed=seed, co_ngoai_lai=co_out, chuan_hoa=True)
    hang = []
    can_sil16 = []

    for d, k_list in theo_d.items():
        space = _lay_ma_tran_d_chieu(du_lieu, d)
        t0 = time.perf_counter()
        D_sub = ma_tran_khoang_cach(space[du_lieu["idx_mau"]], co_khoi=1024)
        t_dist = time.perf_counter() - t0

        rows_d, nhan_d = [], []
        for kc in k_list:
            for algo in ("pam", "kmeans"):
                la_pam = algo == "pam"
                # Ma trận khoảng cách dựng 1 lần cho mỗi d; thời gian dựng được cộng vào thời gian PAM.
                kq = chay_mot(
                    du_lieu, d=d, kc=kc, seed=seed, thuat_toan=algo,
                    co_ngoai_lai=co_out, D_sub=D_sub if la_pam else None,
                    t_dist=t_dist if la_pam else 0.0, tinh_sil=False,
                )
                nhan_all = kq.pop("nhan_toan_bo")
                kq.pop("medoid_toan_cuc", None)
                rows_d.append(kq)
                nhan_d.append(nhan_all)

        # Silhouette của mọi phân hoạch cùng d tính trong một lượt quét khoảng cách.
        cac_sil = silhouette_nhieu_phan_hoach(space, nhan_d, co_khoi=1024)
        for kq, sil_v, nhan_all in zip(rows_d, cac_sil, nhan_d):
            kq["sil"] = float(sil_v)
            if d >= du_lieu["Z_tr"].shape[1]:
                kq["sil_goc16"] = float(sil_v)
            elif kq["kc"] == 7:
                can_sil16.append((len(hang), nhan_all))
            hang.append(kq)

    if can_sil16:
        cac_nhan = [nh for _, nh in can_sil16]
        ds16 = silhouette_nhieu_phan_hoach(du_lieu["Z_tr"], cac_nhan, co_khoi=1024)
        for (row_idx, _), s16 in zip(can_sil16, ds16):
            hang[row_idx]["sil_goc16"] = float(s16)

    if chay_baseline:
        for algo, kc_b in (("mot_cum", 1), ("kmeans_chua_chuan_hoa", 7)):
            kq_b = chay_mot(du_lieu, d=16, kc=kc_b, seed=seed, thuat_toan=algo, co_ngoai_lai=co_out)
            kq_b.pop("nhan_toan_bo", None)
            kq_b.pop("medoid_toan_cuc", None)
            hang.append(kq_b)

    print(f"  [Quét] {ten_dk:9s} | seed={seed} | {time.perf_counter() - t_s:.1f}s", flush=True)
    return hang


def quet(
    X_tr,
    y_tr,
    luoi_d=LUOI_D_TNB,
    luoi_kc=LUOI_KC_TNB,
    seeds=SEEDS_DAY_DU,
    ngoai_lai=(False, True),
    n_mau=N_MAU_DAY_DU,
    cap_dk_bo_sung=None,
    chay_baseline=True,
    thu_muc_checkpoint=None,
    workers=1,
):
    """Quét lưới (d, k) cho từng điều kiện và từng seed, chạy tuần tự (workers=1).
    `thu_muc_checkpoint` giữ lại cho tương thích lời gọi cũ, không còn dùng."""
    # Lặp lần lượt từng seed và điều kiện; không chọn cấu hình bằng nhãn thật.
    if workers != 1:
        raise ValueError("Bản chạy tuần tự dùng workers=1.")
    # Lập các cặp (số chiều, số cụm). Dùng set để bỏ cặp trùng.
    cac_cau_hinh = set()
    for d in luoi_d:
        for k in luoi_kc:
            cac_cau_hinh.add((int(d), int(k)))
    if cap_dk_bo_sung is not None:
        for d, k in cap_dk_bo_sung:
            cac_cau_hinh.add((int(d), int(k)))

    theo_d = {}
    for d, k in sorted(cac_cau_hinh):
        if d not in theo_d:
            theo_d[d] = []
        theo_d[d].append(k)

    if isinstance(ngoai_lai, bool):
        dk_list = [ngoai_lai]
    else:
        dk_list = []
        for dieu_kien in ngoai_lai:
            dk_list.append(bool(dieu_kien))
    hang = []
    for co_out in dk_list:
        for seed in seeds:
            hang.extend(_chay_mot_seed_dk(X_tr, y_tr, theo_d, n_mau, int(seed), co_out, chay_baseline))

    cot = ["dieu_kien", "thuat_toan", "d", "kc", "seed", "ari", "nmi", "sil", "sil_goc16", "thoi_gian_s", "chi_phi"]
    bang = pd.DataFrame(hang)
    return bang[cot]


def _std_ddof1(s):
    """Độ lệch chuẩn mẫu (ddof=1); chỉ có 1 giá trị thì trả 0."""
    if len(s) <= 1:
        return 0.0
    return float(np.std(s, ddof=1))


def _tong_hop_tung_nhom(bang, khoa, cac_cot):
    """Gom theo `khoa`, mỗi phần tử của `cac_cot` là (tên mới, cột gốc, 'mean' | 'std' | 'nunique')."""
    cac_dong = []
    ten_cot = khoa + [ten_moi for ten_moi, _, _ in cac_cot]
    for gia_tri, nhom in bang.groupby(khoa):
        dong = dict(zip(khoa, gia_tri))
        for ten_moi, cot_goc, cach_tinh in cac_cot:
            so_lieu = nhom[cot_goc]
            if cach_tinh == 'mean':
                dong[ten_moi] = so_lieu.mean()
            elif cach_tinh == 'nunique':
                dong[ten_moi] = so_lieu.nunique()
            else:
                dong[ten_moi] = _std_ddof1(so_lieu)
        cac_dong.append(dong)
    return pd.DataFrame(cac_dong, columns=ten_cot)


def tong_hop(df):
    """Trả về 3 bảng mean ± SD: dữ liệu sạch, có ngoại lai, và bảng trước–sau ghép theo seed."""
    khoa = ['dieu_kien', 'thuat_toan', 'd', 'kc']
    cac_cot = [
        ('ari_mean', 'ari', 'mean'),
        ('ari_std', 'ari', 'std'),
        ('nmi_mean', 'nmi', 'mean'),
        ('nmi_std', 'nmi', 'std'),
        ('sil_mean', 'sil', 'mean'),
        ('sil_std', 'sil', 'std'),
        ('sil_goc16_mean', 'sil_goc16', 'mean'),
        ('sil_goc16_std', 'sil_goc16', 'std'),
        ('time_mean', 'thoi_gian_s', 'mean'),
        ('time_std', 'thoi_gian_s', 'std'),
        ('so_seed', 'seed', 'nunique'),
    ]
    bang_sach = df[df['dieu_kien'] == 'sach']
    bang_ngoai_lai = df[df['dieu_kien'] == 'ngoai_lai']
    thu_tu = ['thuat_toan', 'd', 'kc']
    df_sach = _tong_hop_tung_nhom(bang_sach, khoa, cac_cot).sort_values(thu_tu).reset_index(drop=True)
    df_out = _tong_hop_tung_nhom(bang_ngoai_lai, khoa, cac_cot).sort_values(thu_tu).reset_index(drop=True)

    # ΔARI tính theo từng cặp (cùng cấu hình, cùng seed) rồi mới lấy trung bình.
    khoa_ghep = ['thuat_toan', 'd', 'kc', 'seed']
    cot_ghep = khoa_ghep + ['ari', 'nmi', 'sil', 'thoi_gian_s']
    truoc = bang_sach[cot_ghep]
    sau = bang_ngoai_lai[cot_ghep]
    bang_ghep = pd.merge(truoc, sau, on=khoa_ghep, suffixes=('_sach', '_ngoai_lai'))
    bang_ghep['delta_ari'] = bang_ghep['ari_ngoai_lai'] - bang_ghep['ari_sach']
    bang_ghep['delta_nmi'] = bang_ghep['nmi_ngoai_lai'] - bang_ghep['nmi_sach']
    cac_cot_truoc_sau = [
        ('ari_sach_mean', 'ari_sach', 'mean'),
        ('ari_sach_std', 'ari_sach', 'std'),
        ('ari_ngoai_lai_mean', 'ari_ngoai_lai', 'mean'),
        ('ari_ngoai_lai_std', 'ari_ngoai_lai', 'std'),
        ('delta_ari_mean', 'delta_ari', 'mean'),
        ('delta_ari_std', 'delta_ari', 'std'),
        ('nmi_sach_mean', 'nmi_sach', 'mean'),
        ('nmi_ngoai_lai_mean', 'nmi_ngoai_lai', 'mean'),
        ('delta_nmi_mean', 'delta_nmi', 'mean'),
        ('sil_sach_mean', 'sil_sach', 'mean'),
        ('sil_sach_std', 'sil_sach', 'std'),
        ('sil_ngoai_lai_mean', 'sil_ngoai_lai', 'mean'),
        ('sil_ngoai_lai_std', 'sil_ngoai_lai', 'std'),
        ('time_sach_mean', 'thoi_gian_s_sach', 'mean'),
        ('time_sach_std', 'thoi_gian_s_sach', 'std'),
        ('time_ngoai_lai_mean', 'thoi_gian_s_ngoai_lai', 'mean'),
        ('time_ngoai_lai_std', 'thoi_gian_s_ngoai_lai', 'std'),
    ]
    df_ts = _tong_hop_tung_nhom(bang_ghep, thu_tu, cac_cot_truoc_sau).sort_values(thu_tu).reset_index(drop=True)
    return df_sach, df_out, df_ts


def _fmt_ms(mean, std, digits=3):
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def xuat_benchmark_table(bang_truoc_sau):
    """Bảng tóm tắt dạng JSON cho giao diện web, nhóm theo số chiều d."""
    out = {}
    for d in sorted(bang_truoc_sau["d"].unique()):
        p = bang_truoc_sau[(bang_truoc_sau["d"] == d) & (bang_truoc_sau["thuat_toan"] == "pam")].set_index("kc")
        k = bang_truoc_sau[(bang_truoc_sau["d"] == d) & (bang_truoc_sau["thuat_toan"] == "kmeans")].set_index("kc")
        ks = sorted(set(p.index).intersection(k.index))
        if not ks:
            continue
        hang_theo_d = []
        for kc in ks:
            hang_theo_d.append({
                "k": int(kc),
                "cMed": _fmt_ms(p.loc[kc, "ari_sach_mean"], p.loc[kc, "ari_sach_std"]),
                "cKm": _fmt_ms(k.loc[kc, "ari_sach_mean"], k.loc[kc, "ari_sach_std"]),
                "cSil": _fmt_ms(p.loc[kc, "sil_sach_mean"], p.loc[kc, "sil_sach_std"]),
                "cSilKm": _fmt_ms(k.loc[kc, "sil_sach_mean"], k.loc[kc, "sil_sach_std"]),
                "cTime": _fmt_ms(p.loc[kc, "time_sach_mean"], p.loc[kc, "time_sach_std"], 2),
                "oMed": _fmt_ms(p.loc[kc, "ari_ngoai_lai_mean"], p.loc[kc, "ari_ngoai_lai_std"]),
                "oKm": _fmt_ms(k.loc[kc, "ari_ngoai_lai_mean"], k.loc[kc, "ari_ngoai_lai_std"]),
                "oSil": _fmt_ms(p.loc[kc, "sil_ngoai_lai_mean"], p.loc[kc, "sil_ngoai_lai_std"]),
                "oTime": _fmt_ms(p.loc[kc, "time_ngoai_lai_mean"], p.loc[kc, "time_ngoai_lai_std"], 2),
                "dMed": round(float(p.loc[kc, "delta_ari_mean"]), 4),
                "dKm": round(float(k.loc[kc, "delta_ari_mean"]), 4),
            })
        out[str(int(d))] = hang_theo_d
    return out


def kiem_dinh_wilcoxon(df, cac_d=(2, 4, 16), kc=7):
    """Wilcoxon ghép cặp PAM vs K-Means theo từng seed chung."""
    # Ghép hai kết quả có cùng seed trước khi kiểm định.
    hang = []
    for d in cac_d:
        sub_s = df[(df["dieu_kien"] == "sach") & (df["d"] == d) & (df["kc"] == kc)]
        sub_o = df[(df["dieu_kien"] == "ngoai_lai") & (df["d"] == d) & (df["kc"] == kc)]
        ps = sub_s[sub_s["thuat_toan"] == "pam"].set_index("seed")
        ks = sub_s[sub_s["thuat_toan"] == "kmeans"].set_index("seed")
        po = sub_o[sub_o["thuat_toan"] == "pam"].set_index("seed")
        ko = sub_o[sub_o["thuat_toan"] == "kmeans"].set_index("seed")
        seeds = sorted(set(ps.index) & set(ks.index) & set(po.index) & set(ko.index))
        if not seeds:
            continue

        cap_so = [
            ("ARI_sach_PAM_vs_KMeans", ps.loc[seeds, "ari"].to_numpy(), ks.loc[seeds, "ari"].to_numpy()),
            ("ARI_ngoai_lai_PAM_vs_KMeans", po.loc[seeds, "ari"].to_numpy(), ko.loc[seeds, "ari"].to_numpy()),
            ("Sil_sach_PAM_vs_KMeans", ps.loc[seeds, "sil"].to_numpy(), ks.loc[seeds, "sil"].to_numpy()),
            ("Delta_ARI_PAM_vs_KMeans", po.loc[seeds, "ari"].to_numpy() - ps.loc[seeds, "ari"].to_numpy(), ko.loc[seeds, "ari"].to_numpy() - ks.loc[seeds, "ari"].to_numpy()),
            ("Time_sach_PAM_vs_KMeans", ps.loc[seeds, "thoi_gian_s"].to_numpy(), ks.loc[seeds, "thoi_gian_s"].to_numpy()),
        ]
        for ten, a, b in cap_so:
            # Hai dãy trùng nhau thì không có hiệu nào khác 0 để xếp hạng: coi như không khác biệt (p = 1).
            if np.allclose(a - b, 0.0):
                stat, p_val = 0.0, 1.0
            else:
                res_w = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
                stat, p_val = float(res_w.statistic), float(res_w.pvalue)
            hang.append({
                "phep_so": ten, "d": int(d), "kc": int(kc), "so_cap_seed": len(seeds),
                "trung_binh_pam": float(np.mean(a)), "trung_binh_kmeans": float(np.mean(b)),
                "chenh_lech_tb": float(np.mean(a - b)),
                "wilcoxon_stat": stat, "p_value": p_val, "co_y_nghia_005": bool(p_val < 0.05),
            })
    return pd.DataFrame(hang)


def phan_lop_moc_tren(X, y, seed=HAT_GIONG):
    """Mốc sàn (Dummy lớp phổ biến nhất) và mốc trên có giám sát (Random Forest, CV 5-fold).
    Scaler/PCA nằm trong Pipeline nên chỉ khớp trên phần train của từng fold."""
    # Chia Train/Test trước; scaler và PCA nằm trong Pipeline khi kiểm định chéo.
    X_tr, X_te, y_tr, y_te = chia_phan_tang(X, y, ty_le_test=TY_LE_KIEM_TRA, seed=seed)[:4]
    y_tr_int, ten_lop = ma_hoa_nhan(y_tr)
    lop_map = {ten: i for i, ten in enumerate(ten_lop)}
    y_te_int = np.array([lop_map[str(ten)] for ten in y_te], dtype=np.int64)
    cv = StratifiedKFold(n_splits=CV_SO_PHAN, shuffle=True, random_state=int(seed))

    cau_hinh = [
        ("Dummy_LopPhoBienNhat", 16, Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])),
    ]
    for dim in (16, *RF_CAC_CHIEU_PCA):
        buoc = [("scaler", StandardScaler())]
        ten = "RF_16D_StandardScaler"
        if dim < 16:
            buoc.append(("pca", SklearnPCA(n_components=dim, random_state=int(seed))))
            ten = f"RF_PCA_d{dim}_StandardScaler"
        buoc.append(("clf", RandomForestClassifier(
            n_estimators=RF_SO_CAY, random_state=int(seed), n_jobs=-1,
        )))
        cau_hinh.append((ten, dim, Pipeline(buoc)))

    hang, cm_rf, rf_16d = [], None, None
    for ten, dim, pipe in cau_hinh:
        cv_res = cross_validate(pipe, X_tr, y_tr_int, cv=cv, scoring=("accuracy", "f1_macro"))
        pipe.fit(X_tr, y_tr_int)
        pred = pipe.predict(X_te)
        hang.append({
            "cau_hinh": ten, "so_chieu": dim,
            "test_accuracy": float(accuracy_score(y_te_int, pred)),
            "test_f1_macro": float(f1_score(y_te_int, pred, average="macro", zero_division=0)),
            "test_f1_weighted": float(f1_score(y_te_int, pred, average="weighted", zero_division=0)),
            "test_ari": ari(y_te, pred), "test_nmi": nmi(y_te, pred),
            "cv5_accuracy_mean": float(np.mean(cv_res["test_accuracy"])),
            "cv5_accuracy_std": float(np.std(cv_res["test_accuracy"], ddof=1)),
            "cv5_f1_macro_mean": float(np.mean(cv_res["test_f1_macro"])),
            "cv5_f1_macro_std": float(np.std(cv_res["test_f1_macro"], ddof=1)),
        })
        if ten == "RF_16D_StandardScaler":
            rf_16d = pipe
            ten_cot = [f"Du_doan_{ten_lop_dau}" for ten_lop_dau in ten_lop]
            cm_rf = pd.DataFrame(confusion_matrix(y_te_int, pred), index=ten_lop, columns=ten_cot)

    assert rf_16d is not None and cm_rf is not None
    return pd.DataFrame(hang), cm_rf, rf_16d


def khao_sat_nhom_dac_trung(X_tr, y_tr, seeds, n_mau):
    """So sánh ở k = 7: 12 cột đo trực tiếp, 4 ShapeFactor dẫn xuất và cả 16 cột."""
    nhom = {"12_cot_doc_thang": list(range(12)), "4_he_so_dan_xuat": list(range(12, 16)), "ca_16_cot": list(range(16))}
    hang = []

    for seed in seeds:
        seed = int(seed)
        idx_mau = lay_mau_con(y_tr, n_mau=n_mau, seed=seed)
        X_out, _ = tiem_ngoai_lai(X_tr, ty_le=TY_LE_NGOAI_LAI, he_so=HE_SO_NGOAI_LAI, cot=COT_NGOAI_LAI, seed=seed)
        for ten_dk, X_dk in (("sach", X_tr), ("ngoai_lai", X_out)):
            scaler = khop_chuan_hoa(X_dk)
            Z_dk = ap_chuan_hoa(scaler, X_dk)
            for ten_nhom, cols in nhom.items():
                sp = Z_dk[:, cols]
                D_sub = ma_tran_khoang_cach(sp[idx_mau], co_khoi=1024)
                kq_pam = pam(D_sub, k=7)
                vi_tri_medoid = idx_mau[kq_pam["medoid"]]
                toa_do_medoid = sp[vi_tri_medoid]
                nh_pam = gan_medoid(sp, toa_do_medoid)
                kq_kmeans = kmeans(sp[idx_mau], k=7, n_init=N_INIT_KMEANS, seed=seed)
                nh_km, _ = gan_gan_nhat(sp, kq_kmeans["tam"])
                sil_p, sil_k = silhouette_nhieu_phan_hoach(sp, [nh_pam, nh_km], co_khoi=1024)
                hang.append({
                    "nhom_dac_trung": ten_nhom, "so_cot": len(cols), "dieu_kien": ten_dk, "seed": seed,
                    "ari_pam": ari(y_tr, nh_pam), "sil_pam": sil_p,
                    "ari_kmeans": ari(y_tr, nh_km), "sil_kmeans": sil_k,
                })

    return (
        pd.DataFrame(hang)
        .groupby(["nhom_dac_trung", "so_cot", "dieu_kien"], as_index=False)
        .agg(
            ari_pam_mean=("ari_pam", "mean"), ari_pam_std=("ari_pam", _std_ddof1),
            ari_kmeans_mean=("ari_kmeans", "mean"), ari_kmeans_std=("ari_kmeans", _std_ddof1),
            sil_pam_mean=("sil_pam", "mean"), sil_kmeans_mean=("sil_kmeans", "mean"),
        )
    )


def chay_mo_rong_ward(
    X_tr,
    y_tr,
    cm_rf,
    n_mau_coph=N_MAU_DAY_DU,
    chay_toan_bo_train=True,
    thu_muc_luu=THU_MUC_BANG,
):
    """Hướng B: Ward tự viết trên 7 tâm giống và trên tập Train, cắt k = 2..15, đối chiếu SciPy và RF."""
    scaler = khop_chuan_hoa(X_tr)
    Z_tr = ap_chuan_hoa(scaler, X_tr)
    classes = sorted(str(c) for c in np.unique(y_tr))
    tam_7 = np.vstack([Z_tr[y_tr == ten_lop].mean(axis=0) for ten_lop in classes])
    Z_7 = ward(tam_7)
    coph_7 = cophenetic(tam_7, Z_7)

    # Lịch sử 6 bước gộp của 7 tâm giống.
    names = dict(enumerate(classes))
    hang_7 = []
    for s, row in enumerate(Z_7):
        c1, c2, h, sz = int(row[0]), int(row[1]), float(row[2]), int(row[3])
        names[7 + s] = f"({names[c1]} + {names[c2]})"
        hang_7.append({"buoc": s + 1, "nhanh_1": names[c1], "nhanh_2": names[c2], "chieu_cao_ward": h, "so_giong": sz})
    df_7giong = pd.DataFrame(hang_7)
    df_7giong.to_csv(thu_muc_luu / "mo_rong_ward_7giong.csv", index=False, encoding="utf-8-sig")
    np.save(thu_muc_luu / "mo_rong_ward_Z_7giong.npy", Z_7)

    # Ward trên toàn bộ Train (chế độ --nhanh thì dùng mẫu con), cắt k = 2..15.
    if chay_toan_bo_train:
        X_w, y_w = Z_tr, y_tr
    else:
        idx_w = lay_mau_con(y_tr, n_mau=n_mau_coph, seed=HAT_GIONG)
        X_w, y_w = Z_tr[idx_w], y_tr[idx_w]

    Z_w = ward(X_w)
    df_quet = pd.DataFrame(quet_ward(X_w, y_w, Z=Z_w, k_list=LUOI_KC_WARD, ham_ari=ari))
    df_quet.to_csv(thu_muc_luu / "mo_rong_ward_quet_k.csv", index=False, encoding="utf-8-sig")

    k_tot = int(df_quet.loc[df_quet["ari"].idxmax(), "k"])
    bang_cheo(y_w, cat_cay(Z_w, k_tot)).to_csv(thu_muc_luu / "mo_rong_ward_bang_cheo.csv", encoding="utf-8-sig")
    bang_cheo(y_w, cat_cay(Z_w, 7)).to_csv(thu_muc_luu / "mo_rong_ward_bang_cheo_k7.csv", encoding="utf-8-sig")

    # Cophenetic cần ma trận n x n nên tính trên mẫu phân tầng; đồng thời so chiều cao gộp với SciPy.
    idx_coph = lay_mau_con(y_tr, n_mau=min(n_mau_coph, len(y_tr)), seed=HAT_GIONG)
    Z_coph = ward(Z_tr[idx_coph])
    coph_mau = cophenetic(Z_tr[idx_coph], Z_coph)
    Z_ref_sp = ward_scipy(Z_tr[idx_coph], k=7)["Z"]
    max_lech_scipy = float(np.max(np.abs(Z_coph[:, 2] - Z_ref_sp[:, 2])))

    # Xếp hạng 21 cặp giống theo số hạt Random Forest nhầm lẫn, xem cặp Ward gộp đầu tiên đứng thứ mấy.
    tat_ca_cap = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            a, b = classes[i], classes[j]
            sl = int(cm_rf.loc[a, f"Du_doan_{b}"] + cm_rf.loc[b, f"Du_doan_{a}"])
            tat_ca_cap.append({"cap": [a, b], "so_nham_rf": sl})
    tat_ca_cap.sort(key=lambda r: r["so_nham_rf"], reverse=True)

    c1_0, c2_0 = int(Z_7[0, 0]), int(Z_7[0, 1])
    cap_gan = sorted([classes[c1_0], classes[c2_0]])
    for hang_rf, cap in enumerate(tat_ca_cap, start=1):
        if sorted(cap["cap"]) == cap_gan:
            so_nham = cap["so_nham_rf"]
            break

    tom_tat = {
        "so_hat_ward": int(len(X_w)),
        "k_tot_ari": k_tot,
        "ari_k_tot": float(df_quet.loc[df_quet["k"] == k_tot, "ari"].iloc[0]),
        "sil_k_tot": float(df_quet.loc[df_quet["k"] == k_tot, "silhouette"].iloc[0]),
        "ari_k7": float(df_quet.loc[df_quet["k"] == 7, "ari"].iloc[0]),
        "sil_k7": float(df_quet.loc[df_quet["k"] == 7, "silhouette"].iloc[0]),
        "cophenetic_7giong": float(coph_7),
        "cophenetic_mau": float(coph_mau),
        "n_mau_cophenetic": int(len(idx_coph)),
        "max_lech_scipy": max_lech_scipy,
        "cap_gan_nhat_ward": cap_gan,
        "chieu_cao_gop_dau_7giong": float(Z_7[0, 2]),
        "so_nham_rf_cap_gan_nhat": int(so_nham),
        "hang_nham_rf_trong_21_cap": int(hang_rf),
        "top5_cap_nham_rf": tat_ca_cap[:5],
        "thu_tu_giong": classes,
    }
    with open(thu_muc_luu / "mo_rong_ward_kiem_chung.json", "w", encoding="utf-8") as f:
        json.dump(tom_tat, f, ensure_ascii=False, indent=2)
    return {"quet_k": df_quet, "giong7": df_7giong, "tom_tat": tom_tat}


def _nguong_p99(space, tam):
    """Phân vị 99 của khoảng cách tới tâm trong từng cụm, dùng để cảnh báo ngoại lai trên app."""
    nhan, d_min = gan_gan_nhat(space, tam)
    nguong = []
    for c in range(len(tam)):
        khoang_cach_cum = d_min[nhan == c]
        if len(khoang_cach_cum) == 0:
            nguong.append(0.0)
        else:
            nguong.append(float(np.percentile(khoang_cach_cum, 99)))
    return np.array(nguong)


def luu_mo_hinh(X_tr, y_tr, seed=HAT_GIONG, n_mau=N_MAU_DAY_DU, rf_16d=None, thu_muc_mo_hinh=THU_MUC_MO_HINH):
    """Lưu scaler, PCA, PAM/K-Means k = 7 (d = 4, 7, 16) và RF vào `app/models/` cho web offline."""
    thu_muc_mo_hinh.mkdir(parents=True, exist_ok=True)
    scaler = khop_chuan_hoa(X_tr)
    Z_tr = ap_chuan_hoa(scaler, X_tr)
    pca_mh = khop_pca(Z_tr)
    idx_mau = lay_mau_con(y_tr, n_mau=n_mau, seed=seed)

    joblib.dump(scaler, thu_muc_mo_hinh / "scaler.joblib")
    joblib.dump(pca_mh, thu_muc_mo_hinh / "pca_svd.joblib")

    pam_dict, km_dict = {}, {}
    for d in CAC_CHIEU_LUU_MO_HINH:
        sp = Z_tr if d == 16 else chieu(pca_mh, Z_tr, d)
        D_mau = ma_tran_khoang_cach(sp[idx_mau], co_khoi=1024)
        res_p = pam(D_mau, k=7)
        med_g = idx_mau[res_p["medoid"]]
        pam_dict[f"d{d}"] = {
            "medoid_idx_train": med_g, "medoid_toa_do": sp[med_g],
            "chi_phi": float(res_p["chi_phi"]), "lich_su_chi_phi": res_p["lich_su_chi_phi"],
            "p99_dist": _nguong_p99(sp, sp[med_g]),
        }
        res_k = kmeans(sp, k=7, n_init=N_INIT_KMEANS, max_iter=KMEANS_MAX_ITER, tol=KMEANS_TOL, seed=seed)
        km_dict[f"d{d}"] = {"tam": res_k["tam"], "sse": float(res_k["sse"]), "p99_dist": _nguong_p99(sp, res_k["tam"])}

    joblib.dump(pam_dict, thu_muc_mo_hinh / "pam_k7.joblib")
    joblib.dump(km_dict, thu_muc_mo_hinh / "kmeans_k7.joblib")

    res_raw = kmeans(X_tr, k=7, n_init=N_INIT_KMEANS, max_iter=KMEANS_MAX_ITER, tol=KMEANS_TOL, seed=seed)
    joblib.dump({"tam": res_raw["tam"], "sse": float(res_raw["sse"]), "p99_dist": _nguong_p99(X_tr, res_raw["tam"])}, thu_muc_mo_hinh / "kmeans_raw_k7.joblib")

    if rf_16d is not None:
        joblib.dump(rf_16d, thu_muc_mo_hinh / "rf_moc_tren.joblib")


def _don_dep_file_cu(thu_muc_luu):
    """Xóa tệp của hướng A (Mahalanobis, đã bỏ) và thư mục checkpoint cũ nếu còn sót."""
    for p in thu_muc_luu.glob("mo_rong_mahalanobis_*.csv"):
        p.unlink(missing_ok=True)
    shutil.rmtree(thu_muc_luu / "checkpoints", ignore_errors=True)
    p_hinh_cu = ROOT_DIR / "results" / "hinh" / "hinh_14_mo_rong_mahalanobis.png"
    p_hinh_cu.unlink(missing_ok=True)


def main(nhanh=False, workers=1):
    """Chạy toàn bộ: đo RAM, quét PAM/K-Means, tổng hợp, Wilcoxon, RF, Ward, lưu mô hình."""
    t0 = time.perf_counter()
    THU_MUC_BANG.mkdir(parents=True, exist_ok=True)
    _don_dep_file_cu(THU_MUC_BANG)
    warnings.filterwarnings("ignore", category=UserWarning)

    if nhanh:
        seeds = SEEDS_NHANH
        n_mau = N_MAU_NHANH
        luoi_kc = LUOI_KC_NHANH
        cap_bo_sung = None
        co_mau_bo_nho = CO_MAU_DO_BO_NHO_NHANH
        ten_che_do = "NHANH"
    else:
        seeds = SEEDS_DAY_DU
        n_mau = N_MAU_DAY_DU
        luoi_kc = LUOI_KC_TNB
        # Ngoài lưới chính, quét thêm mọi d = 2..16 ở k = 7.
        cap_bo_sung = [(d, 7) for d in LUOI_D_TNA]
        co_mau_bo_nho = CO_MAU_DO_BO_NHO
        ten_che_do = "ĐẦY ĐỦ 10 SEEDS"

    _, X_df, y_s = doc_va_kiem_ke(in_log=False)
    X_all, y_all = X_df.to_numpy(dtype=np.float64), y_s.to_numpy(dtype=str)
    X_tr, _, y_tr, _, _, _ = chia_phan_tang(X_all, y_all, ty_le_test=TY_LE_KIEM_TRA, seed=HAT_GIONG)

    print(f"\n=== CHẠY THỰC NGHIỆM DA-14 ({ten_che_do}, workers={workers}) ===")
    do_bo_nho(cac_n=co_mau_bo_nho, duong_dan_luu=THU_MUC_BANG / "bo_nho_ma_tran.csv")

    # Ghi lại hạt nào bị tiêm và hệ số nhân của từng seed để tái lập được.
    tiem_log = {}
    for seed in seeds:
        _, info = tiem_ngoai_lai(
            X_tr, ty_le=TY_LE_NGOAI_LAI, he_so=HE_SO_NGOAI_LAI,
            cot=COT_NGOAI_LAI, seed=seed,
        )
        tiem_log[str(seed)] = {
            "seed": int(seed), "cot": COT_NGOAI_LAI, "so_hat_tiem": len(info["idx"]),
            "idx": list(info["idx"]), "he_so": [round(float(h), 4) for h in info["he_so"]],
        }
    with open(THU_MUC_BANG / "tiem_ngoai_lai_seed.json", "w", encoding="utf-8") as f:
        json.dump(tiem_log, f, ensure_ascii=False, indent=2)

    df_tho = quet(
        X_tr, y_tr, luoi_d=LUOI_D_TNB, luoi_kc=luoi_kc, seeds=seeds,
        ngoai_lai=(False, True), n_mau=n_mau,
        cap_dk_bo_sung=cap_bo_sung, workers=workers,
    )
    df_sach, df_out, df_ts = tong_hop(df_tho)
    df_tho.to_csv(THU_MUC_BANG / "ket_qua_tho.csv", index=False, encoding="utf-8-sig")
    df_sach.to_csv(THU_MUC_BANG / "bang_chinh_sach.csv", index=False, encoding="utf-8-sig")
    df_out.to_csv(THU_MUC_BANG / "bang_phu_ngoai_lai.csv", index=False, encoding="utf-8-sig")
    df_ts.to_csv(THU_MUC_BANG / "bang_truoc_sau.csv", index=False, encoding="utf-8-sig")
    with open(THU_MUC_BANG / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(xuat_benchmark_table(df_ts), f, ensure_ascii=False, indent=2)

    df_wil = kiem_dinh_wilcoxon(df_tho, cac_d=LUOI_D_TNB, kc=7)
    df_wil.to_csv(THU_MUC_BANG / "kiem_dinh_wilcoxon.csv", index=False, encoding="utf-8-sig")

    # Bảng chéo cụm x giống ở k = 7 (PCA d = 4) và k = 2 (16D, k Silhouette chọn).
    du_lieu_0 = _chuan_bi_khong_gian(X_tr, y_tr, n_mau=n_mau, seed=HAT_GIONG, co_ngoai_lai=False)
    for d, k, ten_file in [(4, 7, "bang_cheo_k7.csv"), (16, 2, "bang_cheo_k_sil.csv")]:
        ket_qua = chay_mot(
            du_lieu_0, d=d, kc=k, seed=HAT_GIONG,
            thuat_toan="pam", tinh_sil=False,
        )
        bang = bang_cheo(y_tr, ket_qua["nhan_toan_bo"])
        bang.to_csv(THU_MUC_BANG / ten_file, encoding="utf-8-sig")

    df_rf, cm_rf, rf_16d = phan_lop_moc_tren(X_all, y_all, seed=HAT_GIONG)
    df_rf.to_csv(THU_MUC_BANG / "phan_lop_moc_tren.csv", index=False, encoding="utf-8-sig")
    cm_rf.to_csv(THU_MUC_BANG / "ma_tran_nham_lan_rf.csv", encoding="utf-8-sig")

    df_nhom = khao_sat_nhom_dac_trung(X_tr, y_tr, seeds=seeds, n_mau=n_mau)
    df_nhom.to_csv(THU_MUC_BANG / "khao_sat_nhom_dac_trung.csv", index=False, encoding="utf-8-sig")

    mo_rong_ward = chay_mo_rong_ward(X_tr, y_tr, cm_rf=cm_rf, n_mau_coph=n_mau, chay_toan_bo_train=not nhanh, thu_muc_luu=THU_MUC_BANG)
    luu_mo_hinh(X_tr, y_tr, seed=HAT_GIONG, n_mau=n_mau, rf_16d=rf_16d)

    print(f"[OK] Hoàn tất thực nghiệm trong {time.perf_counter() - t0:.1f}s -> {THU_MUC_BANG}")
    return {
        "tho": df_tho, "truoc_sau": df_ts, "wilcoxon": df_wil,
        "rf": df_rf, "nhom": df_nhom, "ward": mo_rong_ward,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy pipeline thực nghiệm DA-14")
    parser.add_argument("--nhanh", action="store_true", help="Chạy nhanh 2 seeds (n=600) để kiểm thử")
    parser.add_argument("--tat-ca", action="store_true", help="Chạy đầy đủ 10 seeds + Ward toàn bộ tập Train")
    parser.add_argument("--workers", type=int, default=1, choices=[1], help="Chạy tuần tự từng seed")
    args = parser.parse_args()
    la_nhanh = args.nhanh and not args.tat_ca
    main(nhanh=la_nhanh, workers=args.workers)
