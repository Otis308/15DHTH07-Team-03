from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.cluster.hierarchy import cophenet as scipy_cophenet
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.nap import doc_va_kiem_ke
from data.tien_xu_ly import (
    ap_chuan_hoa,
    chia_phan_tang,
    chuan_bi,
    khop_chuan_hoa,
    lay_mau_con,
    ma_hoa_nhan,
    tiem_ngoai_lai,
)
from experiments.chay import (
    ari,
    bang_cheo,
    kiem_dinh_wilcoxon,
    nmi,
    phan_lop_moc_tren,
    quet,
    tong_hop,
    xuat_benchmark_table,
)
from models.doi_chieu import ward_scipy
from models.giam_chieu import chieu, dung_nguoc, k_giu, khop_pca, phuong_sai_tich_luy
from models.khoang_cach import (
    euclid_theo_khoi,
    gan_gan_nhat,
    ma_tran_khoang_cach,
    silhouette_nhieu_phan_hoach,
    silhouette_theo_khoi,
)
from models.kmeans import kmeans, kmeanspp
from models.pam import build, chi_phi, clara, gan_medoid, pam, swap, swap_tho
from models.phan_cap import cat_cay, cophenetic, quet_ward, ward


@pytest.fixture(scope="module")
def dry_bean_data():
    arff_path = ROOT_DIR / "data" / "raw" / "DryBeanDataset" / "Dry_Bean_Dataset.arff"
    _, X, y = doc_va_kiem_ke(arff_path, in_log=False)
    return X.to_numpy(dtype=np.float64), y.to_numpy(dtype=str)


@pytest.fixture(scope="module")
def dry_bean_split(dry_bean_data):
    X, y = dry_bean_data
    return X, y, chuan_bi(X, y, seed=20262027, chuan_hoa=True)


def _ty_le_trung_hoan_vi(y_a: np.ndarray, y_b: np.ndarray) -> float:
    """Tỉ lệ điểm cùng cụm sau khi ghép nhãn hai phân hoạch tốt nhất (nhãn cụm có thể hoán vị)."""
    ua, ia = np.unique(y_a, return_inverse=True)
    ub, ib = np.unique(y_b, return_inverse=True)
    m = max(len(ua), len(ub))
    cost = np.zeros((m, m), dtype=np.int64)
    np.add.at(cost, (ia, ib), 1)
    r_ind, c_ind = linear_sum_assignment(-cost)
    return float(cost[r_ind, c_ind].sum()) / float(len(y_a))


# Tiền xử lý và chống rò rỉ dữ liệu

def test_chia_phan_tang_khong_ro_ri_va_ty_le_lop(dry_bean_split):
    X, y, res = dry_bean_split
    X_tr, X_te = res["X_tr"], res["X_te"]
    y_tr, y_te = res["y_tr"], res["y_te"]
    idx_tr, idx_te = res["idx_tr"], res["idx_te"]
    scaler, Z_tr = res["scaler"], res["Z_tr"]

    assert len(X_tr) == 10888 and len(X_te) == 2723
    assert len(X_tr) + len(X_te) == len(X) == 13611
    assert len(np.intersect1d(idx_tr, idx_te)) == 0
    assert np.array_equal(np.sort(np.concatenate([idx_tr, idx_te])), np.arange(len(X)))

    classes, counts_all = np.unique(y, return_counts=True)
    for cls, p_orig in zip(classes, counts_all / len(y)):
        assert abs(np.mean(y_tr == cls) - p_orig) < 0.002
        assert abs(np.mean(y_te == cls) - p_orig) < 0.002

    assert np.allclose(scaler.mean_, X_tr.mean(axis=0), atol=1e-12)
    assert not np.allclose(scaler.mean_, X.mean(axis=0))
    assert np.allclose(Z_tr.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(Z_tr.std(axis=0, ddof=0), 1.0, atol=1e-12)


def test_chong_ro_ri_khi_bien_doi_tap_test(dry_bean_data):
    X, y = dry_bean_data
    X_tr, _, _, _, _, idx_te = chia_phan_tang(X, y, ty_le_test=0.2, seed=20262027)
    scaler_goc = khop_chuan_hoa(X_tr)

    X_mod = X.copy()
    X_mod[idx_te] = X_mod[idx_te] * 1000.0
    res_mod = chuan_bi(X_mod, y, seed=20262027, chuan_hoa=True)

    assert np.array_equal(scaler_goc.mean_, res_mod["scaler"].mean_)
    assert np.array_equal(scaler_goc.scale_, res_mod["scaler"].scale_)
    assert np.allclose(ap_chuan_hoa(scaler_goc, X_tr), res_mod["Z_tr"], atol=1e-12)

    # PCA khớp trên Train cũng không đổi dù tập Test bị nhân 1000 lần.
    pca_goc = khop_pca(ap_chuan_hoa(scaler_goc, X_tr))
    pca_mod = khop_pca(res_mod["Z_tr"])
    assert np.allclose(pca_goc["mean"], pca_mod["mean"], atol=1e-12)
    assert np.allclose(pca_goc["Vt"], pca_mod["Vt"], atol=1e-10)
    assert np.allclose(pca_goc["phuong_sai"], pca_mod["phuong_sai"], atol=1e-10)

    res_raw = chuan_bi(X, y, seed=20262027, chuan_hoa=False)
    assert res_raw["scaler"] is None
    assert np.array_equal(res_raw["Z_tr"], res_raw["X_tr"])
    assert np.array_equal(res_raw["Z_te"], res_raw["X_te"])


def test_lay_mau_con_phan_tang(dry_bean_split):
    _, _, split = dry_bean_split
    y_tr = split["y_tr"]

    idx_1 = lay_mau_con(y_tr, n_mau=3000, seed=101)
    idx_1_repeat = lay_mau_con(y_tr, n_mau=3000, seed=101)
    idx_2 = lay_mau_con(y_tr, n_mau=3000, seed=102)

    assert len(idx_1) == 3000 and len(np.unique(idx_1)) == 3000
    assert np.array_equal(idx_1, idx_1_repeat)
    assert not np.array_equal(idx_1, idx_2)

    classes, counts_tr = np.unique(y_tr, return_counts=True)
    y_sub = y_tr[idx_1]
    for cls, c_tr in zip(classes, counts_tr):
        assert abs(float(np.sum(y_sub == cls)) - 3000.0 * (c_tr / len(y_tr))) <= 1.0


def test_tiem_ngoai_lai_khong_sua_tai_cho(dry_bean_split):
    _, _, split = dry_bean_split
    X_tr = split["X_tr"]
    X_tr_backup = X_tr.copy()

    X_out, info = tiem_ngoai_lai(X_tr, ty_le=0.01, he_so=(8, 12), cot="Area", seed=42)
    X_out_repeat, info_repeat = tiem_ngoai_lai(X_tr, ty_le=0.01, he_so=(8, 12), cot="Area", seed=42)

    assert np.array_equal(X_tr, X_tr_backup)
    assert np.array_equal(info["idx"], info_repeat["idx"])
    assert np.allclose(info["he_so"], info_repeat["he_so"])
    assert np.array_equal(X_out, X_out_repeat)

    n = len(X_tr)
    idx = info["idx"]
    assert len(idx) == int(round(0.01 * n))

    mask_clean = np.ones(n, dtype=bool)
    mask_clean[idx] = False
    assert np.array_equal(X_out[mask_clean], X_tr[mask_clean])
    assert np.array_equal(X_out[:, 1:], X_tr[:, 1:])

    ratios = X_out[idx, 0] / X_tr[idx, 0]
    assert np.all((ratios >= 8.0) & (ratios <= 12.0))


def test_ma_hoa_nhan(dry_bean_data):
    _, y = dry_bean_data
    y_int, ten_lop = ma_hoa_nhan(y)
    assert len(ten_lop) == 7 and y_int.min() == 0 and y_int.max() == 6
    for i, name in enumerate(ten_lop):
        assert np.all(y[y_int == i] == name)


# Khoảng cách, Silhouette và bộ nhớ

def test_ma_tran_khoang_cach_khop_cdist_ngau_nhien():
    X = np.random.default_rng(123).normal(size=(300, 16))
    D = ma_tran_khoang_cach(X, co_khoi=64)
    D_ref = cdist(X, X, metric="euclidean")

    assert D.dtype == np.float64
    assert np.allclose(D, D_ref, atol=1e-8, rtol=1e-12)
    assert np.array_equal(D, D.T) and np.all(np.diag(D) == 0.0)


def test_khoi_lon_gioi_han_bo_nho_va_khop_cdist():
    X = np.random.default_rng(275).normal(size=(2101, 5)) + 1_000_000
    tham_chieu = cdist(X[:64], X)
    for binh_phuong in (False, True):
        i0, i1, khoi = next(euclid_theo_khoi(X, co_khoi=1024, binh_phuong=binh_phuong))
        assert i0 == 0 and i1 >= 64
        assert khoi.size <= 2_000_000
        can_so = tham_chieu ** 2 if binh_phuong else tham_chieu
        assert np.allclose(khoi[:64], can_so, atol=1e-7)


def test_ma_tran_khoang_cach_500_hat_that(dry_bean_data):
    X_all, _ = dry_bean_data
    idx = np.random.default_rng(20262027).choice(len(X_all), size=500, replace=False)
    X_raw = X_all[idx]
    X_std = StandardScaler().fit_transform(X_raw)

    for X_sub in (X_std, X_raw):
        D = ma_tran_khoang_cach(X_sub, co_khoi=128)
        D_ref = cdist(X_sub, X_sub, metric="euclidean")
        assert np.allclose(D, D_ref, atol=1e-8, rtol=1e-12)
        assert np.all(np.diag(D) == 0.0)


@pytest.mark.parametrize("co_khoi", [1, 7, 128, 150])
def test_doc_lap_voi_kich_thuoc_khoi_va_bat_dang_thuc_tam_giac(co_khoi):
    rng = np.random.default_rng(99)
    X = rng.normal(size=(150, 8))
    D = ma_tran_khoang_cach(X, co_khoi=co_khoi)
    assert np.allclose(D, cdist(X, X, metric="euclidean"), atol=1e-10)

    triples = rng.integers(0, len(X), size=(500, 3))
    i, j, k = triples[:, 0], triples[:, 1], triples[:, 2]
    assert np.all(D[i, k] <= D[i, j] + D[j, k] + 1e-12)


def test_gan_gan_nhat_khop_cdist():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(215, 6))
    tam = rng.normal(size=(5, 6))

    nhan, d_min = gan_gan_nhat(X, tam, co_khoi=32)
    D_ref = cdist(X, tam, metric="euclidean")
    assert np.array_equal(nhan, np.argmin(D_ref, axis=1))
    assert np.allclose(d_min, np.min(D_ref, axis=1), atol=1e-10)


def test_silhouette_theo_khoi_khop_sklearn_va_cum_1_diem():
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=0.0, scale=0.4, size=(35, 5)),
        rng.normal(loc=4.0, scale=0.4, size=(35, 5)),
        np.array([[10.0, 10.0, 10.0, 10.0, 10.0]]),
    ])
    nhan = np.array([0] * 35 + [1] * 35 + [2])

    s_i, s_tb = silhouette_theo_khoi(X, nhan, co_khoi=16)
    assert s_i[-1] == 0.0
    assert np.isclose(s_tb, silhouette_score(X, nhan, metric="euclidean"), atol=1e-9)
    assert silhouette_theo_khoi(X, np.zeros(len(X), dtype=int), co_khoi=32)[1] == 0.0

    ds_nhan = [nhan, rng.integers(0, 4, size=len(X)), np.zeros(len(X), dtype=int)]
    batch_s = silhouette_nhieu_phan_hoach(X, ds_nhan, co_khoi=16)
    for s_b, nh in zip(batch_s, ds_nhan):
        assert np.isclose(s_b, silhouette_theo_khoi(X, nh, co_khoi=16)[1], atol=1e-12)


def test_sanity_bo_nho_13611():
    assert np.isclose((13611 ** 2 * 8) / 1e9, 1.48, atol=0.01)


# PAM (BUILD + SWAp

def test_vi_du_tay_6_hat_k2():
    X = np.array(
        [
            [-3.2, -0.1, 0.1],
            [-3.0, 0.0, 0.0],
            [-2.8, 0.1, -0.1],
            [2.8, -0.1, -0.1],
            [3.0, 0.0, 0.0],
            [3.2, 0.3, 0.1],
        ],
        dtype=np.float64,
    )
    D = ma_tran_khoang_cach(X, co_khoi=6)
    assert D.shape == (6, 6)

    med_build = build(D, k=2)
    cost_build = chi_phi(D, med_build)
    assert len(med_build) == 2

    res_pam = pam(D, k=2)
    assert set(res_pam["medoid"]) == {1, 4}
    assert res_pam["chi_phi"] <= cost_build + 1e-12
    thu_tu_choi = [0 if m == 1 else m for m in res_pam["medoid"]]
    assert chi_phi(D, thu_tu_choi) > res_pam["chi_phi"] + 1e-12

    nhan_pam = res_pam["nhan"]
    tam_km = np.vstack([X[nhan_pam == c].mean(axis=0) for c in range(2)])
    chi_phi_tuyen_tinh_km = float(sum(np.linalg.norm(X[i] - tam_km[nhan_pam[i]]) for i in range(6)))
    sse_km = float(sum(np.sum((X[i] - tam_km[nhan_pam[i]]) ** 2) for i in range(6)))
    sse_pam = float(sum(np.sum((X[i] - X[res_pam["medoid"][nhan_pam[i]]]) ** 2) for i in range(6)))
    assert res_pam["chi_phi"] <= chi_phi_tuyen_tinh_km + 1e-12
    assert sse_km <= sse_pam + 1e-12

    X_out = X.copy()
    X_out[5, 1] *= 10.0
    res_pam_out = pam(ma_tran_khoang_cach(X_out, co_khoi=6), k=2)
    res_km_out = kmeans(X_out, k=2, init=tam_km)

    med_sach_sorted = sorted(res_pam["medoid"])
    med_out_sorted = sorted(res_pam_out["medoid"])
    assert med_out_sorted == med_sach_sorted == [1, 4]

    tam_sach_sorted = tam_km[np.argsort(tam_km[:, 0])]
    tam_out_sorted = res_km_out["tam"][np.argsort(res_km_out["tam"][:, 0])]
    assert float(np.max(np.linalg.norm(tam_out_sorted - tam_sach_sorted, axis=1))) > 0.8
    assert float(np.max(np.linalg.norm(X[med_out_sorted] - X[med_sach_sorted], axis=1))) == 0.0


def test_swap_khop_ban_tinh_truc_tiep_20_bo():
    rng = np.random.default_rng(2026)
    for lan in range(20):
        D = ma_tran_khoang_cach(rng.normal(size=(60, 6)), co_khoi=32)
        init_m = build(D, [2, 4, 7][lan % 3])
        m_fast, c_fast, hist_fast = swap(D, init_m)
        m_tho, c_tho, hist_tho = swap_tho(D, init_m)
        assert m_fast == m_tho
        assert np.isclose(c_fast, c_tho, atol=1e-12)
        assert np.allclose(hist_fast, hist_tho, atol=1e-12)


def test_lich_su_chi_phi_giam_nghiem_ngat_va_rang_buoc_cum():
    D = ma_tran_khoang_cach(np.random.default_rng(77).normal(size=(120, 8)), co_khoi=64)
    c_build = chi_phi(D, build(D, k=5))
    res = pam(D, k=5)

    assert c_build >= res["chi_phi"] - 1e-12
    assert np.all(np.diff(res["lich_su_chi_phi"]) < 0.0)
    assert res["lich_su_chi_phi"][-1] == pytest.approx(res["chi_phi"], abs=1e-12)

    for c_idx, m_idx in enumerate(res["medoid"]):
        assert res["nhan"][m_idx] == c_idx

    res2 = pam(D, k=5)
    assert res["medoid"] == res2["medoid"] and np.array_equal(res["nhan"], res2["nhan"])


def test_vet_can_c_12_3():
    rng = np.random.default_rng(11)
    D_rand = ma_tran_khoang_cach(rng.normal(size=(12, 4)))
    res_rand = pam(D_rand, k=3)
    opt_rand = min(chi_phi(D_rand, list(c)) for c in combinations(range(12), 3))
    assert res_rand["chi_phi"] >= opt_rand - 1e-12

    X_sep = np.vstack([
        rng.normal(loc=0.0, scale=0.1, size=(4, 3)),
        rng.normal(loc=10.0, scale=0.1, size=(4, 3)),
        rng.normal(loc=-10.0, scale=0.1, size=(4, 3)),
    ])
    D_sep = ma_tran_khoang_cach(X_sep)
    opt_sep = min(chi_phi(D_sep, list(c)) for c in combinations(range(12), 3))
    assert np.isclose(pam(D_sep, k=3)["chi_phi"], opt_sep, atol=1e-10)


def test_pam_khop_thu_vien_kmedoids_1000_hat(dry_bean_split):
    kmedoids = pytest.importorskip("kmedoids")
    _, _, split = dry_bean_split
    idx_sub = lay_mau_con(split["y_tr"], n_mau=1000, seed=20262027)
    X_sub = split["Z_tr"][idx_sub]

    D = ma_tran_khoang_cach(X_sub, co_khoi=512)
    res_ours = pam(D, k=7)
    res_lib = kmedoids.pam(D, 7, max_iter=500, init="build")

    assert abs(res_ours["chi_phi"] - float(res_lib.loss)) <= 1e-6
    assert _ty_le_trung_hoan_vi(res_ours["nhan"], np.asarray(res_lib.labels)) >= 0.95

    nhan_gan = gan_medoid(X_sub, X_sub[res_ours["medoid"]])
    assert _ty_le_trung_hoan_vi(res_ours["nhan"], nhan_gan) >= 0.999


def test_clara_chay_duoc_va_giam_chi_phi():
    rng = np.random.default_rng(2026)
    X = np.vstack([
        rng.normal(loc=-4.0, scale=0.5, size=(80, 4)),
        rng.normal(loc=0.0, scale=0.5, size=(80, 4)),
        rng.normal(loc=4.0, scale=0.5, size=(80, 4)),
    ])
    res_1 = clara(X, k=3, n_mau=60, so_lan=1, seed=2026)
    res_5 = clara(X, k=3, n_mau=60, so_lan=5, seed=2026)

    assert len(res_5["medoid"]) == 3 and len(res_5["nhan"]) == len(X)
    assert len(set(res_5["medoid"])) == 3
    assert res_5["chi_phi"] <= res_1["chi_phi"] + 1e-12


# PCA qua SVD, K-Means++ và độ đo ARI/NMI

def test_pca_khop_sklearn_va_dung_nguoc(dry_bean_split):
    _, _, split = dry_bean_split
    Z_tr, Z_te = split["Z_tr"], split["Z_te"]

    mh = khop_pca(Z_tr)
    sk = SklearnPCA(n_components=16).fit(Z_tr)

    for i in range(16):
        assert np.isclose(abs(float(mh["Vt"][i] @ sk.components_[i])), 1.0, atol=1e-8)

    assert np.allclose(mh["phuong_sai"], sk.explained_variance_, atol=1e-8)
    assert np.allclose(mh["ty_le"], sk.explained_variance_ratio_, atol=1e-8)
    assert np.isclose(float(np.sum(mh["ty_le"])), 1.0, atol=1e-12)

    P_minh = chieu(mh, Z_te, 16)
    assert np.allclose(np.abs(P_minh), np.abs(sk.transform(Z_te)), atol=1e-7)

    cov = np.cov(chieu(mh, Z_tr, 16), rowvar=False)
    assert np.allclose(cov - np.diag(np.diag(cov)), 0.0, atol=1e-8)
    assert np.allclose(dung_nguoc(mh, P_minh, 16), Z_te, atol=1e-8)

    mse_list = [float(np.mean((Z_te - dung_nguoc(mh, chieu(mh, Z_te, d), d)) ** 2)) for d in range(1, 17)]
    assert np.all(np.diff(mse_list) <= 1e-12)

    assert len(phuong_sai_tich_luy(mh)) == 16
    assert k_giu(mh, 0.80) == 2 and k_giu(mh, 0.90) == 4
    assert k_giu(mh, 0.95) == 4 and k_giu(mh, 0.99) == 7


def test_kmeans_khop_sklearn_cung_init(dry_bean_split):
    _, _, split = dry_bean_split
    Z_tr, y_tr = split["Z_tr"], split["y_tr"]
    X_sub = Z_tr[lay_mau_con(y_tr, n_mau=1500, seed=7)]
    tam_0 = X_sub[np.random.default_rng(123).choice(len(X_sub), size=7, replace=False)].copy()

    res_minh = kmeans(X_sub, k=7, max_iter=300, tol=1e-4, init=tam_0)
    sk = SklearnKMeans(n_clusters=7, init=tam_0, n_init=1, max_iter=300, tol=1e-4, algorithm="lloyd").fit(X_sub)

    assert _ty_le_trung_hoan_vi(res_minh["nhan"], sk.labels_) >= 0.99
    assert np.all(np.diff(res_minh["lich_su_sse"]) <= 1e-10)


def test_kmeans_tinh_chat_co_ban_va_cum_rong():
    X_blob, y_blob = make_blobs(n_samples=180, centers=3, cluster_std=0.35, random_state=42)
    assert np.isclose(ari(y_blob, kmeans(X_blob, k=3, n_init=5, seed=42)["nhan"]), 1.0, atol=1e-12)
    assert np.allclose(kmeans(X_blob, k=1, n_init=1, seed=0)["tam"][0], X_blob.mean(axis=0), atol=1e-10)

    res_a = kmeans(X_blob, k=3, n_init=5, seed=99)
    res_b = kmeans(X_blob, k=3, n_init=5, seed=99)
    assert np.array_equal(res_a["nhan"], res_b["nhan"])

    init_rong = np.vstack([X_blob[:2], np.array([[1000.0, 1000.0]])])
    res_rong = kmeans(X_blob, k=3, init=init_rong)
    assert not np.isnan(res_rong["tam"]).any() and not np.isnan(res_rong["sse"])


def test_kmeanspp_phan_phoi_xac_suat_d2():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 4.0], [8.0, 0.0]])
    n = len(X)
    p_ly_thuyet = np.zeros(n, dtype=np.float64)
    for i in range(n):
        d2 = np.sum((X - X[i]) ** 2, axis=1)
        p_ly_thuyet += (1.0 / n) * (d2 / d2.sum())

    rng = np.random.default_rng(2026)
    dem = np.zeros(n, dtype=np.int64)
    for _ in range(20000):
        tam = kmeanspp(X, k=2, rng=rng)
        dem[int(np.argmin(np.sum((X - tam[1]) ** 2, axis=1)))] += 1

    assert np.all(np.abs(dem / 20000 - p_ly_thuyet) <= 0.02)


def test_kmeans_chuan_hoa_vuot_troi_chua_chuan_hoa(dry_bean_split):
    _, _, split = dry_bean_split
    Z_tr, X_tr, y_tr = split["Z_tr"], split["X_tr"], split["y_tr"]
    idx_sub = lay_mau_con(y_tr, n_mau=3000, seed=20262027)

    ari_std = ari(y_tr[idx_sub], kmeans(Z_tr[idx_sub], k=7, n_init=10, seed=20262027)["nhan"])
    ari_raw = ari(y_tr[idx_sub], kmeans(X_tr[idx_sub], k=7, n_init=10, seed=20262027)["nhan"])
    assert ari_std > ari_raw + 0.15


def test_ari_nmi_bang_cheo_khop_sklearn(dry_bean_split):
    _, _, split = dry_bean_split
    y_tr = split["y_tr"]
    rng = np.random.default_rng(55)
    nhan = rng.integers(0, 7, size=len(y_tr))
    nhan_perm = rng.permutation(7)[nhan]

    ari_minh = ari(y_tr, nhan)
    assert np.isclose(ari_minh, adjusted_rand_score(y_tr, nhan), atol=1e-10)
    assert np.isclose(ari_minh, ari(y_tr, nhan_perm), atol=1e-12)
    assert abs(ari_minh) < 0.01
    assert np.isclose(nmi(y_tr, nhan), normalized_mutual_info_score(y_tr, nhan, average_method="arithmetic"), atol=1e-10)
    assert ari(y_tr, np.zeros(len(y_tr), dtype=int)) == 0.0 and ari(y_tr, y_tr) == 1.0

    bc = bang_cheo(y_tr, nhan)
    assert int(bc.values.sum()) == len(y_tr)
    for cls in bc.index:
        assert int(bc.loc[cls].sum()) == int(np.sum(y_tr == cls))
    for c_idx in range(7):
        assert int(bc[f"Cum_{c_idx}"].sum()) == int(np.sum(nhan == c_idx))


# Hướng mở rộng B: Ward và dendrogram

def test_ward_tu_viet_khop_scipy_va_tinh_chat_cay():
    rng = np.random.default_rng(2026)
    X_blob, y_blob = make_blobs(n_samples=90, n_features=6, centers=3, cluster_std=0.45, random_state=42)

    Z_minh = ward(X_blob)
    sp = ward_scipy(X_blob, k=3)
    Z_sp = sp["Z"]

    assert Z_minh.shape == (89, 4)
    assert np.allclose(Z_minh[:, 2], Z_sp[:, 2], atol=1e-9)
    assert np.all(np.diff(Z_minh[:, 2]) >= -1e-12)
    assert np.isclose(cophenetic(X_blob, Z_minh), float(scipy_cophenet(Z_sp, pdist(X_blob))[0]), atol=1e-9)
    assert np.isclose(ari(y_blob, cat_cay(Z_minh, 3)), 1.0, atol=1e-12)

    X_nho = rng.normal(size=(40, 4))
    Z_nho = ward(X_nho)
    sp_nho = ward_scipy(X_nho, k=4)
    assert ari(cat_cay(Z_nho, 4), sp_nho["nhan"]) == 1.0


def test_quet_ward_tren_dry_bean_va_7_tam_giong(dry_bean_split):
    _, _, split = dry_bean_split
    Z_tr, y_tr = split["Z_tr"], split["y_tr"]
    idx = lay_mau_con(y_tr, n_mau=350, seed=20262027)

    Z_sub = ward(Z_tr[idx])
    kq = quet_ward(Z_tr[idx], y_tr[idx], Z=Z_sub, k_list=range(2, 16), ham_ari=ari)
    assert len(kq) == 14 and all(0.0 <= r["ari"] <= 1.0 for r in kq)
    ari_k7 = next(r["ari"] for r in kq if r["k"] == 7)
    assert ari_k7 > 0.50

    classes = sorted(np.unique(y_tr))
    tam_7 = np.vstack([Z_tr[y_tr == c].mean(axis=0) for c in classes])
    Z_7 = ward(tam_7)
    assert Z_7.shape == (6, 4) and cophenetic(tam_7, Z_7) > 0.70


# Pipeline thực nghiệm, Wilcoxon và mốc Random Forest

def test_hai_thuat_toan_dung_cung_ngoai_lai_va_schema_web(dry_bean_split):
    _, _, split = dry_bean_split
    X_tr, y_tr = split["X_tr"], split["y_tr"]

    _, info_a = tiem_ngoai_lai(X_tr, ty_le=0.01, he_so=(8, 12), cot="Area", seed=20262027)
    _, info_b = tiem_ngoai_lai(X_tr, ty_le=0.01, he_so=(8, 12), cot="Area", seed=20262027)
    assert np.array_equal(info_a["idx"], info_b["idx"])
    assert np.allclose(info_a["he_so"], info_b["he_so"])

    df_nho = quet(
        X_tr,
        y_tr,
        luoi_d=[2, 4, 16],
        luoi_kc=[2, 7],
        seeds=[20262027, 20262028],
        ngoai_lai=(False, True),
        n_mau=400,
        chay_baseline=True,
        thu_muc_checkpoint=None,
        workers=1,
    )
    assert {"dieu_kien", "thuat_toan", "d", "kc", "seed", "ari", "nmi", "sil", "thoi_gian_s", "chi_phi"}.issubset(
        df_nho.columns
    )

    ari_raw = float(df_nho[(df_nho["dieu_kien"] == "sach") & (df_nho["thuat_toan"] == "kmeans_chua_chuan_hoa")]["ari"].mean())
    ari_std = float(
        df_nho[(df_nho["dieu_kien"] == "sach") & (df_nho["thuat_toan"] == "kmeans") & (df_nho["d"] == 16) & (df_nho["kc"] == 7)]["ari"].mean()
    )
    assert ari_raw < ari_std
    assert float(df_nho[df_nho["thuat_toan"] == "mot_cum"]["ari"].max()) == 0.0

    _, _, bang_ts = tong_hop(df_nho)
    bt = xuat_benchmark_table(bang_ts)
    assert set(bt.keys()) == {"2", "4", "16"}
    for d_key in ("2", "4", "16"):
        assert len(bt[d_key]) == 2
        assert {"k", "cMed", "cKm", "cSil", "cSilKm", "cTime", "oMed", "oKm", "oSil", "oTime", "dMed", "dKm"}.issubset(
            bt[d_key][0].keys()
        )

    df_w = kiem_dinh_wilcoxon(df_nho, cac_d=(2, 4, 16), kc=7)
    assert len(df_w) > 0 and np.all((df_w["p_value"] >= 0.0) & (df_w["p_value"] <= 1.0))


def test_phan_lop_moc_tren_khong_ro_ri(dry_bean_data):
    X, y = dry_bean_data
    df_rf, cm_rf, _ = phan_lop_moc_tren(X, y, seed=20262027)
    assert len(df_rf) == 5 and "Dummy_LopPhoBienNhat" in set(df_rf["cau_hinh"])
    acc_dummy = float(df_rf.loc[df_rf["cau_hinh"] == "Dummy_LopPhoBienNhat", "test_accuracy"].iloc[0])
    acc_rf = float(df_rf.loc[df_rf["cau_hinh"] == "RF_16D_StandardScaler", "test_accuracy"].iloc[0])
    assert 0.25 < acc_dummy < 0.27 and acc_rf > 0.88 and int(cm_rf.values.sum()) == 2723


if __name__ == "__main__":
    # In kết quả kiểm tra ví dụ 6 hạt khi chạy trực tiếp file (không ảnh hưởng pytest).
    X = np.array(
        [
            [-3.2, -0.1, 0.1],
            [-3.0, 0.0, 0.0],
            [-2.8, 0.1, -0.1],
            [2.8, -0.1, -0.1],
            [3.0, 0.0, 0.0],
            [3.2, 0.3, 0.1],
        ],
        dtype=np.float64,
    )
    D = ma_tran_khoang_cach(X, co_khoi=6)
    med_build = build(D, k=2)
    res_pam = pam(D, k=2)
    nh = res_pam["nhan"]
    mu = np.vstack([X[nh == c].mean(axis=0) for c in range(2)])
    mu_sorted = mu[np.argsort(mu[:, 0])]
    l1_km = float(sum(np.linalg.norm(X[i] - mu[nh[i]]) for i in range(6)))
    sse_km = float(sum(np.sum((X[i] - mu[nh[i]]) ** 2) for i in range(6)))
    sse_pam = float(sum(np.sum((X[i] - X[res_pam["medoid"][nh[i]]]) ** 2) for i in range(6)))

    print("=== VI DU 6 HAT (k = 2) ===")
    print("Ma tran D (6x6):")
    print("      " + "  ".join(f"{'x'+str(j):>6}" for j in range(6)))
    for i in range(6):
        row_str = "  ".join(f"{D[i, j]:6.3f}" if i != j else f"{'0':>6}" for j in range(6))
        print(f"x{i}    {row_str}   | tong={D[i].sum():.3f}")
    print()
    print(f"BUILD : medoids={med_build}, chi phi={chi_phi(D, med_build):.3f}")
    print(f"SWAP  : medoids={res_pam['medoid']}, chi phi={res_pam['chi_phi']:.3f}, n_swap={res_pam['n_swap']}")
    print(f"Tam TB: mu1={np.round(mu_sorted[0], 3).tolist()}, mu2={np.round(mu_sorted[1], 3).tolist()}")
    print(f"L1    : PAM={res_pam['chi_phi']:.3f} vs K-Means={l1_km:.3f}")
    print(f"SSE   : PAM={sse_pam:.4f} vs K-Means={sse_km:.4f}")

    X_out = X.copy()
    X_out[5, 1] *= 10.0
    res_pam_out = pam(ma_tran_khoang_cach(X_out, co_khoi=6), k=2)
    res_km_out = kmeans(X_out, k=2, init=mu)
    mu_out = res_km_out["tam"][np.argsort(res_km_out["tam"][:, 0])]
    lech = float(np.max(np.linalg.norm(mu_out - mu_sorted, axis=1)))
    print("=== NGOAI LAI x5[y]: 0.3 -> 3.0 ===")
    print(f"PAM   : medoids={sorted(res_pam_out['medoid'])} (khong doi!), chi phi={res_pam_out['chi_phi']:.3f}")
    print(f"KMeans: mu2 -> {np.round(mu_out[1], 3).tolist()}, lech={lech:.3f}")

    test_vi_du_tay_6_hat_k2()
    print("[OK] test_vi_du_tay_6_hat_k2 PASSED")
