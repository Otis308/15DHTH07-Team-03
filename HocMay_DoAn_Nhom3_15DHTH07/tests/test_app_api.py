"""Kiểm thử các API của web, các tệp mô hình/hình bắt buộc và `models/doi_chieu.py`."""

from __future__ import annotations

from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import numpy as np

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app
from models.doi_chieu import chi_so_sklearn, kmeans_sklearn, pca_sklearn, ward_scipy
from models.giam_chieu import khop_pca
from models.phan_cap import cat_cay, cophenetic, ward


def test_doi_chieu_module():
    rng = np.random.default_rng(2026)
    X = rng.normal(size=(100, 6))
    ta = khop_pca(X)
    ho = pca_sklearn(X, n_components=6)
    assert np.allclose(ta["ty_le"], ho["ty_le"], atol=1e-8)

    km = kmeans_sklearn(X, k=3, seed=42)
    assert len(km["nhan"]) == 100
    metrics = chi_so_sklearn(X, np.zeros(100, dtype=int), km["nhan"])
    assert metrics["ari"] == 0.0
    assert -1.0 <= metrics["sil"] <= 1.0

    Z_np = ward(X[:30])
    sp_w = ward_scipy(X[:30], k=3)
    assert np.allclose(Z_np[:, 2], sp_w["Z"][:, 2], atol=1e-9)
    nhan_3 = cat_cay(Z_np, 3)
    assert cophenetic(X[:30], Z_np) > 0.0 and len(nhan_3) == 30 and len(np.unique(nhan_3)) == 3


def test_fastapi_endpoints_6_man_hinh():
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["so_mau"] == 13611

        # Dữ liệu: thống kê và mẫu thật đủ 16 đặc trưng
        r_tk = client.get("/api/thong_ke")
        assert r_tk.status_code == 200
        tk = r_tk.json()
        assert tk["so_mau"] == 13611
        assert tk["so_dac_trung"] == 16
        assert tk["so_o_khuyet"] == 0
        assert tk["so_cap_tuong_quan_09"] == 21
        assert len(tk["phan_bo_lop"]) == 7

        r_mau = client.get("/api/mau?n=7&split=train")
        assert r_mau.status_code == 200
        mau = r_mau.json()["mau"]
        assert len(mau) == 7
        assert len(mau[0]["features"]) == 16
        assert "label" in mau[0]

        # Suy luận một hạt qua 6 mô hình
        r_dd = client.post("/api/du_doan", json={"sample_index": 0})
        assert r_dd.status_code == 200
        dd = r_dd.json()
        assert dd["nhan_that"] is not None
        ids = {m["id"] for m in dd["ket_qua_mo_hinh"]}
        assert {"pam_16d", "kmeans_16d", "pam_pca7", "pam_pca4", "baseline_raw", "rf_sklearn"}.issubset(ids)

        # Hạt có Area phi lý phải bị cảnh báo ngoại lai
        feats_ood = dict(dd["dac_trung_dau_vao"])
        feats_ood["Area"] = 9_000_000.0
        r_ood = client.post("/api/du_doan", json={"features": feats_ood})
        assert r_ood.status_code == 200
        ood_d = r_ood.json()
        assert len(ood_d["canh_bao"]) >= 1
        pam_ood = next(m for m in ood_d["ket_qua_mo_hinh"] if m["id"] == "pam_16d")
        assert pam_ood["la_ngoai_lai_ood"] is True

        # Huấn luyện nền cấu hình nhỏ và hỏi tiến độ
        r_tr = client.post(
            "/api/train",
            json={"thuat_toan": "kmeans", "k": 7, "d": 4, "n_mau": 300, "chuan_hoa": True, "co_ngoai_lai": False},
        )
        assert r_tr.status_code == 200
        st = None
        for _ in range(40):
            r_st = client.get("/api/train/status")
            assert r_st.status_code == 200
            st = r_st.json()
            if st["status"] in ("completed", "error", "stopped"):
                break
            time.sleep(0.1)
        assert st is not None and st["status"] == "completed"
        assert st["progress"] == 100
        assert st["result"]["ari"] > 0.3
        assert len(st["result"]["bang_lop"]) == 7

        # PCA
        r_ps = client.get("/api/phuong_sai")
        assert r_ps.status_code == 200
        ps = r_ps.json()
        assert ps["cac_moc"] == {"80": 2, "90": 4, "95": 4, "99": 7}
        assert len(ps["hieu_nang_theo_d"]) == 15

        r_pca = client.get("/api/pca?k=4&n_sample=500")
        assert r_pca.status_code == 200
        pca_d = r_pca.json()
        assert pca_d["k"] == 4
        assert pca_d["so_diem_scatter"] == 500
        assert len(pca_d["loadings"]) == 16

        # Bảng kết quả đọc từ results/ và tải CSV
        r_res = client.get("/api/results")
        assert r_res.status_code == 200
        res_d = r_res.json()
        assert len(res_d["bang_truoc_sau"]) > 0
        assert len(res_d["kiem_dinh_wilcoxon"]) > 0
        assert len(res_d["ward_quet_k"]) == 14

        r_csv = client.get("/api/results/csv?table=kiem_dinh_wilcoxon")
        assert r_csv.status_code == 200
        assert "p_value" in r_csv.text

        # Playground: mẫu từ tập Train và gom cụm thật ở backend
        r_m6 = client.get("/api/screen6_data?n_sample=600")
        assert r_m6.status_code == 200
        assert r_m6.json()["so_diem_hien_thi"] == 600

        r_m6c = client.post(
            "/api/screen6/cluster",
            json={"k": 7, "d": 16, "chuan_hoa": True, "co_ngoai_lai": False, "n_sample": 600},
        )
        assert r_m6c.status_code == 200
        m6c = r_m6c.json()
        assert len(m6c["km_assign"]) == 600
        assert len(m6c["med_indices"]) == 7
        assert m6c["ari_med"] > 0.4

        # Mặc định n_sample=3000: PAM hơn K-Means và giữ nguyên 7 medoid khi tiêm ngoại lai
        r_s6_clean = client.post(
            "/api/screen6/cluster",
            json={"k": 7, "d": 16, "chuan_hoa": True, "co_ngoai_lai": False},
        )
        r_s6_out = client.post(
            "/api/screen6/cluster",
            json={"k": 7, "d": 16, "chuan_hoa": True, "co_ngoai_lai": True},
        )
        assert r_s6_clean.status_code == 200 and r_s6_out.status_code == 200
        s6_clean = r_s6_clean.json()
        s6_out = r_s6_out.json()
        assert len(s6_clean["km_assign"]) == 3000
        assert s6_clean["ari_med"] > s6_clean["ari_km"]
        assert set(s6_clean["med_indices"]) == set(s6_out["med_indices"])
        assert s6_out["ari_med"] > s6_out["ari_km"] + 0.1

        # /docs và giao diện 4 tab chạy offline (không CDN)
        r_docs = client.get("/docs")
        assert r_docs.status_code == 200

        r_root = client.get("/")
        assert r_root.status_code == 200
        html = r_root.text
        for tab_id in ("tab-playground", "tab-data", "tab-train", "tab-report"):
            assert f'id="{tab_id}"' in html
        assert "cdn." not in html.lower()
        assert "fonts.googleapis.com" not in html.lower()

        for asset in (
            "/static/css/style.css",
            "/static/js/charts.js",
            "/static/js/app.js",
        ):
            r_a = client.get(asset)
            assert r_a.status_code == 200 and len(r_a.text) > 500
            assert "https://cdn" not in r_a.text.lower()
            assert "fonts.googleapis.com" not in r_a.text.lower()


def test_app_models_chuan_07b():
    """Đủ 6 tệp mô hình đã huấn luyện sẵn trong app/models/."""
    models_dir = ROOT_DIR / "app" / "models"
    for fn in (
        "scaler.joblib",
        "pca_svd.joblib",
        "pam_k7.joblib",
        "kmeans_k7.joblib",
        "kmeans_raw_k7.joblib",
        "rf_moc_tren.joblib",
    ):
        assert (models_dir / fn).exists(), f"Thiếu mô hình ngoại tuyến: app/models/{fn}"


def test_du_12_hinh_bao_cao():
    hinh_dir = ROOT_DIR / "results" / "hinh"
    hinh_bat_buoc = [
        "hinh_01_heatmap_tuong_quan.png",
        "hinh_02_boxplot_kich_thuoc.png",
        "hinh_03_scatter_area_perimeter.png",
        "hinh_04_phuong_sai_tich_luy_pca.png",
        "hinh_05_bar_so_luong_giong_dau.png",
        "hinh_06_kde_ty_le_khung_hinh.png",
        "hinh_07_hoi_tu_swap_pam.png",
        "hinh_08_ba_duong_ari_sil_theo_k.png",
        "hinh_09_quet_chieu_pca_va_ngoai_lai.png",
        "hinh_10_bang_cheo_cum_giong.png",
        "hinh_11_scatter_pca2d_that_va_pam.png",
        "hinh_12_mo_rong_ward.png",
    ]
    for fn in hinh_bat_buoc:
        p = hinh_dir / fn
        assert p.exists(), f"Thiếu hình báo cáo: {fn}"
        assert p.stat().st_size > 30_000, f"Hình quá nhỏ/lỗi: {fn}"
