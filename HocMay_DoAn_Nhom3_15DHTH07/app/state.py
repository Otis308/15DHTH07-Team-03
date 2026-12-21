"""Dữ liệu và mô hình dùng chung cho các API, nạp một lần khi khởi động.
App chỉ nạp mô hình đã huấn luyện sẵn trong `app/models/` và dùng lại mã của `data/`, `models/`."""

from __future__ import annotations

from pathlib import Path
import sys
import threading

import joblib
import numpy as np

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.nap import doc_va_kiem_ke
from data.tien_xu_ly import TEN_COT_MAC_DINH, ap_chuan_hoa, chia_phan_tang, khop_chuan_hoa
from experiments.cau_hinh import HAT_GIONG, TY_LE_KIEM_TRA
from experiments.chay import ari
from models.giam_chieu import chieu, khop_pca
from models.khoang_cach import gan_gan_nhat


THU_MUC_BANG = ROOT_DIR / "results" / "bang"
THU_MUC_MO_HINH = ROOT_DIR / "app" / "models"
ARFF_PATH = ROOT_DIR / "data" / "raw" / "DryBeanDataset" / "Dry_Bean_Dataset.arff"

TEN_VIET_DAC_TRUNG = {
    "Area": ("Diện tích hạt", "pixel²"),
    "Perimeter": ("Chu vi hạt", "pixel"),
    "MajorAxisLength": ("Độ dài trục chính", "pixel"),
    "MinorAxisLength": ("Độ dài trục phụ", "pixel"),
    "AspectRation": ("Tỉ lệ dài / rộng", "tỉ lệ"),
    "Eccentricity": ("Độ lệch tâm", "0–1"),
    "ConvexArea": ("Diện tích bao lồi", "pixel²"),
    "EquivDiameter": ("Đường kính tương đương", "pixel"),
    "Extent": ("Độ phủ khung bao", "tỉ lệ"),
    "Solidity": ("Độ đặc (đầy đặn)", "tỉ lệ"),
    "roundness": ("Độ tròn", "0–1"),
    "Compactness": ("Độ gọn", "tỉ lệ"),
    "ShapeFactor1": ("Hệ số hình dạng 1", "pixel⁻¹"),
    "ShapeFactor2": ("Hệ số hình dạng 2", "pixel⁻¹"),
    "ShapeFactor3": ("Hệ số hình dạng 3", "tỉ lệ"),
    "ShapeFactor4": ("Hệ số hình dạng 4", "tỉ lệ"),
}


def _anh_xa_cum_sang_giong(y_tr, nhan_cum, k):
    """Gắn mỗi cụm với phân bố 7 giống trên tập Train (ánh xạ sau khi gom cụm).
    Trả thêm danh sách giống không là giống đa số của cụm nào (vd. BARBUNYA khi d = 4)."""
    # Đếm giống thật sau khi gom cụm để giải thích, không dùng để học tâm.
    ten_lop = sorted(np.unique(y_tr).tolist())
    kq = {}
    giong_da_dai_dien = set()
    for c in range(k):
        mask = nhan_cum == c
        tong = int(np.sum(mask))
        if tong == 0:
            probs = {lop: 0.0 for lop in ten_lop}
            giong_chinh = ten_lop[0]
        else:
            vals, cnts = np.unique(y_tr[mask], return_counts=True)
            cnt_map = {ten: int(so_luong) for ten, so_luong in zip(vals, cnts)}
            probs = {}
            giong_chinh = ten_lop[0]
            for lop in ten_lop:
                probs[lop] = round(float(cnt_map.get(lop, 0) / tong), 4)
                if probs[lop] > probs[giong_chinh]:
                    giong_chinh = lop
            giong_da_dai_dien.add(giong_chinh)
        kq[c] = {
            "giong_chinh": giong_chinh,
            "do_thuan": probs[giong_chinh],
            "so_hat_train": tong,
            "phan_bo_giong": probs,
        }
    giong_mat_cum = [lop for lop in ten_lop if lop not in giong_da_dai_dien]
    return kq, giong_mat_cum


class AppContext:
    """Giữ dữ liệu và mô hình đã nạp, dùng chung cho mọi router."""

    def __init__(self):
        self._lock = threading.Lock()
        self.da_nap = False

        self.df = None
        self.X_all = None
        self.y_all = None
        self.X_tr = None
        self.X_te = None
        self.y_tr = None
        self.y_te = None
        self.Z_tr = None
        self.Z_te = None
        self.P_tr = None
        self.P_te = None

        self.ten_cot = list(TEN_COT_MAC_DINH)
        self.ten_lop = []

        self.scaler = None
        self.pca_mh = None
        self.pam_k7 = None
        self.kmeans_k7 = None
        self.kmeans_raw_k7 = None
        self.rf_model = None

        # Ánh xạ cụm -> giống chỉ học từ tập Train, không nhìn nhãn Test.
        self.map_pam_16d = {}
        self.map_pam_d7 = {}
        self.map_pam_d4 = {}
        self.map_km_16d = {}
        self.map_km_raw = {}
        self.giong_mat_cum = {}
        self.test_ari_cache = {}
        self.thong_ke_cache = {}

    def nap_neu_can(self):
        if self.da_nap:
            return
        with self._lock:
            if self.da_nap:
                return

            df, X_df, y_s = doc_va_kiem_ke(ARFF_PATH, in_log=False)
            X_all = X_df.to_numpy(dtype=np.float64)
            y_all = y_s.to_numpy(dtype=str)
            self.df = df
            self.X_all = X_all
            self.y_all = y_all
            self.ten_cot = list(X_df.columns)
            self.ten_lop = sorted(np.unique(y_all).tolist())

            X_tr, X_te, y_tr, y_te, _, _ = chia_phan_tang(
                X_all, y_all, ty_le_test=TY_LE_KIEM_TRA, seed=HAT_GIONG
            )
            self.X_tr, self.X_te = X_tr, X_te
            self.y_tr, self.y_te = y_tr, y_te

            # Nạp mô hình đã lưu; chỉ khi thiếu file scaler/PCA mới khớp lại trên Train.
            scaler_p = THU_MUC_MO_HINH / "scaler.joblib"
            pca_p = THU_MUC_MO_HINH / "pca_svd.joblib"
            pam_p = THU_MUC_MO_HINH / "pam_k7.joblib"
            km_p = THU_MUC_MO_HINH / "kmeans_k7.joblib"
            km_raw_p = THU_MUC_MO_HINH / "kmeans_raw_k7.joblib"
            rf_p = THU_MUC_MO_HINH / "rf_moc_tren.joblib"

            if scaler_p.exists():
                self.scaler = joblib.load(scaler_p)
            else:
                self.scaler = khop_chuan_hoa(X_tr)
            self.Z_tr = ap_chuan_hoa(self.scaler, X_tr)
            self.Z_te = ap_chuan_hoa(self.scaler, X_te)

            if pca_p.exists():
                self.pca_mh = joblib.load(pca_p)
            else:
                self.pca_mh = khop_pca(self.Z_tr)
            self.P_tr = chieu(self.pca_mh, self.Z_tr, 16)
            self.P_te = chieu(self.pca_mh, self.Z_te, 16)

            if pam_p.exists():
                self.pam_k7 = joblib.load(pam_p)
            if km_p.exists():
                self.kmeans_k7 = joblib.load(km_p)
            if km_raw_p.exists():
                self.kmeans_raw_k7 = joblib.load(km_raw_p)
            if rf_p.exists():
                self.rf_model = joblib.load(rf_p)

            # Ánh xạ cụm -> giống học trên Train; ARI tính trên 2.723 hạt Test (ngoài mẫu).
            if self.kmeans_raw_k7 is not None:
                nhan_raw_tr, _ = gan_gan_nhat(X_tr, self.kmeans_raw_k7["tam"])
                self.map_km_raw, self.giong_mat_cum["baseline_raw"] = _anh_xa_cum_sang_giong(y_tr, nhan_raw_tr, 7)
                nhan_raw_te, _ = gan_gan_nhat(X_te, self.kmeans_raw_k7["tam"])
                self.test_ari_cache["baseline_raw"] = round(float(ari(y_te, nhan_raw_te)), 4)

            if self.pam_k7 is not None:
                nh_p16_tr, _ = gan_gan_nhat(self.Z_tr, self.pam_k7["d16"]["medoid_toa_do"])
                self.map_pam_16d, self.giong_mat_cum["pam_16d"] = _anh_xa_cum_sang_giong(y_tr, nh_p16_tr, 7)
                nh_p16_te, _ = gan_gan_nhat(self.Z_te, self.pam_k7["d16"]["medoid_toa_do"])
                self.test_ari_cache["pam_16d"] = round(float(ari(y_te, nh_p16_te)), 4)

                if "d7" in self.pam_k7:
                    nh_p7_tr, _ = gan_gan_nhat(self.P_tr[:, :7], self.pam_k7["d7"]["medoid_toa_do"])
                    self.map_pam_d7, self.giong_mat_cum["pam_pca7"] = _anh_xa_cum_sang_giong(y_tr, nh_p7_tr, 7)
                    nh_p7_te, _ = gan_gan_nhat(self.P_te[:, :7], self.pam_k7["d7"]["medoid_toa_do"])
                    self.test_ari_cache["pam_pca7"] = round(float(ari(y_te, nh_p7_te)), 4)

                nh_p4_tr, _ = gan_gan_nhat(self.P_tr[:, :4], self.pam_k7["d4"]["medoid_toa_do"])
                self.map_pam_d4, self.giong_mat_cum["pam_pca4"] = _anh_xa_cum_sang_giong(y_tr, nh_p4_tr, 7)
                nh_p4_te, _ = gan_gan_nhat(self.P_te[:, :4], self.pam_k7["d4"]["medoid_toa_do"])
                self.test_ari_cache["pam_pca4"] = round(float(ari(y_te, nh_p4_te)), 4)

            if self.kmeans_k7 is not None:
                nh_k16_tr, _ = gan_gan_nhat(self.Z_tr, self.kmeans_k7["d16"]["tam"])
                self.map_km_16d, self.giong_mat_cum["kmeans_16d"] = _anh_xa_cum_sang_giong(y_tr, nh_k16_tr, 7)
                nh_k16_te, _ = gan_gan_nhat(self.Z_te, self.kmeans_k7["d16"]["tam"])
                self.test_ari_cache["kmeans_16d"] = round(float(ari(y_te, nh_k16_te)), 4)

            # Bảng kiểm kê cho tab Dữ liệu, tính một lần lúc khởi động.
            corr_abs = X_df.corr().abs()
            upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
            so_cap_09 = int((upper > 0.9).sum().sum())
            cond_z = float(np.linalg.cond(self.Z_tr))
            vc = y_s.value_counts()

            bang_min_max = []
            for col in self.ten_cot:
                vi_name, unit = TEN_VIET_DAC_TRUNG.get(col, (col, ""))
                s_col = X_df[col]
                bang_min_max.append(
                    {
                        "cot": col,
                        "ten_viet": vi_name,
                        "don_vi": unit,
                        "min": round(float(s_col.min()), 6),
                        "max": round(float(s_col.max()), 6),
                        "mean": round(float(s_col.mean()), 4),
                        "std": round(float(s_col.std()), 4),
                        "o_khuyet": int(s_col.isna().sum()),
                    }
                )

            phan_bo_lop = [
                {"lop": str(k), "so_luong": int(v), "ty_le_pct": round(float(v / len(df) * 100.0), 2)}
                for k, v in vc.items()
            ]
            self.thong_ke_cache = {
                "so_mau": int(len(df)),
                "so_cot_tong": int(df.shape[1]),
                "so_dac_trung": int(X_df.shape[1]),
                "so_lop": int(y_s.nunique()),
                "so_o_khuyet": int(df.isna().sum().sum()),
                "so_trung_lap": int(df.duplicated().sum()),
                "so_mau_train": int(len(X_tr)),
                "so_mau_test": int(len(X_te)),
                "so_cap_tuong_quan_09": so_cap_09,
                "cond_z_train": round(cond_z, 2),
                "test_ari_out_of_sample": self.test_ari_cache,
                "phan_bo_lop": phan_bo_lop,
                "bang_dac_trung": bang_min_max,
            }
            self.da_nap = True


ctx = AppContext()


if __name__ == "__main__":
    ctx.nap_neu_can()
    print(f"[OK] app/state.py: đã nạp {len(ctx.X_all)} mẫu, Train={len(ctx.X_tr)}, Test={len(ctx.X_te)}.")
