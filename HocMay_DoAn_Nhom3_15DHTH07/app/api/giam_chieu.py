"""Giảm chiều PCA: phổ phương sai và hiệu năng theo d (`GET /api/phuong_sai`),
scatter 2D, lỗi dựng ngược và loadings (`GET /api/pca`)."""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi import APIRouter, HTTPException, Query
import numpy as np
import pandas as pd

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.state import TEN_VIET_DAC_TRUNG, THU_MUC_BANG, ctx
from experiments.cau_hinh import HAT_GIONG
from models.giam_chieu import chieu, dung_nguoc, k_giu, phuong_sai_tich_luy


router = APIRouter(prefix="/api", tags=["Màn 4 - Giảm chiều PCA (CLO1)"])


@router.get("/phuong_sai")
def lay_phuong_sai_va_hieu_nang():
    """Phổ phương sai 16 PC, các mốc 80/90/95/99% và ARI theo d (đọc từ results/bang/)."""
    ctx.nap_neu_can()
    assert ctx.pca_mh is not None

    ty_le = ctx.pca_mh["ty_le"]
    tich_luy = phuong_sai_tich_luy(ctx.pca_mh)
    tri_ky_di = ctx.pca_mh["S"]

    p_ts = THU_MUC_BANG / "bang_truoc_sau.csv"
    p_sach = THU_MUC_BANG / "bang_chinh_sach.csv"
    if not p_ts.exists() or not p_sach.exists():
        raise HTTPException(
            status_code=503,
            detail="Chưa có dữ liệu kết quả trong results/bang/. Hãy chạy: python experiments/chay.py --tat-ca",
        )
    bang_ts = pd.read_csv(p_ts)
    bang_sach = pd.read_csv(p_sach)

    p_k7 = bang_ts[(bang_ts["kc"] == 7) & (bang_ts["thuat_toan"] == "pam")].sort_values("d")
    k_k7 = bang_ts[(bang_ts["kc"] == 7) & (bang_ts["thuat_toan"] == "kmeans")].sort_values("d")
    s_k7 = bang_sach[(bang_sach["kc"] == 7) & (bang_sach["thuat_toan"] == "pam")].sort_values("d")

    duong_hieu_nang = []
    cac_chieu = set(p_k7["d"]) & set(k_k7["d"]) & set(s_k7["d"])
    for d in sorted(cac_chieu):
        d = int(d)
        rp = p_k7[p_k7["d"] == d].iloc[0]
        rk = k_k7[k_k7["d"] == d].iloc[0]
        rs = s_k7[s_k7["d"] == d].iloc[0]
        duong_hieu_nang.append(
            {
                "d": int(d),
                "phuong_sai_tich_luy_pct": round(float(tich_luy[d - 1] * 100.0), 2),
                "ari_pam_sach": round(float(rp["ari_sach_mean"]), 4),
                "ari_pam_sach_sd": round(float(rp["ari_sach_std"]), 4),
                "ari_pam_ngoai_lai": round(float(rp["ari_ngoai_lai_mean"]), 4),
                "ari_kmeans_sach": round(float(rk["ari_sach_mean"]), 4),
                "ari_kmeans_sach_sd": round(float(rk["ari_sach_std"]), 4),
                "ari_kmeans_ngoai_lai": round(float(rk["ari_ngoai_lai_mean"]), 4),
                "sil_d": round(float(rs["sil_mean"]), 4),
                "sil_goc16": round(float(rs["sil_goc16_mean"]), 4),
            }
        )

    cac_pc = [
        {
            "pc": i + 1,
            "tri_ky_di": round(float(tri_ky_di[i]), 4),
            "phuong_sai_pct": round(float(ty_le[i] * 100.0), 3),
            "tich_luy_pct": round(float(tich_luy[i] * 100.0), 3),
        }
        for i in range(len(ty_le))
    ]
    return {
        "cac_pc": cac_pc,
        "cac_moc": {
            "80": int(k_giu(ctx.pca_mh, 0.80)),
            "90": int(k_giu(ctx.pca_mh, 0.90)),
            "95": int(k_giu(ctx.pca_mh, 0.95)),
            "99": int(k_giu(ctx.pca_mh, 0.99)),
        },
        "hieu_nang_theo_d": duong_hieu_nang,
    }


@router.get("/pca")
def lay_phan_tich_pca(
    k: int = Query(default=4, ge=2, le=16, description="Số thành phần chính d đang chọn"),
    n_sample: int = Query(default=2400, ge=300, le=4500, description="Số điểm lấy mẫu cho scatter 2D (<= 5.000)"),
):
    """Scatter PC1–PC2 (tối đa 4.500 điểm), MSE dựng ngược trên Test và loadings ở d = k."""
    ctx.nap_neu_can()
    assert ctx.Z_tr is not None and ctx.y_tr is not None and ctx.P_tr is not None and ctx.pca_mh is not None

    assert ctx.Z_te is not None
    P_te_k = chieu(ctx.pca_mh, ctx.Z_te, k)
    Z_rec = dung_nguoc(ctx.pca_mh, P_te_k, k)
    mse_rec = float(np.mean((ctx.Z_te - Z_rec) ** 2))
    tich_luy = float(phuong_sai_tich_luy(ctx.pca_mh)[k - 1] * 100.0)

    # Mẫu cố định theo seed, dưới 5.000 điểm để trình duyệt vẽ mượt.
    rng = np.random.default_rng(HAT_GIONG)
    m = min(int(n_sample), len(ctx.P_tr))
    idx = rng.choice(len(ctx.P_tr), size=m, replace=False)

    scatter = [
        {"x": round(float(ctx.P_tr[i, 0]), 4), "y": round(float(ctx.P_tr[i, 1]), 4), "label": str(ctx.y_tr[i])}
        for i in idx
    ]

    # Loadings của 16 đặc trưng trên PC1..PC(min(k, 7)).
    n_show = min(k, 7)
    Vt = ctx.pca_mh["Vt"]
    loadings = []
    for j, col in enumerate(ctx.ten_cot):
        vi_name, unit = TEN_VIET_DAC_TRUNG.get(col, (col, ""))
        row = {"cot": col, "ten_viet": vi_name, "don_vi": unit}
        for pc_i in range(n_show):
            row[f"PC{pc_i + 1}"] = round(float(Vt[pc_i, j]), 4)
        # Tổng bình phương loadings của đặc trưng trong k trục đầu.
        row["dong_gop_k"] = round(float(np.sum(Vt[:k, j] ** 2)), 4)
        loadings.append(row)

    return {
        "k": int(k),
        "phuong_sai_tich_luy_pct": round(tich_luy, 2),
        "mse_dung_nguoc_test": round(mse_rec, 5),
        "so_diem_scatter": len(scatter),
        "scatter_2d": scatter,
        "so_pc_hien_thi": n_show,
        "loadings": loadings,
    }


if __name__ == "__main__":
    kq = lay_phan_tich_pca(k=7, n_sample=500)
    print(f"[OK] app/api/giam_chieu.py: PCA k=7 giữ {kq['phuong_sai_tich_luy_pct']}% phương sai, MSE={kq['mse_dung_nguoc_test']}.")
