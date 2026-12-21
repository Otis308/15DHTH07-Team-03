"""`POST /api/du_doan`: đưa một hạt qua các mô hình đã lưu (PAM 16D/PCA d=7/d=4, K-Means 16D,
K-Means chưa chuẩn hóa, Random Forest) và so kết quả cạnh nhau.
Có cảnh báo khi số đo vô lý (Area > ConvexArea, giá trị <= 0) hoặc hạt nằm xa hơn
phân vị 99% khoảng cách trong cụm (nghi ngoại lai)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

from fastapi import APIRouter, HTTPException
import numpy as np
from pydantic import BaseModel, Field

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.state import ctx
from data.tien_xu_ly import ap_chuan_hoa
from models.giam_chieu import chieu


router = APIRouter(prefix="/api", tags=["Màn 2 - Suy luận"])


class DuDoanRequest(BaseModel):
    sample_index: int | None = Field(default=None, description="Chỉ số mẫu trong tập test (0..2722)")
    features: dict[str, float] | None = Field(default=None, description="16 giá trị đặc trưng tự nhập")
    models: list[str] = Field(
        default=["pam_16d", "kmeans_16d", "pam_pca7", "pam_pca4", "baseline_raw", "rf_sklearn"],
        description="Danh sách mô hình cần so sánh cạnh nhau",
    )


def _softmax_tu_khoang_cach(dists):
    """Đổi khoảng cách tới k tâm/medoid thành điểm gần tương đối (softmax, tổng = 1)."""
    d = np.asarray(dists, dtype=np.float64)
    scale = max(float(np.std(d)), 1e-6)
    logits = np.clip(-(d - float(np.min(d))) / scale, -30.0, 0.0)
    exps = np.exp(logits)
    return exps / float(np.sum(exps))


def _kiem_tra_vat_ly_dau_vao(x_row, ten_cot):
    """Chỉ cảnh báo, không chặn, để người dùng vẫn thử được hạt ngoại lai."""
    val = {c: float(x_row[j]) for j, c in enumerate(ten_cot)}
    canh_bao = []
    if any(v <= 0 for v in val.values()):
        canh_bao.append("Có đặc trưng hình học <= 0 (không tồn tại ở hạt đậu thật).")
    if val.get("Area", 0.0) > val.get("ConvexArea", float("inf")) * 1.001:
        canh_bao.append(
            f"Vi phạm hình học phẳng: Area ({val['Area']:.1f}) > ConvexArea ({val['ConvexArea']:.1f}) — nghi lỗi cảm biến hoặc ngoại lai nhân tạo."
        )
    if val.get("Solidity", 0.5) > 1.001 or val.get("Eccentricity", 0.5) > 1.001:
        canh_bao.append("Solidity hoặc Eccentricity vượt quá 1,0 (ngoài miền giá trị hợp lệ).")
    return canh_bao


@router.post("/du_doan")
def du_doan_mot_hat(req: DuDoanRequest):
    """Nhận một hạt (chỉ số trong tập Test hoặc 16 số đo tự nhập), trả kết quả từng mô hình."""
    ctx.nap_neu_can()
    assert ctx.X_te is not None and ctx.y_te is not None and ctx.X_tr is not None

    nhan_that = None
    if req.features is not None:
        thieu = [c for c in ctx.ten_cot if c not in req.features]
        if thieu:
            raise HTTPException(status_code=422, detail=f"Thiếu đặc trưng: {', '.join(thieu)}")
        x_vec = np.array([[float(req.features[c]) for c in ctx.ten_cot]], dtype=np.float64)
    elif req.sample_index is not None:
        idx = int(req.sample_index)
        if idx < 0 or idx >= len(ctx.X_te):
            raise HTTPException(
                status_code=400,
                detail=f"sample_index={idx} nằm ngoài phạm vi tập test [0, {len(ctx.X_te) - 1}].",
            )
        x_vec = ctx.X_te[idx : idx + 1]
        nhan_that = str(ctx.y_te[idx])
    else:
        raise HTTPException(status_code=400, detail="Cần truyền `sample_index` hoặc `features`.")

    canh_bao_vat_ly = _kiem_tra_vat_ly_dau_vao(x_vec[0], ctx.ten_cot)
    z_vec = ap_chuan_hoa(ctx.scaler, x_vec)
    p7_vec = chieu(ctx.pca_mh, z_vec, 7)
    p4_vec = chieu(ctx.pca_mh, z_vec, 4)
    p2_vec = chieu(ctx.pca_mh, z_vec, 2)

    ket_qua = []

    def _build_cluster_entry(model_id, ten, nhom, dists, map_cum, dt_ms, p99_dist, med_idx=None):
        c_best = int(np.argmin(dists))
        info = map_cum[c_best]
        d_best = float(dists[c_best])
        soft = _softmax_tu_khoang_cach(dists)
        do_gan_tam = float(soft[c_best])

        la_ood = bool(p99_dist is not None and d_best > float(p99_dist[c_best]))
        ghi_chu_list = []
        if la_ood:
            ghi_chu_list.append(
                f"Nghi ngoại lai (OOD): khoảng cách {d_best:.2f} vượt phân vị 99% cụm ({float(p99_dist[c_best]):.2f})."
            )
        mat_giong = ctx.giong_mat_cum.get(model_id, [])
        if mat_giong:
            ghi_chu_list.append(
                f"Lưu ý ánh xạ hậu kỳ: không có cụm đại diện riêng cho {', '.join(mat_giong)}."
            )

        med_payload = None
        if med_idx is not None:
            m_tr_i = int(med_idx[c_best])
            med_row = ctx.X_tr[m_tr_i]
            med_payload = {
                "train_index": m_tr_i,
                "giong_that": str(ctx.y_tr[m_tr_i]),
                "Area": round(float(med_row[0]), 1),
                "AspectRation": round(float(med_row[4]), 3),
            }

        return {
            "id": model_id,
            "ten": ten,
            "nhom": nhom,
            "cum_du_doan": f"Cụm {c_best}",
            "giong_suy_dien": info["giong_chinh"],
            "do_tin_cay": round(float(info["do_thuan"]), 4),
            "do_thuan_cum": round(float(info["do_thuan"]), 4),
            "do_gan_tam": round(do_gan_tam, 4),
            "khoang_cach_tam": round(d_best, 4),
            "la_ngoai_lai_ood": la_ood,
            "ghi_chu": " ".join(ghi_chu_list),
            "xac_suat_lop": info["phan_bo_giong"],
            "thoi_gian_ms": round(dt_ms, 3),
            "medoid_that": med_payload,
        }

    for m_key in req.models:
        t0 = time.perf_counter()

        if m_key == "pam_16d" and ctx.pam_k7 is not None:
            blk = ctx.pam_k7["d16"]
            dists = np.linalg.norm(blk["medoid_toa_do"] - z_vec[0], axis=1)
            ket_qua.append(
                _build_cluster_entry(
                    "pam_16d",
                    "PAM K-Medoids 16D (Tự viết NumPy)",
                    "Thuật toán lõi tự viết",
                    dists,
                    ctx.map_pam_16d,
                    (time.perf_counter() - t0) * 1000.0,
                    blk.get("p99_dist"),
                    blk["medoid_idx_train"],
                )
            )

        elif m_key == "kmeans_16d" and ctx.kmeans_k7 is not None:
            blk = ctx.kmeans_k7["d16"]
            dists = np.linalg.norm(blk["tam"] - z_vec[0], axis=1)
            ket_qua.append(
                _build_cluster_entry(
                    "kmeans_16d",
                    "K-Means 16D (Tự viết NumPy)",
                    "Đối chứng tự viết",
                    dists,
                    ctx.map_km_16d,
                    (time.perf_counter() - t0) * 1000.0,
                    blk.get("p99_dist"),
                )
            )

        elif m_key == "pam_pca7" and ctx.pam_k7 is not None and "d7" in ctx.pam_k7:
            blk = ctx.pam_k7["d7"]
            dists = np.linalg.norm(blk["medoid_toa_do"] - p7_vec[0], axis=1)
            ket_qua.append(
                _build_cluster_entry(
                    "pam_pca7",
                    "PCA (d=7, 99,6% PS — Tối ưu) + PAM",
                    "Sau giảm chiều CLO1",
                    dists,
                    ctx.map_pam_d7,
                    (time.perf_counter() - t0) * 1000.0,
                    blk.get("p99_dist"),
                    blk["medoid_idx_train"],
                )
            )

        elif m_key == "pam_pca4" and ctx.pam_k7 is not None:
            blk = ctx.pam_k7["d4"]
            dists = np.linalg.norm(blk["medoid_toa_do"] - p4_vec[0], axis=1)
            ket_qua.append(
                _build_cluster_entry(
                    "pam_pca4",
                    "PCA (d=4, 95% PS — Cắt mạnh) + PAM",
                    "Sau giảm chiều CLO1",
                    dists,
                    ctx.map_pam_d4,
                    (time.perf_counter() - t0) * 1000.0,
                    blk.get("p99_dist"),
                    blk["medoid_idx_train"],
                )
            )

        elif m_key == "baseline_raw" and ctx.kmeans_raw_k7 is not None:
            blk = ctx.kmeans_raw_k7
            dists = np.linalg.norm(blk["tam"] - x_vec[0], axis=1)
            ket_qua.append(
                _build_cluster_entry(
                    "baseline_raw",
                    "Baseline K-Means CHƯA chuẩn hóa",
                    "Baseline thất bại có mục đích",
                    dists,
                    ctx.map_km_raw,
                    (time.perf_counter() - t0) * 1000.0,
                    blk.get("p99_dist"),
                )
            )

        elif m_key == "rf_sklearn" and ctx.rf_model is not None:
            probs = ctx.rf_model.predict_proba(x_vec)[0]
            # RF học trên nhãn số 0..6 (ma_hoa_nhan, thứ tự chữ cái) nên đổi ngược qua ctx.ten_lop.
            classes = [ctx.ten_lop[int(c)] for c in ctx.rf_model.classes_.tolist()]
            best_i = int(np.argmax(probs))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            xac_suat_lop = {str(c): round(float(p), 4) for c, p in zip(classes, probs)}
            ket_qua.append(
                {
                    "id": "rf_sklearn",
                    "ten": "Random Forest 16D (scikit-learn, Mốc trên)",
                    "nhom": "Phân lớp có giám sát (thư viện)",
                    "cum_du_doan": "Phân lớp trực tiếp",
                    "giong_suy_dien": str(classes[best_i]),
                    "do_tin_cay": round(float(probs[best_i]), 4),
                    "do_thuan_cum": None,
                    "do_gan_tam": None,
                    "khoang_cach_tam": None,
                    "la_ngoai_lai_ood": bool(canh_bao_vat_ly),
                    "ghi_chu": "Mô hình có giám sát học từ nhãn thật (mốc trần tham chiếu).",
                    "xac_suat_lop": xac_suat_lop,
                    "thoi_gian_ms": round(dt_ms, 3),
                    "medoid_that": None,
                }
            )

    canh_bao_tong = list(canh_bao_vat_ly)
    if any(item["id"] == "pam_16d" and item.get("la_ngoai_lai_ood") for item in ket_qua):
        canh_bao_tong.append(
            "Hạt đầu vào nằm ngoài phân vị 99% khoảng cách nội cụm (OOD) — không nên tin nhãn suy diễn tự động!"
        )

    dac_trung_dau_vao = {c: round(float(x_vec[0, j]), 6) for j, c in enumerate(ctx.ten_cot)}
    return {
        "nhan_that": nhan_that,
        "canh_bao": canh_bao_tong,
        "toa_do_pca2d": [round(float(p2_vec[0, 0]), 4), round(float(p2_vec[0, 1]), 4)],
        "dac_trung_dau_vao": dac_trung_dau_vao,
        "ket_qua_mo_hinh": ket_qua,
    }


if __name__ == "__main__":
    kq = du_doan_mot_hat(DuDoanRequest(sample_index=0))
    print(f"[OK] app/api/du_doan.py: nhãn thật='{kq['nhan_that']}', đã suy luận {len(kq['ket_qua_mo_hinh'])} mô hình.")
