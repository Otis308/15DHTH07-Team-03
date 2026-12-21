"""Huấn luyện thử chạy nền (`POST /api/train`, `GET /api/train/status`, `POST /api/train/stop`).
Cấu hình nhỏ (mẫu tối đa 5.000 hạt) chạy trong luồng riêng nên không chặn request; dùng lại
tham số của `experiments/cau_hinh.py` và thuật toán tự viết trong `models/`."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time

from fastapi import APIRouter, HTTPException
import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.state import ctx
from data.tien_xu_ly import ap_chuan_hoa, khop_chuan_hoa, lay_mau_con, tiem_ngoai_lai
from experiments.cau_hinh import COT_NGOAI_LAI, HAT_GIONG, HE_SO_NGOAI_LAI, N_INIT_KMEANS, TY_LE_NGOAI_LAI
from experiments.chay import ari, bang_cheo, nmi
from models.giam_chieu import chieu, khop_pca
from models.khoang_cach import ma_tran_khoang_cach, silhouette_theo_khoi
from models.kmeans import kmeans
from models.pam import pam


def _canh_nhan_hungarian(y_true_int, nhan_cum):
    """Ghép mỗi cụm với một giống sao cho tổng số hạt khớp lớn nhất (thuật toán Hungarian)."""
    n_cum = int(np.max(nhan_cum)) + 1
    n_lop = int(np.max(y_true_int)) + 1
    dem = np.zeros((n_cum, n_lop), dtype=np.int64)
    np.add.at(dem, (np.asarray(nhan_cum, dtype=np.int64), np.asarray(y_true_int, dtype=np.int64)), 1)
    r_ind, c_ind = linear_sum_assignment(-dem)
    anh_xa = np.argmax(dem, axis=1)
    anh_xa[r_ind] = c_ind
    return anh_xa[nhan_cum]


router = APIRouter(prefix="/api", tags=["Màn 3 - Huấn luyện nền"])


class TrainRequest(BaseModel):
    thuat_toan: str = Field(default="pam", pattern="^(pam|kmeans)$")
    k: int = Field(default=7, ge=2, le=15)
    d: int = Field(default=7, ge=2, le=16)
    n_mau: int = Field(default=1000, ge=200, le=5000)
    chuan_hoa: bool = Field(default=True)
    co_ngoai_lai: bool = Field(default=False)
    seed: int = Field(default=HAT_GIONG)


_state_lock = threading.Lock()
_stop_event = threading.Event()
_train_state = {
    "status": "idle",  # idle | running | completed | stopped | error
    "progress": 0,
    "message": "Sẵn sàng huấn luyện trên cấu hình nhỏ.",
    "logs": [],
    "elapsed_s": 0.0,
    "config": None,
    "result": None,
}


def _log(msg, progress=None):
    with _state_lock:
        _train_state["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        _train_state["message"] = msg
        if progress is not None:
            _train_state["progress"] = int(progress)


def _tinh_prf_theo_lop(y_true, nhan_cum, ten_lop):
    """Gán cụm -> giống rồi tính Precision/Recall/F1 từng giống. Số cụm bằng số giống thì ghép 1-1
    bằng Hungarian (tránh hai cụm cùng nhận một giống), ngược lại lấy giống đa số của mỗi cụm."""
    unique_cum = np.unique(nhan_cum)
    if len(unique_cum) == len(ten_lop):
        lop_to_int = {lop: i for i, lop in enumerate(ten_lop)}
        y_int = np.array([lop_to_int[str(v)] for v in y_true], dtype=np.int64)
        pred_int = _canh_nhan_hungarian(y_int, nhan_cum)
        y_pred = np.array([ten_lop[int(i)] for i in pred_int], dtype=object)
        giong_mat_cum = []
    else:
        y_pred = np.empty(len(y_true), dtype=object)
        giong_co = set()
        for c in unique_cum:
            mask = nhan_cum == c
            vals, cnts = np.unique(y_true[mask], return_counts=True)
            giong_da_so = str(vals[int(np.argmax(cnts))])
            y_pred[mask] = giong_da_so
            giong_co.add(giong_da_so)
        giong_mat_cum = [lop for lop in ten_lop if lop not in giong_co]

    bang = []
    for lop in ten_lop:
        tp = int(np.sum((y_true == lop) & (y_pred == lop)))
        fp = int(np.sum((y_true != lop) & (y_pred == lop)))
        fn = int(np.sum((y_true == lop) & (y_pred != lop)))
        sup = int(np.sum(y_true == lop))
        prec = 0.0
        if tp + fp > 0:
            prec = tp / (tp + fp)

        rec = 0.0
        if tp + fn > 0:
            rec = tp / (tp + fn)

        f1 = 0.0
        if prec + rec > 0:
            f1 = 2 * prec * rec / (prec + rec)
        bang.append(
            {
                "lop": lop,
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "support": sup,
            }
        )
    return bang, giong_mat_cum


def _chay_nen(req):
    t0 = time.perf_counter()
    try:
        ctx.nap_neu_can()
        assert ctx.X_tr is not None and ctx.y_tr is not None

        _log(
            f"Bắt đầu: {req.thuat_toan.upper()} | k={req.k}, PCA d={req.d}, n_mau={req.n_mau}, chuẩn hóa={req.chuan_hoa}, ngoại lai={req.co_ngoai_lai}",
            10,
        )
        if _stop_event.is_set():
            raise InterruptedError("Người dùng đã bấm Dừng.")

        X_nguon = ctx.X_tr
        if req.co_ngoai_lai:
            X_nguon, info_out = tiem_ngoai_lai(
                X_nguon,
                ty_le=TY_LE_NGOAI_LAI,
                he_so=HE_SO_NGOAI_LAI,
                cot=COT_NGOAI_LAI,
                seed=req.seed,
            )
            _log(
                f"Đã tiêm ngoại lai {TY_LE_NGOAI_LAI * 100:.0f}% ({len(info_out['idx'])} hạt, nhân cột {COT_NGOAI_LAI} ×{HE_SO_NGOAI_LAI[0]:.0f}–{HE_SO_NGOAI_LAI[1]:.0f}, seed={req.seed}).",
                22,
            )

        idx_sub = lay_mau_con(ctx.y_tr, n_mau=min(req.n_mau, len(ctx.y_tr)), seed=req.seed)
        y_sub = ctx.y_tr[idx_sub]
        _log(f"Đã lấy mẫu phân tầng {len(idx_sub)} hạt từ tập huấn luyện.", 32)
        if _stop_event.is_set():
            raise InterruptedError("Người dùng đã bấm Dừng.")

        if req.chuan_hoa:
            # Khớp scaler và PCA trên toàn bộ Train, giống experiments/chay.py.
            sc = khop_chuan_hoa(X_nguon)
            Z_nguon = ap_chuan_hoa(sc, X_nguon)
            Z_sub = Z_nguon[idx_sub]
            if req.d < 16:
                pca_m = khop_pca(Z_nguon)
                space_sub = chieu(pca_m, Z_sub, req.d)
                ps_giu = float(np.sum(pca_m["ty_le"][: req.d]) * 100.0)
                _log(f"Đã khớp StandardScaler + PCA tự viết (d={req.d}, giữ {ps_giu:.2f}% phương sai).", 48)
            else:
                space_sub = Z_sub
                _log("Đã khớp StandardScaler trên 16 chiều gốc.", 48)
        else:
            space_sub = X_nguon[idx_sub]
            _log("Cảnh báo: Chạy trên dữ liệu THÔ (chưa chuẩn hóa Z-score).", 48)

        if _stop_event.is_set():
            raise InterruptedError("Người dùng đã bấm Dừng.")

        if req.thuat_toan == "pam":
            _log(f"Đang dựng ma trận khoảng cách {len(space_sub)}×{len(space_sub)} theo khối...", 60)
            D_sub = ma_tran_khoang_cach(space_sub, co_khoi=512)
            if _stop_event.is_set():
                raise InterruptedError("Người dùng đã bấm Dừng.")
            _log("Đang chạy PAM tự viết (pha BUILD + pha SWAP)...", 72)
            res = pam(D_sub, k=req.k)
            nhan = res["nhan"]
            lich_su = [round(float(v), 2) for v in res["lich_su_chi_phi"]]
            _log(f"PAM hội tụ sau {res['n_swap']} bước SWAP (chi phí cuối = {res['chi_phi']:.2f}).", 84)
        else:
            _log(f"Đang chạy K-Means++ tự viết (n_init={N_INIT_KMEANS})...", 70)
            res = kmeans(space_sub, k=req.k, n_init=N_INIT_KMEANS, seed=req.seed)
            nhan = res["nhan"]
            lich_su = [round(float(v), 2) for v in res["lich_su_sse"]]
            _log(f"K-Means hội tụ sau {res['n_iter']} vòng lặp (SSE = {res['sse']:.2f}).", 84)

        if _stop_event.is_set():
            raise InterruptedError("Người dùng đã bấm Dừng.")

        _log("Đang tính ARI, NMI, Hệ số bóng Silhouette & bảng chéo...", 92)
        ari_val = ari(y_sub, nhan)
        nmi_val = nmi(y_sub, nhan)
        _, sil_val = silhouette_theo_khoi(space_sub, nhan, co_khoi=512)
        bc = bang_cheo(y_sub, nhan, ten_lop=ctx.ten_lop)
        prf, giong_mat_cum = _tinh_prf_theo_lop(y_sub, nhan, ctx.ten_lop)

        elapsed = time.perf_counter() - t0
        with _state_lock:
            _train_state["status"] = "completed"
            _train_state["progress"] = 100
            _train_state["elapsed_s"] = round(elapsed, 2)
            _train_state["message"] = f"Hoàn tất trong {elapsed:.2f}s — ARI = {ari_val:.4f}, Silhouette = {sil_val:.4f}."
            _train_state["logs"].append(f"[{time.strftime('%H:%M:%S')}] Hoàn tất trong {elapsed:.2f}s!")
            _train_state["result"] = {
                "ari": round(float(ari_val), 4),
                "nmi": round(float(nmi_val), 4),
                "silhouette": round(float(sil_val), 4),
                "lich_su_chi_phi": lich_su,
                "giong_mat_cum": giong_mat_cum,
                "bang_cheo": {
                    "rows": bc.index.tolist(),
                    "cols": bc.columns.tolist(),
                    "values": bc.values.tolist(),
                },
                "bang_lop": prf,
            }
    except InterruptedError as exc:
        with _state_lock:
            _train_state["status"] = "stopped"
            _train_state["elapsed_s"] = round(time.perf_counter() - t0, 2)
            _train_state["message"] = str(exc)
            _train_state["logs"].append(f"[{time.strftime('%H:%M:%S')}] Đã dừng theo yêu cầu.")
    except Exception as exc:
        with _state_lock:
            _train_state["status"] = "error"
            _train_state["elapsed_s"] = round(time.perf_counter() - t0, 2)
            _train_state["message"] = f"Lỗi huấn luyện: {exc}"
            _train_state["logs"].append(f"[{time.strftime('%H:%M:%S')}] LỖI: {exc}")


@router.post("/train")
def bat_dau_huan_luyen(req: TrainRequest):
    """Khởi chạy một phiên huấn luyện trong luồng nền (mỗi lúc chỉ một phiên)."""
    with _state_lock:
        if _train_state["status"] == "running":
            raise HTTPException(status_code=409, detail="Đang có phiên huấn luyện chạy nền. Vui lòng đợi hoặc bấm Dừng.")
        _stop_event.clear()
        _train_state.update(
            {
                "status": "running",
                "progress": 5,
                "message": "Đã nhận yêu cầu, đang khởi tạo luồng nền...",
                "logs": [f"[{time.strftime('%H:%M:%S')}] Khởi chạy phiên huấn luyện mới."],
                "elapsed_s": 0.0,
                "config": req.model_dump(),
                "result": None,
            }
        )

    th = threading.Thread(target=_chay_nen, args=(req,), daemon=True)
    th.start()
    return {"accepted": True, "status": "running"}


@router.get("/train/status")
def trang_thai_huan_luyen():
    """Tiến độ, nhật ký và kết quả của phiên gần nhất."""
    with _state_lock:
        return dict(_train_state)


@router.post("/train/stop")
def dung_huan_luyen():
    """Báo dừng; luồng nền kiểm tra cờ này giữa các bước."""
    _stop_event.set()
    return {"stopping": True}


if __name__ == "__main__":
    routes = [r.path for r in router.routes]
    print(f"[OK] app/api/huan_luyen.py: trạng thái='{trang_thai_huan_luyen()['status']}', routes={routes}.")
