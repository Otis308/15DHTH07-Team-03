"""Máy chủ FastAPI của web minh họa DA-14 (chạy offline).

Chạy: `python app/main.py` trong môi trường đã cài requirements.txt, hoặc bấm CHAY_WEB.bat
hoặc `uvicorn app.main:app --reload`. Tài liệu API: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
import uvicorn

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api import du_doan, du_lieu, giam_chieu, huan_luyen, ket_qua
from app.state import THU_MUC_BANG, ctx
from data.tien_xu_ly import ap_chuan_hoa, khop_chuan_hoa, lay_mau_con, tiem_ngoai_lai
from experiments.cau_hinh import (
    COT_NGOAI_LAI,
    HAT_GIONG,
    HE_SO_NGOAI_LAI,
    N_INIT_KMEANS,
    TY_LE_NGOAI_LAI,
    bat_utf8_console,
)
from experiments.chay import ari
from models.giam_chieu import chieu, khop_pca
from models.khoang_cach import ma_tran_khoang_cach, silhouette_theo_khoi
from models.kmeans import kmeans
from models.pam import pam

bat_utf8_console()


STATIC_DIR = Path(__file__).resolve().parent / "static"

# Cache kết quả gom cụm của Playground theo (k, d, chuan_hoa, co_ngoai_lai, n_sample).
_m6_cache_lock = threading.Lock()
_m6_cluster_cache = {}


class Screen6ClusterRequest(BaseModel):
    k: int = Field(default=7, ge=2, le=12, description="Số cụm k")
    d: int = Field(default=16, ge=2, le=16, description="Số chiều PCA d (16 = đủ không gian gốc)")
    chuan_hoa: bool = Field(default=True, description="Bật/tắt chuẩn hóa Z-score")
    co_ngoai_lai: bool = Field(default=False, description="Bật/tắt tiêm 1% ngoại lai vào cột Area")
    n_sample: int = Field(default=3000, ge=500, le=3000, description="Số hạt hiển thị trên canvas (< 5.000)")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ctx.nap_neu_can()
    yield


app = FastAPI(
    title="DA-14 · Bảy giống đậu khô — Tâm trung bình hay Medoid?",
    description=(
        "Ứng dụng minh họa nghiên cứu học không giám sát (K-Medoids PAM vs K-Means + PCA-SVD) "
        "trên bộ dữ liệu 13.611 hạt đậu khô (UCI Dry Bean). Tự sinh tài liệu tại /docs."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(du_lieu.router)
app.include_router(du_doan.router)
app.include_router(huan_luyen.router)
app.include_router(giam_chieu.router)
app.include_router(ket_qua.router)


@app.get("/api/health", tags=["Hệ thống"])
def kiem_tra_suc_khoe():
    ctx.nap_neu_can()
    so_mau = len(ctx.X_all) if ctx.X_all is not None else 0
    return {
        "status": "ok",
        "da_nap_mo_hinh": ctx.da_nap,
        "so_mau": int(so_mau),
    }


@app.get("/api/screen6_data", tags=["Màn 6 - Đặc thù DA-14"])
def lay_du_lieu_man_6(n_sample: int = Query(default=3000, ge=500, le=3000)):
    """Mẫu phân tầng lấy từ tập Train (không dùng Test) để vẽ Playground."""
    ctx.nap_neu_can()
    assert ctx.X_tr is not None and ctx.y_tr is not None and ctx.Z_tr is not None and ctx.P_tr is not None

    idx = lay_mau_con(ctx.y_tr, n_mau=min(int(n_sample), len(ctx.y_tr)), seed=HAT_GIONG)
    X_sub = ctx.X_tr[idx]
    y_sub = ctx.y_tr[idx]
    P_sub = ctx.P_tr[idx]

    beans = []
    for i in range(len(idx)):
        features = {col: round(float(X_sub[i, j]), 6) for j, col in enumerate(ctx.ten_cot)}
        beans.append({
            "id": int(idx[i]),
            "variety": str(y_sub[i]),
            "varietyLabel": str(y_sub[i]).capitalize(),
            "features": features,
            "pc": [round(float(P_sub[i, 0]), 4), round(float(P_sub[i, 1]), 4)],
        })

    bench_path = THU_MUC_BANG / "benchmark_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}
    tong_goc = len(ctx.X_all) if ctx.X_all is not None else 0

    return {
        "tong_goc": int(tong_goc),
        "tong_train": int(len(ctx.X_tr)),
        "so_diem_hien_thi": len(beans),
        "beans": beans,
        "benchmarkTable": bench,
    }


def _chay_gom_cum_man_6(req):
    """Chạy thật K-Means++ và PAM tự viết trên mẫu Playground theo tham số người dùng chọn."""
    ctx.nap_neu_can()
    assert ctx.X_tr is not None and ctx.y_tr is not None and ctx.P_tr is not None

    cache_key = (int(req.k), int(req.d), bool(req.chuan_hoa), bool(req.co_ngoai_lai), int(req.n_sample))
    with _m6_cache_lock:
        if cache_key in _m6_cluster_cache:
            return _m6_cluster_cache[cache_key]

    # Cùng mẫu con với /api/screen6_data để chỉ số điểm khớp với canvas.
    idx_disp = lay_mau_con(ctx.y_tr, n_mau=min(int(req.n_sample), len(ctx.y_tr)), seed=HAT_GIONG)
    X_nguon = ctx.X_tr.copy()
    is_outlier_disp = np.zeros(len(idx_disp), dtype=bool)

    if req.co_ngoai_lai:
        X_nguon, info_out = tiem_ngoai_lai(
            X_nguon,
            ty_le=TY_LE_NGOAI_LAI,
            he_so=HE_SO_NGOAI_LAI,
            cot=COT_NGOAI_LAI,
            seed=HAT_GIONG,
        )
        out_set = set(info_out["idx"])
        for vi_tri, i in enumerate(idx_disp):
            is_outlier_disp[vi_tri] = int(i) in out_set

    # Scaler và PCA khớp lại trên toàn bộ Train (đã tiêm ngoại lai nếu bật).
    if req.chuan_hoa:
        sc = khop_chuan_hoa(X_nguon)
        Z_nguon = ap_chuan_hoa(sc, X_nguon)
        if req.d < 16:
            pca_m = khop_pca(Z_nguon)
            space_all = chieu(pca_m, Z_nguon, req.d)
        else:
            space_all = Z_nguon
    else:
        # Dữ liệu thô 16 cột: Area lớn hơn Solidity hàng trăm nghìn lần nên lấn át khoảng cách.
        space_all = X_nguon

    space_disp = space_all[idx_disp]
    y_disp = ctx.y_tr[idx_disp]

    # Tọa độ vẽ luôn dùng trục PCA đã lưu, để so được tâm (+) trước/sau khi tiêm ngoại lai.
    if req.co_ngoai_lai:
        X_hien_thi = X_nguon[idx_disp]
        Z_hien_thi = ap_chuan_hoa(ctx.scaler, X_hien_thi)
        coords_2d = chieu(ctx.pca_mh, Z_hien_thi, 2)
    else:
        coords_2d = ctx.P_tr[idx_disp, :2]

    res_km = kmeans(space_disp, k=req.k, n_init=N_INIT_KMEANS, seed=HAT_GIONG)
    km_assign = res_km["nhan"]

    # Vị trí vẽ của tâm K-Means = trung bình tọa độ 2D các điểm trong cụm.
    km_centroids_2d = []
    for c in range(req.k):
        mask = km_assign == c
        if np.any(mask):
            km_centroids_2d.append(
                {
                    "x": round(float(np.mean(coords_2d[mask, 0])), 4),
                    "y": round(float(np.mean(coords_2d[mask, 1])), 4),
                }
            )
        else:
            km_centroids_2d.append({"x": 0.0, "y": 0.0})

    D_pam = ma_tran_khoang_cach(space_disp, co_khoi=1024)
    res_pam = pam(D_pam, k=req.k)
    med_local_in_disp = [int(m) for m in res_pam["medoid"]]
    med_assign = res_pam["nhan"]

    ari_km = float(ari(y_disp, km_assign))
    ari_med = float(ari(y_disp, med_assign))
    _, sil_km = silhouette_theo_khoi(space_disp, km_assign, co_khoi=512)
    _, sil_med = silhouette_theo_khoi(space_disp, med_assign, co_khoi=512)

    payload = {
        "k": int(req.k),
        "d": int(req.d),
        "chuan_hoa": bool(req.chuan_hoa),
        "co_ngoai_lai": bool(req.co_ngoai_lai),
        "n_diem": int(len(idx_disp)),
        "n_pam_fit": int(len(space_disp)),
        "n_swap_pam": int(res_pam["n_swap"]),
        "is_outlier": is_outlier_disp.tolist(),
        "km_assign": km_assign.tolist(),
        "km_centroids_2d": km_centroids_2d,
        "med_assign": med_assign.tolist(),
        "med_indices": med_local_in_disp,
        "ari_km": round(ari_km, 4),
        "ari_med": round(ari_med, 4),
        "sil_km": round(float(sil_km), 4),
        "sil_med": round(float(sil_med), 4),
    }

    with _m6_cache_lock:
        if len(_m6_cluster_cache) > 64:
            _m6_cluster_cache.clear()
        _m6_cluster_cache[cache_key] = payload
    return payload


@app.post("/api/screen6/cluster", tags=["Màn 6 - Đặc thù DA-14"])
def chay_man_6_that(req: Screen6ClusterRequest):
    return _chay_gom_cum_man_6(req)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def trang_chu():
    return FileResponse(str(STATIC_DIR / "index.html"))


def _kiem_tra_server_da14(host, port, timeout=0.6):
    """True nếu cổng này đang chạy sẵn đúng máy chủ DA-14."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=timeout) as resp:
            if resp.status != 200:
                return False
            du_lieu = json.loads(resp.read().decode("utf-8"))
            return du_lieu.get("status") == "ok" and "so_mau" in du_lieu
    except (OSError, urllib.error.URLError, ValueError):
        return False


def _chon_cong_kha_dung(host, cong_mac_dinh=8000):
    """Dùng cổng mặc định nếu trống, không thì thử lần lượt 10 cổng kế tiếp."""
    for port in range(cong_mac_dinh, cong_mac_dinh + 11):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    return cong_mac_dinh


def _doi_va_mo_trinh_duyet(url, host, port, timeout_s=20.0):
    """Chờ máy chủ sẵn sàng rồi mới mở một tab trình duyệt."""
    han = time.monotonic() + timeout_s
    while time.monotonic() < han:
        if _kiem_tra_server_da14(host, port, timeout=0.5):
            webbrowser.open(url, new=2)
            return
        time.sleep(0.25)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Khoi chay ung dung web DA-14")
    parser.add_argument("--port", type=int, default=8000, help="Cong HTTP (mac dinh 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Khong tu dong mo trinh duyet")
    args, _ = parser.parse_known_args()

    host = "127.0.0.1"
    tu_mo = (not args.no_browser) and (os.environ.get("DA14_NO_BROWSER") != "1")

    if _kiem_tra_server_da14(host, args.port):
        url = f"http://{host}:{args.port}"
        print(f"Ung dung web DA-14 dang chay san tai: {url}")
        if tu_mo:
            webbrowser.open(url, new=2)
        sys.exit(0)

    cong = _chon_cong_kha_dung(host, args.port)
    url = f"http://{host}:{cong}"
    print(f"Dang khoi chay ung dung web DA-14 tai: {url}")
    print(f"Tai lieu API (Swagger UI):             {url}/docs")

    if tu_mo:
        threading.Thread(
            target=_doi_va_mo_trinh_duyet,
            args=(url, host, cong),
            daemon=True,
        ).start()

    try:
        uvicorn.run("app.main:app", host=host, port=cong, reload=True)
    except KeyboardInterrupt:
        pass
