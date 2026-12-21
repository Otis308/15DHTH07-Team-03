"""Đọc bảng kết quả đã chạy sẵn trong `results/bang/` (`GET /api/results`, `GET /api/results/csv`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
import pandas as pd

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.state import THU_MUC_BANG


router = APIRouter(prefix="/api", tags=["Màn 5 - Kết quả & So sánh"])

BANG_HOP_LE = {
    "bang_truoc_sau": "bang_truoc_sau.csv",
    "bang_chinh_sach": "bang_chinh_sach.csv",
    "bang_phu_ngoai_lai": "bang_phu_ngoai_lai.csv",
    "kiem_dinh_wilcoxon": "kiem_dinh_wilcoxon.csv",
    "phan_lop_moc_tren": "phan_lop_moc_tren.csv",
    "khao_sat_nhom_dac_trung": "khao_sat_nhom_dac_trung.csv",
    "mo_rong_ward_quet_k": "mo_rong_ward_quet_k.csv",
    "mo_rong_ward_7giong": "mo_rong_ward_7giong.csv",
    "mo_rong_ward_bang_cheo": "mo_rong_ward_bang_cheo.csv",
    "bo_nho_ma_tran": "bo_nho_ma_tran.csv",
}


def _doc_csv_records(filename):
    p = THU_MUC_BANG / filename
    if not p.exists():
        return []
    df = pd.read_csv(p)
    # NaN không hợp lệ trong JSON nên đổi thành None.
    return df.where(pd.notnull(df), None).to_dict(orient="records")


@router.get("/results")
def lay_toan_bo_ket_qua():
    """Mọi bảng kết quả trong `results/bang/` (chỉ đọc, không tính lại)."""
    p_bc = THU_MUC_BANG / "bang_cheo_k7.csv"
    if not p_bc.exists():
        raise HTTPException(
            status_code=503,
            detail="Chưa có bảng kết quả trong results/bang/. Hãy chạy: python experiments/chay.py --tat-ca",
        )
    bc_k7 = pd.read_csv(p_bc, index_col=0)
    tep_ward = THU_MUC_BANG / "mo_rong_ward_kiem_chung.json"
    ward_kiem_chung = json.loads(tep_ward.read_text(encoding="utf-8")) if tep_ward.exists() else {}
    return {
        "bang_truoc_sau": _doc_csv_records("bang_truoc_sau.csv"),
        "kiem_dinh_wilcoxon": _doc_csv_records("kiem_dinh_wilcoxon.csv"),
        "phan_lop_moc_tren": _doc_csv_records("phan_lop_moc_tren.csv"),
        "khao_sat_nhom_dac_trung": _doc_csv_records("khao_sat_nhom_dac_trung.csv"),
        "ward_quet_k": _doc_csv_records("mo_rong_ward_quet_k.csv"),
        "ward_7giong": _doc_csv_records("mo_rong_ward_7giong.csv"),
        "ward_kiem_chung": ward_kiem_chung,
        "bo_nho_ma_tran": _doc_csv_records("bo_nho_ma_tran.csv"),
        "bang_cheo_k7": {
            "rows": bc_k7.index.tolist(),
            "cols": bc_k7.columns.tolist(),
            "values": bc_k7.values.tolist(),
        },
    }


@router.get("/results/csv")
def tai_ve_csv(table: str = Query(default="bang_truoc_sau", description="Tên bảng CSV cần tải về")):
    """Tải tệp CSV gốc; chỉ nhận tên bảng trong danh sách cho phép."""
    if table not in BANG_HOP_LE:
        raise HTTPException(status_code=400, detail=f"Bảng không hợp lệ. Chọn một trong: {list(BANG_HOP_LE.keys())}")
    path = THU_MUC_BANG / BANG_HOP_LE[table]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Chưa tìm thấy tệp {path.name}. Hãy chạy experiments/chay.py.")
    return FileResponse(path=str(path), media_type="text/csv", filename=path.name)


if __name__ == "__main__":
    kq = lay_toan_bo_ket_qua()
    print(f"[OK] app/api/ket_qua.py: đã đọc {len(kq['bang_truoc_sau'])} dòng bảng trước-sau từ results/bang/.")
