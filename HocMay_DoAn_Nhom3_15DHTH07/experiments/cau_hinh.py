"""Hạt giống và tham số dùng chung cho toàn bộ thực nghiệm DA-14."""

import io
import sys


def bat_utf8_console():
    """Chuyển stdout/stderr sang UTF-8 để in tiếng Việt trên console Windows."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and (stream.encoding or "").lower() not in ("utf-8", "utf8"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, io.UnsupportedOperation, ValueError):
                pass


bat_utf8_console()

# Hạt giống gốc đặt ở một chỗ duy nhất; 10 lần chạy dùng seed HAT_GIONG..HAT_GIONG+9.
HAT_GIONG = 20262027
SO_LAN_CHAY = 10
TY_LE_KIEM_TRA = 0.2

SEEDS_DAY_DU = [HAT_GIONG + i for i in range(SO_LAN_CHAY)]
SEEDS_NHANH = [HAT_GIONG, HAT_GIONG + 1]

# PAM chạy trên mẫu phân tầng vì ma trận 13.611 x 13.611 float64 cần ~1,48 GB RAM.
N_MAU_DAY_DU = 3000
N_MAU_NHANH = 600

N_INIT_KMEANS = 10
KMEANS_MAX_ITER = 300
KMEANS_TOL = 1e-4
RF_SO_CAY = 200
CV_SO_PHAN = 5
RF_CAC_CHIEU_PCA = (4, 2, 7)
CAC_CHIEU_LUU_MO_HINH = (4, 7, 16)

# Tiêm ngoại lai: 1% số hạt, nhân cột Area lên 8–12 lần.
TY_LE_NGOAI_LAI = 0.01
HE_SO_NGOAI_LAI = (8.0, 12.0)
COT_NGOAI_LAI = "Area"

# Lưới quét: số chiều PCA d, số cụm k (PAM/K-Means) và số nhóm cắt cây Ward.
LUOI_D_TNA = list(range(2, 17))
LUOI_D_TNB = [2, 4, 16]
LUOI_KC_TNB = list(range(2, 17))
LUOI_KC_WARD = list(range(2, 16))
LUOI_KC_NHANH = [2, 4, 7, 10]
CO_MAU_DO_BO_NHO = (1000, 2000, 3000, 5000)
CO_MAU_DO_BO_NHO_NHANH = (500, 1000, 2000)


if __name__ == "__main__":
    print(f"[OK] experiments/cau_hinh.py | HAT_GIONG={HAT_GIONG} | N_MAU={N_MAU_DAY_DU} | Ward k=2..15")
