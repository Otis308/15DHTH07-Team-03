# BÀI TẬP CÁ NHÂN HỌC MÁY — PHẠM HOÀNG MINH — MSSV: 2001240275
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HAT_GIONG = 275
np.random.seed(HAT_GIONG)

THU_MUC = Path(__file__).resolve().parent
TEP_CSV = THU_MUC / "BTCN_2001240275.csv"
KET_QUA = THU_MUC / "ket_qua_2001240275"
KET_QUA.mkdir(exist_ok=True)
print(f"Thư mục lưu kết quả: {KET_QUA.resolve()}", flush=True)

def luu_hinh(ten):
    plt.tight_layout()
    plt.savefig(KET_QUA / ten, dpi=180, bbox_inches="tight")
    plt.close()

# A. Khảo sát dữ liệu
df_goc = pd.read_csv(TEP_CSV)

# Kiểm tra giá trị thiếu và các thống kê cơ bản.
kiem_ke = pd.DataFrame({
    "kieu": df_goc.dtypes.astype(str),
    "khuyet": df_goc.isna().sum(),
    "khuyet_pct": df_goc.isna().mean() * 100,
    "so_gia_tri": df_goc.nunique(),
    "min": df_goc.min(),
    "max": df_goc.max(),
    "mean": df_goc.mean(),
    "median": df_goc.median(),
    "std": df_goc.std(ddof=1),
})

kiem_ke.to_csv(KET_QUA / "kiem_ke.csv", encoding="utf-8-sig", index_label="cot")
# Đếm ngoại lai theo IQR và Z-score.
q1 = df_goc.quantile(0.25)

q3 = df_goc.quantile(0.75)

iqr = q3 - q1

co_iqr = (df_goc < q1 - 1.5 * iqr) | (df_goc > q3 + 1.5 * iqr)

# Đổi độ lệch chuẩn bằng 0 thành NaN để tránh chia cho 0.
do_lech_chuan = df_goc.std(ddof=1).replace(0, np.nan)

co_z = ((df_goc - df_goc.mean()) / do_lech_chuan).abs() > 3

bang_ngoai_lai = pd.DataFrame({
    "IQR": co_iqr.sum(),
    "z_score": co_z.sum(),
    "khac_nhau": (co_iqr != co_z).sum(),
})

bang_ngoai_lai.to_csv(KET_QUA / "ngoai_lai.csv", encoding="utf-8-sig", index_label="cot")

so_dong_trung = int(df_goc.duplicated().sum())

# Bỏ dòng trùng trước khi chia train/test để tránh cùng mẫu ở cả hai tập.
df = df_goc.drop_duplicates().copy()
print(f"A. Dữ liệu: {len(df_goc)} dòng x {df_goc.shape[1]} cột | Trùng: {so_dong_trung} | Còn: {len(df)} dòng")
print(f"   Ngoại lai theo dòng -> IQR: {int(co_iqr.any(axis=1).sum())} dòng | Z>3: {int(co_z.any(axis=1).sum())} dòng")

dem_lop_goc = df_goc["nhan"].value_counts().sort_index()
dem_lop_sach = df["nhan"].value_counts().sort_index()

bang_lop = pd.DataFrame({
    "goc": dem_lop_goc,
    "sau_bo_trung": dem_lop_sach,
    "ty_le_pct": dem_lop_sach / len(df) * 100,
})
bang_lop.to_csv(KET_QUA / "ty_le_lop.csv", encoding="utf-8-sig", index_label="lop")

cot_dac_trung = [c for c in df.columns if c != "nhan"]

ma_tran_r = df[cot_dac_trung].corr()

# Mỗi cặp cột chỉ xét một lần.
cap_r = []
for i, c1 in enumerate(cot_dac_trung):
    for c2 in cot_dac_trung[i + 1:]:
        r = ma_tran_r.loc[c1, c2]
        if abs(r) > 0.9:
            cap_r.append({"cot_1": c1, "cot_2": c2, "r": r, "abs_r": abs(r)})

pd.DataFrame(cap_r).sort_values("abs_r", ascending=False).to_csv(
    KET_QUA / "cap_tuong_quan.csv", index=False, encoding="utf-8-sig"
)

# Vẽ các biểu đồ khám phá dữ liệu.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(2, 2, figsize=(10.2, 8.0))

ty_le = bang_lop["ty_le_pct"]
thanh = ax[0, 0].bar(ty_le.index.astype(str), ty_le, color="#1D6F8A")
for b, val in zip(thanh, ty_le):
    ax[0, 0].text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontsize=8.5)
ax[0, 0].set_ylim(0, 48)
ax[0, 0].set(xlabel="Nhãn chiến lược (1–6)", ylabel="Tỷ lệ mẫu (%)", title="a. Biểu đồ cột: Tỷ lệ 6 lớp nhãn (mất cân bằng)")

v8_theo_lop = df.groupby("nhan")["V8"].mean().sort_index()
ax[0, 1].plot(v8_theo_lop.index.astype(str), v8_theo_lop.values, "o-", lw=2.2, ms=7, color="#D97706")
ax[0, 1].axhline(0, color="#64748B", ls="--", lw=1.0)
for x_lbl, y_val in zip(v8_theo_lop.index.astype(str), v8_theo_lop.values):
    dy = 0.015 if y_val >= 0 else -0.025
    ax[0, 1].text(x_lbl, y_val + dy, f"{y_val:+.3f}", ha="center", fontsize=8.5, fontweight="bold")
ax[0, 1].set_ylim(-0.24, 0.24)
ax[0, 1].grid(True, ls=":", alpha=0.4)
ax[0, 1].set(xlabel="Nhãn chiến lược (1–6)", ylabel="Trung bình V8 (thang chuẩn hóa)", title="b. Biểu đồ đường: Trung bình V8 theo từng lớp")

ax[1, 0].hist(df["V1"], bins=16, color="#0F766E", edgecolor="white")
ax[1, 0].set(xlabel="Giá trị V1 (thang chuẩn hóa CSV)", ylabel="Số dòng (mẫu)", title="c. Biểu đồ phân bố (Histogram): Đặc trưng V1")

r_39_41 = ma_tran_r.loc["V39", "V41"]
ax[1, 1].scatter(df["V39"], df["V41"], s=10, alpha=0.45, color="#1D6F8A")
ax[1, 1].grid(True, ls=":", alpha=0.35)
ax[1, 1].set(
    xlabel="Giá trị V39 (thang chuẩn hóa CSV)",
    ylabel="Giá trị V41 (thang chuẩn hóa CSV)",
    title=f"d. Biểu đồ rải điểm: V39 và V41 (r = {r_39_41:.3f})",
)

luu_hinh("01_kham_pha.png")

# Ma trận tương quan giữa các đặc trưng.
plt.figure(figsize=(10.0, 8.0))
plt.imshow(ma_tran_r, cmap="RdBu_r", vmin=-1, vmax=1)
plt.xticks(range(len(cot_dac_trung)), cot_dac_trung, rotation=90, fontsize=6.5)
plt.yticks(range(len(cot_dac_trung)), cot_dac_trung, fontsize=6.5)
plt.xlabel("Đặc trưng")
plt.ylabel("Đặc trưng")
plt.title("Bản đồ nhiệt hệ số tương quan giữa 48 đặc trưng")
plt.colorbar(label="Hệ số tương quan r")
luu_hinh("02_tuong_quan.png")

# B. Hồi quy dự đoán V8
X_hq = df.drop(columns=["V8", "nhan"])

y_hq = df["V8"]

# Chia dữ liệu trước khi điền thiếu và chuẩn hóa.
X_tr, X_te, y_tr, y_te = train_test_split(X_hq, y_hq, test_size=0.2, random_state=HAT_GIONG)

cv_hq = KFold(n_splits=5, shuffle=True, random_state=HAT_GIONG)

ds_hoi_quy = {"Linear": LinearRegression()}

# Thử các mức alpha cho Ridge và Lasso.
for alpha in [0.1, 1, 10, 100, 1000]:
    ds_hoi_quy[f"Ridge {alpha}"] = Ridge(alpha=alpha)

for alpha in [0.001, 0.01, 0.1]:
    ds_hoi_quy[f"Lasso {alpha}"] = Lasso(alpha=alpha, max_iter=100000, tol=1e-5)

kq_hq = []
du_doan_hq = {}

for ten, mo_hinh in ds_hoi_quy.items():
    # Pipeline chỉ học trung vị và thang đo từ dữ liệu huấn luyện.
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mo_hinh)

    cv = cross_validate(pipe, X_tr, y_tr, cv=cv_hq, scoring="neg_mean_squared_error")

    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    thoi_gian = time.perf_counter() - t0

    y_pred = pipe.predict(X_te)
    du_doan_hq[ten] = y_pred

    # Đổi dấu điểm neg_mean_squared_error rồi lấy căn để tính RMSE.
    mse = mean_squared_error(y_te, y_pred)
    rmse_cv = np.sqrt(-cv["test_score"])
    kq_hq.append([
        ten, mse, np.sqrt(mse), mean_absolute_error(y_te, y_pred),
        r2_score(y_te, y_pred), rmse_cv.mean(), rmse_cv.std(ddof=1),
        int(np.sum(np.abs(pipe[-1].coef_) < 1e-8)), thoi_gian,
    ])

bang_hq = pd.DataFrame(kq_hq, columns=[
    "model", "MSE", "RMSE", "MAE", "R2", "CV_mean", "CV_std", "zero_coefs", "fit_s",
])
bang_hq.to_csv(KET_QUA / "hoi_quy.csv", index=False)

# Chọn mô hình bằng điểm CV, không dùng điểm test.
ten_hq_tot = bang_hq.loc[bang_hq["CV_mean"].idxmin(), "model"]
y_pred_tot = du_doan_hq[ten_hq_tot]
print("\nB. KẾT QUẢ HỒI QUY V8:")
print(bang_hq.drop(columns=["CV_std", "fit_s"]).round(4).to_string(index=False))

# Xem dự đoán và phần dư.
fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.2))

ax[0].scatter(y_te, y_pred_tot, s=14, alpha=0.5, color="#1D6F8A")
g_min = min(y_te.min(), y_pred_tot.min())
g_max = max(y_te.max(), y_pred_tot.max())
ax[0].plot([g_min, g_max], [g_min, g_max], "r--", lw=1.2, label="Đường dự đoán đúng")
ax[0].set(xlabel="V8 thật", ylabel="V8 dự đoán", title=f"a. Giá trị thật và dự đoán ({ten_hq_tot})")
ax[0].legend()

ax[1].scatter(y_pred_tot, y_te - y_pred_tot, s=14, alpha=0.5, color="#1D6F8A")
ax[1].axhline(0, color="red", ls="--", lw=1.2)
ax[1].set(xlabel="V8 dự đoán", ylabel="Phần dư (Thật - Dự đoán)", title=f"b. Biểu đồ phần dư ({ten_hq_tot})")

luu_hinh("03_hoi_quy.png")

# C, D. Phân lớp và kiểm chứng mô hình
X_pl = df.drop(columns="nhan")
y_pl = df["nhan"].astype(int)

# Chia phân tầng để giữ tỷ lệ các lớp.
X_tr_pl, X_te_pl, y_tr_pl, y_te_pl = train_test_split(
    X_pl, y_pl, test_size=0.2, random_state=HAT_GIONG, stratify=y_pl
)

cv_pl = StratifiedKFold(n_splits=5, shuffle=True, random_state=HAT_GIONG)

# Thử các độ sâu của Random Forest bằng CV 5 phần.
muc_do_sau = [1, 2, 4, 6, 15, None]
bang_duong_cong = []
cv_rf = {}

for do_sau in muc_do_sau:
    # Tăng trọng số cho lớp ít mẫu bằng class_weight="balanced".
    rung = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=100, max_depth=do_sau, class_weight="balanced", random_state=HAT_GIONG, n_jobs=1
        ),
    )
    cv = cross_validate(rung, X_tr_pl, y_tr_pl, cv=cv_pl, scoring="f1_macro", return_train_score=True)
    cv_rf[do_sau] = cv
    bang_duong_cong.append([
        str(do_sau), cv["train_score"].mean(), cv["test_score"].mean(),
        cv["test_score"].std(ddof=1), cv["fit_time"].mean(),
    ])

bang_dc = pd.DataFrame(bang_duong_cong, columns=["depth", "train", "CV_mean", "CV_std", "CV_fit_s"])
bang_dc.to_csv(KET_QUA / "duong_cong.csv", index=False)

# Chọn độ sâu theo F1-macro trung bình trên CV.
sau_val = muc_do_sau[bang_dc["CV_mean"].idxmax()]

ten_rf = f"RandomForest depth={sau_val}"
ds_phan_lop = {
    # Chuẩn hóa trước KNN vì mô hình dùng khoảng cách.
    "KNN (k=5, distance)": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5, weights="distance"),
    ),
    ten_rf: make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=100, max_depth=sau_val, class_weight="balanced", random_state=HAT_GIONG, n_jobs=1
        ),
    ),
}

kq_pl = []
chi_tiet_lop = {}
ma_tran_nham = {}
cac_lop = sorted(y_pl.unique())

for ten, pipe in ds_phan_lop.items():
    # Dùng lại điểm CV của Random Forest đã tính ở trên.
    if ten.startswith("KNN"):
        cv = cross_validate(pipe, X_tr_pl, y_tr_pl, cv=cv_pl, scoring="f1_macro")
    else:
        cv = cv_rf[sau_val]

    t0 = time.perf_counter()
    pipe.fit(X_tr_pl, y_tr_pl)
    thoi_gian = time.perf_counter() - t0

    y_pred = pipe.predict(X_te_pl)
    kq_pl.append([
        ten, f1_score(y_te_pl, y_pred, average="macro"), accuracy_score(y_te_pl, y_pred),
        cv["test_score"].mean(), cv["test_score"].std(ddof=1), thoi_gian,
    ])

    ma_tran_nham[ten] = confusion_matrix(y_te_pl, y_pred, labels=cac_lop)
    p, r, f1, _ = precision_recall_fscore_support(y_te_pl, y_pred, labels=cac_lop, zero_division=0)
    chi_tiet_lop[ten] = pd.DataFrame({"lop": cac_lop, "precision": p, "recall": r, "f1": f1}).set_index("lop")

bang_pl = pd.DataFrame(kq_pl, columns=["model", "F1_macro", "accuracy", "CV_mean", "CV_std", "fit_s"])
bang_pl.to_csv(KET_QUA / "phan_lop.csv", index=False)

bang_chi_tiet = pd.DataFrame({
    "KNN_F1": chi_tiet_lop["KNN (k=5, distance)"]["f1"],
    "RF_Precision": chi_tiet_lop[ten_rf]["precision"],
    "RF_Recall": chi_tiet_lop[ten_rf]["recall"],
    "RF_F1": chi_tiet_lop[ten_rf]["f1"],
})
bang_chi_tiet.to_csv(KET_QUA / "chi_tiet_lop.csv", index_label="lop")

print("\nC. KẾT QUẢ PHÂN LỚP (NHAN):")
print(bang_pl.drop(columns="fit_s").round(4).to_string(index=False))

# Ma trận nhầm lẫn: hàng là nhãn thật, cột là nhãn dự đoán.
fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.4))
for truc, (ten, cm) in zip(ax, ma_tran_nham.items()):
    truc.imshow(cm, cmap="Blues")
    for i in range(6):
        for j in range(6):
            mau = "white" if cm[i, j] > cm.max() / 2 else "black"
            truc.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9, color=mau)
    truc.set(
        xticks=range(6), yticks=range(6),
        xticklabels=cac_lop, yticklabels=cac_lop,
        xlabel="Nhãn dự đoán", ylabel="Nhãn thật", title=ten,
    )
luu_hinh("04_nham_lan.png")

# So sánh điểm train và CV theo độ sâu cây.
fig, ax = plt.subplots(figsize=(9.0, 4.6))
x_pos = np.arange(len(muc_do_sau))
ax.plot(x_pos, bang_dc["train"], "o-", lw=2, color="#1D4ED8", label="F1-macro trên tập huấn luyện (Train)")
ax.errorbar(
    x_pos, bang_dc["CV_mean"], yerr=bang_dc["CV_std"],
    fmt="s-", lw=2, capsize=4, color="#D97706", label="F1-macro kiểm định chéo 5 phần (CV ± SD)",
)
ax.axvline(muc_do_sau.index(sau_val), color="#0F766E", ls="--", lw=1.8, label=f"Mức chọn (max_depth={sau_val})")
ax.axvspan(-0.3, 1.35, color="#DBEAFE", alpha=0.35)
ax.axvspan(3.65, 5.3, color="#FEE2E2", alpha=0.35)
ax.text(0.5, 0.62, "Vùng dưới khớp\n(cây quá nông,\nTrain & CV đều thấp)", ha="center", va="center", fontsize=8.8, color="#1E40AF", fontweight="bold")
ax.text(4.5, 0.62, "Vùng quá khớp\n(học thuộc tập ôn,\nTrain >> CV)", ha="center", va="center", fontsize=8.6, color="#991B1B", fontweight="bold")
ax.set(
    xticks=x_pos,
    xticklabels=["1", "2", "4", "6", "15", "Không giới hạn"],
    xlabel="Độ sâu tối đa mỗi cây trong Random Forest (max_depth)",
    ylabel="F1-macro",
    title="Đường cong kiểm chứng Random Forest theo độ sâu cây",
)
ax.set_ylim(0.15, 1.06)
ax.grid(True, ls=":", alpha=0.45)
ax.legend(loc="lower right", fontsize=8.5)
luu_hinh("05_kiem_chung.png")

# Lưu bảng tổng hợp các mô hình.
tong = []
for bang, bai_toan, do_do in [(bang_hq, "Hồi quy", "RMSE"), (bang_pl, "Phân lớp", "F1_macro")]:
    for _, dong in bang.iterrows():
        tong.append([
            dong["model"], bai_toan, do_do.replace("_", "-"), dong[do_do],
            dong["CV_mean"], dong["CV_std"], dong["fit_s"],
        ])
tong = pd.DataFrame(tong, columns=["model", "task", "metric", "test", "CV_mean", "CV_std", "fit_s"])
tong.to_csv(KET_QUA / "tong_hop.csv", index=False)

ten_pl_tot = bang_pl.loc[bang_pl["CV_mean"].idxmax(), "model"]
print(f"\nD. HOÀN TẤT | Hồi quy tốt nhất: {ten_hq_tot} | Phân lớp tốt nhất: {ten_pl_tot}")
print(f"Đã lưu các bảng CSV và biểu đồ vào: {KET_QUA.resolve()}")
