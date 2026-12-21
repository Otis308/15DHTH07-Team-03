import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler

# Global styling with Vietnamese font support on Windows
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 220
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

sns.set_style("whitegrid", {"grid.color": "#E6E6E6", "grid.linestyle": "--"})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CACHE = os.path.join(SCRIPT_DIR, "data_cache")
OUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Load data & cached experiment results
d = fetch_openml("letter", version=1, as_frame=True, parser="auto", data_home=DATA_CACHE)
X = d.data.copy()
y = d.target.astype(str).copy()
cols = list(X.columns)

inv_df = pd.read_csv(os.path.join(OUT_DIR, "inventory.csv"))
corr = pd.read_csv(os.path.join(OUT_DIR, "correlation_matrix.csv"), index_col=0)
feat_rank = pd.read_csv(os.path.join(OUT_DIR, "feature_ranking.csv"))
clf_df = pd.read_csv(os.path.join(OUT_DIR, "classification_cv_results.csv"))
pc_svm = pd.read_csv(os.path.join(OUT_DIR, "per_class_SVM_RBF_C10.csv"))
pc_lr = pd.read_csv(os.path.join(OUT_DIR, "per_class_LogisticRegression.csv"))
cm_svm = np.load(os.path.join(OUT_DIR, "cm_SVM_RBF_C10.npy"))
cm_rf = np.load(os.path.join(OUT_DIR, "cm_RandomForest.npy"))
vc_knn = pd.read_csv(os.path.join(OUT_DIR, "val_curve_knn.csv"))
vc_rf = pd.read_csv(os.path.join(OUT_DIR, "val_curve_rf.csv"))
vc_svm = pd.read_csv(os.path.join(OUT_DIR, "val_curve_svm.csv"))
km_df = pd.read_csv(os.path.join(OUT_DIR, "clustering_kmeans_sweep.csv"))
agg_df = pd.read_csv(os.path.join(OUT_DIR, "clustering_agg_sweep.csv"))
gmm_df = pd.read_csv(os.path.join(OUT_DIR, "clustering_gmm_sweep.csv"))
ct10 = pd.read_csv(os.path.join(OUT_DIR, "kmeans_k10_crosstab.csv"), index_col=0)
centroids_std = pd.read_csv(os.path.join(OUT_DIR, "letter_centroids_std.csv"), index_col=0)
centroids_raw = pd.read_csv(os.path.join(OUT_DIR, "letter_centroids_raw.csv"), index_col=0)

classes = sorted(y.unique())

# ==============================================================================
# FIG 1: Class Distribution (Bar Chart)
# ==============================================================================
fig, ax = plt.subplots(figsize=(10.5, 4.3))
counts = y.value_counts().sort_index()
colors = ["#1E4E79" if (c not in ["U", "H", "Z"]) else ("#D9534F" if c in ["H", "Z"] else "#2E8B57") for c in counts.index]
bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="#FFFFFF", linewidth=0.8, width=0.75)
mean_cnt = counts.mean()
ax.axhline(mean_cnt, color="#E67E22", linestyle="--", linewidth=1.6, label=f"Trung bình: {mean_cnt:.1f} mẫu (3,85%)")
for bar, v in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 9, str(v), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#222222")
ax.set_ylim(0, 910)
ax.set_xlabel("Nhãn lớp chữ cái in hoa (26 lớp: A – Z)", fontsize=10, fontweight="bold")
ax.set_ylabel("Số lượng mẫu (ảnh)", fontsize=10, fontweight="bold")
ax.set_title("Phân bố số lượng mẫu theo 26 lớp chữ cái trong bộ dữ liệu UCI Letter (N = 20.000)", fontsize=11.5, fontweight="bold", pad=10)
# Legend patches
p_max = mpatches.Patch(color="#2E8B57", label="Nhiều nhất: U (813 mẫu, 4,07%)")
p_min = mpatches.Patch(color="#D9534F", label="Ít nhất: H, Z (734 mẫu, 3,67%)")
p_oth = mpatches.Patch(color="#1E4E79", label="Các lớp còn lại (tỉ lệ lệch max/min = 1,11)")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles=[handles[0], p_max, p_min, p_oth], loc="lower center", ncol=2, frameon=True, fontsize=8.5, facecolor="white", framealpha=0.95)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig01_class_distribution.png"))
plt.close()

# ==============================================================================
# FIG 2: Histograms + KDE of 8 representative features (2x4)
# ==============================================================================
rep_feats = [
    ("x-box", "Vị trí ngang hộp bao (x-box)"),
    ("width", "Chiều rộng hộp bao (width)"),
    ("onpix", "Số điểm ảnh bật (onpix)"),
    ("y-bar", "Trọng tâm dọc (y-bar)"),
    ("x2bar", "Phương sai ngang (x2bar)"),
    ("x2ybr", "Mô-men x²·y trên/dưới (x2ybr)"),
    ("x-ege", "Số cạnh cắt ngang (x-ege)"),
    ("y-ege", "Số cạnh cắt dọc (y-ege)"),
]
fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.4))
palette_h = ["#2B6CB0", "#2B6CB0", "#2B6CB0", "#2F855A", "#2F855A", "#C05621", "#9B2C2C", "#9B2C2C"]
for ax, (col, title), color in zip(axes.flat, rep_feats, palette_h):
    vals = X[col]
    bins = np.arange(-0.5, 16.5, 1.0)
    ax.hist(vals, bins=bins, color=color, alpha=0.72, edgecolor="white", linewidth=0.6)
    ax.axvline(vals.mean(), color="#111111", linestyle="--", linewidth=1.2, label=f"TB={vals.mean():.1f}")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("Giá trị chuẩn hóa (0–15)", fontsize=8)
    ax.set_ylabel("Số lượng mẫu (ảnh)", fontsize=8)
    ax.set_xticks([0, 3, 6, 9, 12, 15])
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)
fig.suptitle("Biểu đồ tần suất (Histogram) của 8 đặc trưng đại diện cho 3 nhóm hình học", fontsize=11.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(FIG_DIR, "fig02_feature_histograms.png"))
plt.close()

# ==============================================================================
# FIG 3: Boxplot of all 16 features
# ==============================================================================
fig, ax = plt.subplots(figsize=(11.0, 4.6))
bp = ax.boxplot(
    [X[c].values for c in cols],
    tick_labels=cols,
    patch_artist=True,
    flierprops=dict(marker="o", markersize=2.2, alpha=0.35, markerfacecolor="#D9534F", markeredgecolor="none"),
    medianprops=dict(color="#111111", linewidth=1.6),
    whiskerprops=dict(color="#555555", linewidth=1.0),
    capprops=dict(color="#555555", linewidth=1.0),
)
group_colors = (["#6BAED6"] * 5) + (["#74C476"] * 7) + (["#FD8D3C"] * 4)
for patch, c in zip(bp["boxes"], group_colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.85)
    patch.set_edgecolor("#333333")
ax.set_xlabel("16 đặc trưng thống kê hình học của ảnh chữ cái", fontsize=10, fontweight="bold")
ax.set_ylabel("Giá trị đặc trưng (thang nguyên 0–15)", fontsize=10, fontweight="bold")
ax.set_title("Biểu đồ hộp (Boxplot) phân bố và điểm ngoài ngưỡng 1,5×IQR của 16 đặc trưng", fontsize=11.5, fontweight="bold", pad=10)
ax.set_ylim(-0.8, 16.5)
plt.xticks(rotation=30, ha="right", fontsize=8.8)
# Annotate xegvy
ax.annotate("xegvy: IQR hẹp [8–9]\n→ 20,14% bị gắn cờ IQR\n(nhưng là đặc trưng hợp lệ)",
            xy=(14, 13.5), xytext=(9.8, 14.3),
            arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.2),
            fontsize=8, fontweight="bold", color="#B22222",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F5", ec="#B22222", lw=0.8))
p1 = mpatches.Patch(color="#6BAED6", label="Nhóm hộp bao & mật độ (5 cột)")
p2 = mpatches.Patch(color="#74C476", label="Nhóm mô-men thống kê (7 cột)")
p3 = mpatches.Patch(color="#FD8D3C", label="Nhóm đếm cạnh & tương quan cạnh (4 cột)")
ax.legend(handles=[p1, p2, p3], loc="lower left", ncol=3, fontsize=8.3, frameon=True, facecolor="white")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig03_feature_boxplots.png"))
plt.close()

# ==============================================================================
# FIG 4: Violin plot of top 4 discriminative features across 8 contrasting letters
# ==============================================================================
sel_letters = ["I", "L", "A", "T", "E", "O", "M", "W"]
df_sub_v = X[y.isin(sel_letters)].copy()
df_sub_v["class"] = y[y.isin(sel_letters)].values
top4_v = [
    ("x-ege", "x-ege (Số cạnh cắt ngang — đơn vị: 0–15)"),
    ("x2ybr", "x2ybr (Mô-men x²·y trên/dưới — đơn vị: 0–15)"),
    ("y-ege", "y-ege (Số cạnh cắt dọc — đơn vị: 0–15)"),
    ("xy2br", "xy2br (Mô-men x·y² trái/phải — đơn vị: 0–15)"),
]
fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.2))
pal8 = sns.color_palette("Set2", len(sel_letters))
for ax, (feat, ylabel) in zip(axes.flat, top4_v):
    sns.violinplot(data=df_sub_v, x="class", y=feat, order=sel_letters, hue="class", palette=pal8, legend=False, ax=ax, inner="quartile", linewidth=0.9, cut=0)
    ax.set_xlabel("Chữ cái đại diện (8 hình thái đối lập)", fontsize=9, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold")
    ax.set_ylim(-0.5, 15.8)
    ax.tick_params(labelsize=8.5)
fig.suptitle("Biểu đồ Violin: Phân bố 4 đặc trưng phân biệt mạnh nhất trên 8 chữ cái hình thái đối lập", fontsize=11.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(FIG_DIR, "fig04_violin_geometric.png"))
plt.close()

# ==============================================================================
# FIG 5: MANDATORY 2D Scatter Plot of Best 2 Features (x-ege vs x2ybr) + Ranking
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.4), gridspec_kw={"width_ratios": [1.85, 1.0]})

# 26 distinct colors using tab20 + Dark2
cmap26 = list(plt.cm.tab20.colors) + list(plt.cm.Set1.colors[:6])
rng = np.random.RandomState(RANDOM_STATE)
# Plot stratified subsample (3500 points) with tiny jitter so discrete integer grid doesn't hide density, PLUS exact centroids of ALL 20,000 points
idx_plot = rng.choice(len(X), size=4500, replace=False)
xj = X["x-ege"].values[idx_plot] + rng.uniform(-0.33, 0.33, size=len(idx_plot))
yj = X["x2ybr"].values[idx_plot] + rng.uniform(-0.33, 0.33, size=len(idx_plot))
yc = y.values[idx_plot]

for i, ch in enumerate(classes):
    m = yc == ch
    ax1.scatter(xj[m], yj[m], s=9, alpha=0.30, color=cmap26[i], edgecolors="none")

# Plot centroids (full 20,000 samples) with crisp letter labels
for i, ch in enumerate(classes):
    cx = centroids_raw.loc[ch, "x-ege"]
    cy = centroids_raw.loc[ch, "x2ybr"]
    ax1.scatter(cx, cy, s=110, color=cmap26[i], edgecolor="#111111", linewidth=1.1, zorder=5)
    # Small manual nudge for very close centroids to prevent text overlap
    dx, dy = 0.0, 0.0
    if ch == "B": dx, dy = -0.35, -0.35
    elif ch == "D": dx, dy = 0.35, -0.25
    elif ch == "O": dx, dy = 0.35, 0.25
    elif ch == "H": dx, dy = -0.35, 0.30
    elif ch == "E": dx, dy = -0.30, 0.35
    elif ch == "S": dx, dy = 0.32, 0.05
    elif ch == "Z": dx, dy = -0.32, -0.20
    elif ch == "C": dx, dy = -0.25, 0.32
    elif ch == "G": dx, dy = 0.28, -0.30
    elif ch == "K": dx, dy = 0.30, 0.25
    elif ch == "R": dx, dy = -0.25, -0.35
    elif ch == "N": dx, dy = 0.28, 0.30
    elif ch == "U": dx, dy = -0.28, 0.30
    ax1.text(cx + dx, cy + dy, ch, fontsize=8.5, fontweight="bold", ha="center", va="center",
             color="#111111", zorder=6,
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=cmap26[i], alpha=0.88, lw=0.9))

ax1.set_xlabel("x-ege: Số cạnh cắt ngang trung bình (thang 0–15, r = 0,054 với x2ybr)", fontsize=9.5, fontweight="bold")
ax1.set_ylabel("x2ybr: Mô-men x²·y đo độ rộng trên/dưới (thang 0–15)", fontsize=9.5, fontweight="bold")
ax1.set_title("Biểu đồ phân tán 2D của 2 đặc trưng phân biệt tốt nhất (kèm tâm 26 lớp)", fontsize=10.5, fontweight="bold")
ax1.set_xlim(-0.7, 14.8)
ax1.set_ylim(-0.7, 15.2)
ax1.annotate("Rộng đỉnh, nhọn đáy\n(T, V, Y)", xy=(3.0, 11.1), xytext=(6.2, 13.4),
             arrowprops=dict(arrowstyle="->", color="#2B6CB0", lw=1.1), fontsize=8, fontweight="bold", color="#2B6CB0",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EBF8FF", ec="#2B6CB0", lw=0.7))
ax1.annotate("Nhiều nét dọc\n(M, W)", xy=(8.0, 6.8), xytext=(9.5, 9.8),
             arrowprops=dict(arrowstyle="->", color="#2F855A", lw=1.1), fontsize=8, fontweight="bold", color="#2F855A",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F0FFF4", ec="#2F855A", lw=0.7))
ax1.annotate("Rộng đáy (A, L)", xy=(1.8, 2.4), xytext=(4.8, 0.8),
             arrowprops=dict(arrowstyle="->", color="#C05621", lw=1.1), fontsize=8, fontweight="bold", color="#C05621",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFFAF0", ec="#C05621", lw=0.7))
ax1.annotate("Vùng chồng lấn dày đặc\n(B, D, E, G, H, K, O, Q, R, S)", xy=(3.3, 6.2), xytext=(6.8, 3.0),
             arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.1), fontsize=8, fontweight="bold", color="#B22222",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#B22222", lw=0.7))

# Right panel: Feature importance justification (normalized ANOVA F, MI, RF Imp)
fr_sorted = feat_rank.copy()
fr_sorted["anova_norm"] = fr_sorted["anova_f"] / fr_sorted["anova_f"].max()
fr_sorted["mi_norm"] = fr_sorted["mutual_info"] / fr_sorted["mutual_info"].max()
fr_sorted["rf_norm"] = fr_sorted["rf_importance"] / fr_sorted["rf_importance"].max()
fr_sorted["avg_score"] = (fr_sorted["anova_norm"] + fr_sorted["mi_norm"] + fr_sorted["rf_norm"]) / 3.0
fr_sorted = fr_sorted.sort_values("avg_score", ascending=True)

y_pos = np.arange(len(fr_sorted))
h = 0.26
ax2.barh(y_pos + h, fr_sorted["anova_norm"], height=h, color="#3182CE", label="ANOVA F (chuẩn hóa)")
ax2.barh(y_pos, fr_sorted["mi_norm"], height=h, color="#38A169", label="Mutual Info (chuẩn hóa)")
ax2.barh(y_pos - h, fr_sorted["rf_norm"], height=h, color="#DD6B20", label="RF Importance (chuẩn hóa)")
ax2.set_yticks(y_pos)
yticklabels = [f"* {f} (Chọn)" if f in ["x-ege", "x2ybr"] else f for f in fr_sorted["feature"]]
ax2.set_yticklabels(yticklabels, fontsize=8.3, fontweight="bold")
for tick_label in ax2.get_yticklabels():
    if "(Chọn)" in tick_label.get_text():
        tick_label.set_color("#B22222")
ax2.set_xlabel("Điểm phân biệt chuẩn hóa (0 – 1)", fontsize=9, fontweight="bold")
ax2.set_title("Căn cứ định lượng chọn (x-ege, x2ybr)", fontsize=10.2, fontweight="bold")
ax2.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")
ax2.set_xlim(0, 1.08)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig05_scatter_2d_best_features.png"))
plt.close()

# ==============================================================================
# FIG 6: Correlation Matrix Heatmap (16x16)
# ==============================================================================
fig, ax = plt.subplots(figsize=(9.8, 8.0))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.85, vmax=0.90,
    square=True, linewidths=0.5, cbar_kws={"shrink": 0.78, "label": "Hệ số tương quan Pearson (r)"},
    annot_kws={"size": 7.5}, ax=ax
)
ax.set_title("Ma trận tương quan Pearson của 16 đặc trưng (0 cặp vượt ngưỡng |r| > 0,90; cao nhất r = 0,85)", fontsize=10.8, fontweight="bold", pad=12)
ax.set_xlabel("Đặc trưng thống kê hình học", fontsize=9.5, fontweight="bold")
ax.set_ylabel("Đặc trưng thống kê hình học", fontsize=9.5, fontweight="bold")
plt.xticks(rotation=35, ha="right", fontsize=8.5)
plt.yticks(rotation=0, fontsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig06_correlation_heatmap.png"))
plt.close()

# ==============================================================================
# FIG 7: Classification Model Comparison (Accuracy/Macro-F1 ± std & Fit/Pred Time)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})
clf_plot = clf_df.sort_values("acc_mean", ascending=True).reset_index(drop=True)
short_names = [
    m.replace("LogisticRegression", "Logistic Reg.\n(Tuyến tính)")
     .replace("KNN (k=3, dist)", "KNN (k=3, dist)\n(Khoảng cách)")
     .replace("RandomForest", "Random Forest\n(Cây / Bagging)")
     .replace("HistGradientBoosting", "HistGradBoost\n(Boosting)")
     .replace("SVM (RBF, C=10)", "SVM (RBF, C=10)\n(Biên cực đại)")
    for m in clf_plot["model"]
]
y_idx = np.arange(len(clf_plot))
h = 0.34
b1 = ax1.barh(y_idx + h/2, clf_plot["acc_mean"]*100, xerr=clf_plot["acc_std"]*100, height=h, color="#1F77B4", capsize=3.5, label="Accuracy (%) ± SD")
b2 = ax1.barh(y_idx - h/2, clf_plot["macro_f1_mean"]*100, xerr=clf_plot["macro_f1_std"]*100, height=h, color="#2CA02C", capsize=3.5, label="Macro-F1 (%) ± SD")
for i, row in clf_plot.iterrows():
    ax1.text(row["acc_mean"]*100 + row["acc_std"]*100 + 0.5, i + h/2, f"{row['acc_mean']*100:.2f}±{row['acc_std']*100:.2f}%", va="center", fontsize=7.8, fontweight="bold", color="#1F77B4")
    ax1.text(row["macro_f1_mean"]*100 + row["macro_f1_std"]*100 + 0.5, i - h/2, f"{row['macro_f1_mean']*100:.2f}±{row['macro_f1_std']*100:.2f}%", va="center", fontsize=7.8, color="#227722")
ax1.set_yticks(y_idx)
ax1.set_yticklabels(short_names, fontsize=8.5, fontweight="bold")
ax1.set_xlim(65, 106)
ax1.set_xlabel("Điểm kiểm định chéo 5-fold phân tầng (%)", fontsize=9.5, fontweight="bold")
ax1.set_title("(a) Hiệu năng phân lớp (Trung bình ± Độ lệch chuẩn)", fontsize=10.3, fontweight="bold")
ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

# Right panel: Fit & Predict time per fold
ax2.barh(y_idx + h/2, clf_plot["fit_time_mean"], xerr=clf_plot["fit_time_std"], height=h, color="#E67E22", capsize=3, label="Thời gian huấn luyện / fold (giây)")
ax2.barh(y_idx - h/2, clf_plot["pred_time_mean"], xerr=clf_plot["pred_time_std"], height=h, color="#8E44AD", capsize=3, label="Thời gian dự đoán / fold (giây)")
for i, row in clf_plot.iterrows():
    ax2.text(row["fit_time_mean"] + row["fit_time_std"] + 0.12, i + h/2, f"{row['fit_time_mean']:.2f}s", va="center", fontsize=7.8, fontweight="bold", color="#B95C0E")
    ax2.text(row["pred_time_mean"] + row["pred_time_std"] + 0.12, i - h/2, f"{row['pred_time_mean']:.2f}s", va="center", fontsize=7.8, color="#6C3483")
ax2.set_yticks(y_idx)
ax2.set_yticklabels([""]*len(clf_plot))
ax2.set_xlim(0, 7.6)
ax2.set_xlabel("Thời gian trung bình mỗi fold (giây)", fontsize=9.5, fontweight="bold")
ax2.set_title("(b) Chi phí thời gian huấn luyện & dự đoán", fontsize=10.3, fontweight="bold")
ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

fig.suptitle("So sánh 5 họ thuật toán phân lớp trên 5-fold Stratified Cross-Validation (N = 20.000)", fontsize=11.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(FIG_DIR, "fig07_classification_comparison.png"))
plt.close()

# ==============================================================================
# FIG 8: Validation Curves (3 panels: KNN k, RF max_depth, SVM C)
# ==============================================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.3))

# Panel 1: KNN n_neighbors
ax1.plot(vc_knn["k"], vc_knn["train_mean"]*100, "o-", color="#1F77B4", lw=1.8, ms=4.5, label="Huấn luyện (Train)")
ax1.fill_between(vc_knn["k"], (vc_knn["train_mean"]-vc_knn["train_std"])*100, (vc_knn["train_mean"]+vc_knn["train_std"])*100, color="#1F77B4", alpha=0.15)
ax1.plot(vc_knn["k"], vc_knn["val_mean"]*100, "s-", color="#D62728", lw=1.8, ms=4.5, label="Kiểm chứng (5-fold CV)")
ax1.fill_between(vc_knn["k"], (vc_knn["val_mean"]-vc_knn["val_std"])*100, (vc_knn["val_mean"]+vc_knn["val_std"])*100, color="#D62728", alpha=0.15)
ax1.axvspan(0.5, 2.2, color="#FADBD8", alpha=0.35)
ax1.axvspan(15, 62, color="#D6EAF8", alpha=0.35)
ax1.annotate("Quá khớp nhẹ\n(k=1: Train=100%)", xy=(1.0, 95.3), xytext=(5.5, 90.8),
             arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.1),
             fontsize=7.3, color="#922B21", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F5", ec="#922B21", lw=0.6))
ax1.text(39, 96.8, "Vùng dưới khớp\n(k lớn → biên mờ)", fontsize=7.6, color="#1B4F72", fontweight="bold", ha="center")
ax1.set_xlabel("Số láng giềng k (đơn vị: mẫu)", fontsize=8.8, fontweight="bold")
ax1.set_ylabel("Độ chính xác Accuracy (%)", fontsize=8.8, fontweight="bold")
ax1.set_title("(a) KNN (weights='uniform')", fontsize=9.8, fontweight="bold")
ax1.set_ylim(85, 101.5)
ax1.legend(loc="lower left", fontsize=7.5)

# Panel 2: RF max_depth
ax2.plot(vc_rf["max_depth"], vc_rf["train_mean"]*100, "o-", color="#1F77B4", lw=1.8, ms=4.5, label="Huấn luyện (Train)")
ax2.fill_between(vc_rf["max_depth"], (vc_rf["train_mean"]-vc_rf["train_std"])*100, (vc_rf["train_mean"]+vc_rf["train_std"])*100, color="#1F77B4", alpha=0.15)
ax2.plot(vc_rf["max_depth"], vc_rf["val_mean"]*100, "s-", color="#D62728", lw=1.8, ms=4.5, label="Kiểm chứng (5-fold CV)")
ax2.fill_between(vc_rf["max_depth"], (vc_rf["val_mean"]-vc_rf["val_std"])*100, (vc_rf["val_mean"]+vc_rf["val_std"])*100, color="#D62728", alpha=0.15)
ax2.axvspan(1, 11, color="#D6EAF8", alpha=0.35)
ax2.axvspan(24, 46, color="#FADBD8", alpha=0.30)
ax2.text(6.0, 48, "Vùng dưới khớp\n(cây quá nông)", fontsize=7.6, color="#1B4F72", fontweight="bold", ha="center")
ax2.text(35, 82, "Khoảng cách Train–Val\n~3,7% (bão hòa từ d≥24)", fontsize=7.5, color="#922B21", fontweight="bold", ha="center")
ax2.set_xlabel("Độ sâu tối đa max_depth (tầng)", fontsize=8.8, fontweight="bold")
ax2.set_ylabel("Độ chính xác Accuracy (%)", fontsize=8.8, fontweight="bold")
ax2.set_title("(b) Random Forest (100 cây)", fontsize=9.8, fontweight="bold")
ax2.set_ylim(40, 103)
ax2.legend(loc="lower right", fontsize=7.5)

# Panel 3: SVM C (log scale)
ax3.semilogx(vc_svm["C"], vc_svm["train_mean"]*100, "o-", color="#1F77B4", lw=1.8, ms=4.5, label="Huấn luyện (Train)")
ax3.fill_between(vc_svm["C"], (vc_svm["train_mean"]-vc_svm["train_std"])*100, (vc_svm["train_mean"]+vc_svm["train_std"])*100, color="#1F77B4", alpha=0.15)
ax3.semilogx(vc_svm["C"], vc_svm["val_mean"]*100, "s-", color="#D62728", lw=1.8, ms=4.5, label="Kiểm chứng (5-fold CV)")
ax3.fill_between(vc_svm["C"], (vc_svm["val_mean"]-vc_svm["val_std"])*100, (vc_svm["val_mean"]+vc_svm["val_std"])*100, color="#D62728", alpha=0.15)
ax3.axvspan(0.04, 0.5, color="#D6EAF8", alpha=0.35)
ax3.axvspan(40, 130, color="#FADBD8", alpha=0.38)
ax3.annotate("Đỉnh CV: 97,21%\n(C = 30)", xy=(30, 97.21), xytext=(3.2, 86.5),
             arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.2), fontsize=7.6, fontweight="bold", color="#1E8449",
             bbox=dict(boxstyle="round,pad=0.2", fc="#EAFAF1", ec="#1E8449", lw=0.7))
ax3.text(0.14, 93.5, "Vùng\ndưới khớp", fontsize=7.6, color="#1B4F72", fontweight="bold", ha="center")
ax3.text(78, 92.2, "Quá khớp\n(Val giảm)", fontsize=7.4, color="#922B21", fontweight="bold", ha="center")
ax3.set_xlabel(r"Hệ số điều chuẩn C (thang $\log_{10}$)", fontsize=8.8, fontweight="bold")
ax3.set_ylabel("Độ chính xác Accuracy (%)", fontsize=8.8, fontweight="bold")
ax3.set_title("(c) SVM nhân RBF", fontsize=9.8, fontweight="bold")
ax3.set_ylim(76, 101.5)
ax3.legend(loc="lower right", fontsize=7.5)

fig.suptitle("Đường cong kiểm chứng (Validation Curves) trên 5-fold CV: Phân định vùng dưới khớp và quá khớp", fontsize=11.3, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(os.path.join(FIG_DIR, "fig08_validation_curves.png"))
plt.close()

# ==============================================================================
# FIG 9: Per-class Precision & Recall (SVM vs Logistic Regression F1)
# ==============================================================================
pc_m = pc_svm.merge(pc_lr[["letter", "f1"]], on="letter", suffixes=("_svm", "_lr"))
pc_m = pc_m.sort_values("f1_svm", ascending=True).reset_index(drop=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
y_p = np.arange(26)

# Left: SVM Precision vs Recall dumbbell
for i, row in pc_m.iterrows():
    ax1.plot([row["precision"]*100, row["recall"]*100], [i, i], color="#888888", lw=1.4, zorder=1)
ax1.scatter(pc_m["precision"]*100, y_p, color="#1F77B4", s=46, label="Precision — SVM RBF (%)", zorder=3)
ax1.scatter(pc_m["recall"]*100, y_p, color="#D62728", s=46, marker="D", label="Recall — SVM RBF (%)", zorder=3)
ax1.axvline(97.14, color="#2E8B57", linestyle="--", lw=1.3, label="Accuracy chung SVM: 97,14%")
ax1.set_yticks(y_p)
ax1.set_yticklabels(pc_m["letter"], fontsize=8.8, fontweight="bold")
ax1.set_xlim(89.5, 100.5)
ax1.set_xlabel("Giá trị độ đo (%)", fontsize=9.5, fontweight="bold")
ax1.set_ylabel("Chữ cái (sắp tăng dần theo F1 của SVM)", fontsize=9.5, fontweight="bold")
ax1.set_title("(a) Precision & Recall từng chữ cái của SVM RBF", fontsize=10.3, fontweight="bold")
ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
ax1.annotate("H: Recall chỉ 91,01%\n(bỏ sót cao gấp 23,6× chữ A!)", xy=(91.01, 0), xytext=(90.1, 4.8),
             arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.2), fontsize=8.0, fontweight="bold", color="#B22222",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#B22222", lw=0.8))

# Right: Logistic Regression F1 vs SVM F1 to show extreme masking in weaker model
ax2.barh(y_p, pc_m["f1_lr"]*100, color="#F39C12", alpha=0.82, height=0.65, label="F1 — Logistic Regression (%)")
ax2.plot(pc_m["f1_svm"]*100, y_p, "o-", color="#1F77B4", lw=1.3, ms=3.8, label="F1 — SVM RBF (%)")
ax2.axvline(77.36, color="#D35400", linestyle="--", lw=1.3, label="Accuracy chung LR: 77,36%")
for i, row in pc_m.iterrows():
    if row["letter"] in ["H", "G", "S", "O", "M", "A"]:
        ax2.text(row["f1_lr"]*100 + 0.8, i, f"{row['f1_lr']*100:.1f}%", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#222222")
ax2.set_yticks(y_p)
ax2.set_yticklabels(pc_m["letter"], fontsize=8.8, fontweight="bold")
ax2.set_xlim(42, 103)
ax2.set_xlabel("Điểm F1 theo từng lớp (%)", fontsize=9.5, fontweight="bold")
ax2.set_title("(b) Độ chính xác chung che mất chênh lệch lớp", fontsize=10.3, fontweight="bold")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=7.8, frameon=True, facecolor="white")

fig.suptitle("Phân tích Precision, Recall và F1 cho từng trong 26 chữ cái (5-fold Out-of-Fold)", fontsize=11.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0.04, 1, 0.96])
plt.savefig(os.path.join(FIG_DIR, "fig09_per_class_precision_recall.png"))
plt.close()

# ==============================================================================
# FIG 10: Off-diagonal Confusion Matrix (SVM) + Top 12 Confused Pairs (SVM vs RF)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

cm_err = cm_svm.copy().astype(float)
np.fill_diagonal(cm_err, np.nan)
sns.heatmap(
    cm_err, cmap="YlOrRd", vmin=0, vmax=28, linewidths=0.25, linecolor="#EEEEEE",
    xticklabels=classes, yticklabels=classes,
    cbar_kws={"shrink": 0.8, "label": "Số mẫu bị nhầm (lỗi ngoài đường chéo)"}, ax=ax1
)
# Annotate non-zero errors >= 5
for i in range(26):
    for j in range(26):
        if i != j and cm_svm[i, j] >= 5:
            val = cm_svm[i, j]
            ax1.text(j + 0.5, i + 0.5, str(val), ha="center", va="center",
                     fontsize=6.5, fontweight="bold", color=("white" if val >= 14 else "#222222"))
ax1.set_xlabel("Nhãn dự đoán (SVM RBF, 5-fold OOF)", fontsize=9.2, fontweight="bold")
ax1.set_ylabel("Nhãn thật (Ground Truth)", fontsize=9.2, fontweight="bold")
ax1.set_title("(a) Ma trận lỗi nhầm lẫn 26×26 (chỉ hiển thị số ≥ 5)", fontsize=10.2, fontweight="bold")
ax1.tick_params(labelsize=7.8)

# Right panel: Top 12 confused pairs (undirected) SVM vs RF
pair_list = []
for i in range(26):
    for j in range(i + 1, 26):
        s_cnt = int(cm_svm[i, j] + cm_svm[j, i])
        r_cnt = int(cm_rf[i, j] + cm_rf[j, i])
        pair_list.append((f"{classes[i]} ↔ {classes[j]}", s_cnt, r_cnt))
pair_list.sort(key=lambda t: t[1], reverse=True)
top12 = pair_list[:12][::-1]

yp12 = np.arange(len(top12))
h12 = 0.36
ax2.barh(yp12 + h12/2, [t[1] for t in top12], height=h12, color="#C0392B", label="SVM RBF (tổng 571 lỗi)")
ax2.barh(yp12 - h12/2, [t[2] for t in top12], height=h12, color="#2980B9", alpha=0.85, label="Random Forest (tổng 735 lỗi)")
for idx, (lbl, sc, rc) in enumerate(top12):
    ax2.text(sc + 0.8, idx + h12/2, str(sc), va="center", fontsize=7.6, fontweight="bold", color="#922B21")
    ax2.text(rc + 0.8, idx - h12/2, str(rc), va="center", fontsize=7.6, color="#1F618D")
ax2.set_yticks(yp12)
ax2.set_yticklabels([t[0] for t in top12], fontsize=8.8, fontweight="bold")
ax2.set_xlabel("Tổng số mẫu nhầm lẫn hai chiều (ảnh)", fontsize=9.2, fontweight="bold")
ax2.set_title("(b) Top 12 cặp chữ cái bị nhầm nhiều nhất", fontsize=10.2, fontweight="bold")
ax2.set_xlim(0, 64)
ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

fig.suptitle("Phân tích nhầm lẫn 26 lớp: Chỉ mặt những cặp chữ cái mô hình luôn nhầm", fontsize=11.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(FIG_DIR, "fig10_confusion_matrix_and_pairs.png"))
plt.close()

# ==============================================================================
# FIG 11: Radar Charts comparing geometric profiles of top confused groups
# ==============================================================================
radar_feats = ["x-bar", "y-bar", "x2bar", "y2bar", "xybar", "x2ybr", "xy2br", "x-ege", "y-ege"]
angles = np.linspace(0, 2 * np.pi, len(radar_feats), endpoint=False).tolist()
angles += angles[:1]

groups_radar = [
    (["I", "J"], "Cặp I ↔ J (46 ca nhầm)\nChỉ lệch nhẹ x-bar, xybar (móc dưới J)", ["#1F77B4", "#D62728"]),
    (["F", "P"], "Cặp F ↔ P (25 ca nhầm)\nTrùng khớp y-bar, x-ege; chỉ lệch vòng trên", ["#2CA02C", "#9467BD"]),
    (["H", "K", "R"], "Nhóm H – K – R (66 ca nhầm)\nCùng nét dọc trái, x-ege & y-bar sát nhau", ["#E67E22", "#16A085", "#C0392B"]),
    (["B", "D", "O"], "Nhóm B – D – O (vòng kín)\nCùng trục đối xứng & x2bar cao", ["#2980B9", "#8E44AD", "#D35400"]),
]

fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2), subplot_kw=dict(polar=True))
for ax, (ltrs, title, cols_r) in zip(axes.flat, groups_radar):
    for ch, col_r in zip(ltrs, cols_r):
        vals = centroids_raw.loc[ch, radar_feats].values.tolist()
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2.0, markersize=4, label=f"Chữ {ch}", color=col_r)
        ax.fill(angles, vals, alpha=0.14, color=col_r)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_feats, fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, 13.5)
    ax.set_yticks([3, 6, 9, 12])
    ax.set_yticklabels(["3", "6", "9", "12"], fontsize=7, color="#666666")
    ax.set_title(title, fontsize=9.3, fontweight="bold", pad=12)
    ax.legend(loc="upper right", bbox_to_anchor=(1.22, 1.12), fontsize=8.2, frameon=True)

fig.suptitle("Biểu đồ Radar: So sánh hồ sơ trung bình 9 đặc trưng hình học (thang 0–15) của các nhóm chữ hay nhầm", fontsize=11.2, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(FIG_DIR, "fig11_geometric_radar_profiles.png"))
plt.close()

# ==============================================================================
# FIG 12: Clustering Evaluation & Choosing k (4 panels)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))

# (a) Elbow (Inertia)
ax = axes[0, 0]
ax.plot(km_df["k"], km_df["inertia"]/1000.0, "o-", color="#1F77B4", lw=2.0, ms=5)
ax.axvline(10, color="#E67E22", linestyle="--", lw=1.3, label="Vùng khuỷu tay vĩ mô (k ≈ 10–12)")
ax.axvline(26, color="#2E8B57", linestyle=":", lw=1.5, label="Số lớp thật (k = 26)")
ax.set_xlabel("Số cụm k (cụm)", fontsize=9, fontweight="bold")
ax.set_ylabel("Tổng bình phương nội cụm Inertia (×10³)", fontsize=9, fontweight="bold")
ax.set_title("(a) Phương pháp Khuỷu tay (K-Means Inertia)", fontsize=10, fontweight="bold")
ax.legend(fontsize=8, loc="upper right")

# (b) Silhouette Score (higher is better)
ax = axes[0, 1]
ax.plot(km_df["k"], km_df["silhouette"], "o-", color="#1F77B4", lw=1.8, ms=4.5, label="K-Means (N=20.000)")
ax.plot(agg_df["k"], agg_df["silhouette"], "s-", color="#2CA02C", lw=1.8, ms=4.5, label="Agglomerative Ward (n=5.200)")
ax.plot(gmm_df["k"], gmm_df["silhouette"], "^-", color="#9467BD", lw=1.8, ms=5, label="GMM Full Cov (N=20.000)")
ax.axvline(10, color="#E67E22", linestyle="--", lw=1.2)
ax.axvline(26, color="#2E8B57", linestyle=":", lw=1.4)
ax.set_xlabel("Số cụm k (cụm)", fontsize=9, fontweight="bold")
ax.set_ylabel("Hệ số bóng Silhouette (cao hơn là tốt hơn)", fontsize=9, fontweight="bold")
ax.set_title("(b) Chỉ số nội tại: Hệ số bóng Silhouette", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.8, loc="best")

# (c) Davies-Bouldin Index (lower is better)
ax = axes[1, 0]
ax.plot(km_df["k"], km_df["davies_bouldin"], "o-", color="#1F77B4", lw=1.8, ms=4.5, label="K-Means")
ax.plot(agg_df["k"], agg_df["davies_bouldin"], "s-", color="#2CA02C", lw=1.8, ms=4.5, label="Agglomerative Ward")
ax.plot(gmm_df["k"], gmm_df["davies_bouldin"], "^-", color="#9467BD", lw=1.8, ms=5, label="GMM Full Cov")
ax.axvline(10, color="#E67E22", linestyle="--", lw=1.2)
ax.axvline(26, color="#2E8B57", linestyle=":", lw=1.4)
ax.set_xlabel("Số cụm k (cụm)", fontsize=9, fontweight="bold")
ax.set_ylabel("Chỉ số Davies-Bouldin (thấp hơn là tốt hơn)", fontsize=9, fontweight="bold")
ax.set_title("(c) Chỉ số nội tại: Davies-Bouldin Index", fontsize=10, fontweight="bold")
ax.legend(fontsize=8, loc="upper right")

# (d) External agreement (NMI & ARI)
ax = axes[1, 1]
ax.plot(km_df["k"], km_df["nmi"], "o-", color="#1F77B4", lw=1.8, ms=4.5, label="NMI — K-Means")
ax.plot(agg_df["k"], agg_df["nmi"], "s-", color="#2CA02C", lw=1.8, ms=4.5, label="NMI — Agglomerative")
ax.plot(gmm_df["k"], gmm_df["nmi"], "^-", color="#9467BD", lw=2.0, ms=5.5, label="NMI — GMM (đỉnh 0,503 tại k=26)")
ax.plot(gmm_df["k"], gmm_df["ari"], "^--", color="#D62728", lw=1.6, ms=4.5, label="ARI — GMM (đỉnh 0,217 tại k=26)")
ax.axvline(26, color="#2E8B57", linestyle=":", lw=1.4)
ax.annotate("GMM đạt đỉnh\nNMI=0,503, ARI=0,217\ntại k=26", xy=(26, 0.5025), xytext=(12, 0.44),
            arrowprops=dict(arrowstyle="->", color="#6C3483", lw=1.2), fontsize=7.8, fontweight="bold", color="#6C3483",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F5EEF8", ec="#6C3483", lw=0.7))
ax.set_xlabel("Số cụm k (cụm)", fontsize=9, fontweight="bold")
ax.set_ylabel("Điểm tương đồng nhãn thật (0 – 1)", fontsize=9, fontweight="bold")
ax.set_title("(d) Đối chiếu nhãn thật (NMI & ARI — chỉ đánh giá ngoài)", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.6, loc="lower right")

fig.suptitle("Đánh giá gom cụm và bài toán chọn số cụm k khi có 26 lớp chữ cái thật", fontsize=11.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(FIG_DIR, "fig12_clustering_selection.png"))
plt.close()

# ==============================================================================
# FIG 13: Contingency Heatmap of 26 Letters across K-Means k=10 Clusters
# ==============================================================================
# Row-normalize (%) to show where each letter goes
ct10_pct = ct10.div(ct10.sum(axis=1), axis=0) * 100.0
# Reorder columns nicely by dominant morphological theme
col_order = ["2", "8", "5", "7", "4", "3", "6", "9", "0", "1"]
col_labels = [
    "C2\n(L tinh khiết)",
    "C8\n(V,Y,T,W)",
    "C5\n(F,P,T)",
    "C7\n(A,J,L)",
    "C4\n(M,N,U,H)",
    "C3\n(W,U,N,V)",
    "C6\n(G,C,E,O,Q)",
    "C9\n(D,B,R,S,K)",
    "C0\n(I,O,D,B,X)",
    "C1\n(M,Q,W,B)"
]
ct10_ord = ct10_pct[col_order]

fig, ax = plt.subplots(figsize=(10.5, 6.8))
sns.heatmap(
    ct10_ord, annot=True, fmt=".0f", cmap="YlGnBu", vmin=0, vmax=80,
    linewidths=0.4, linecolor="#FFFFFF",
    xticklabels=col_labels, yticklabels=ct10_ord.index,
    cbar_kws={"shrink": 0.82, "label": "Tỉ lệ phần trăm mẫu của từng chữ cái (%)"},
    annot_kws={"size": 7.5}, ax=ax
)
ax.set_xlabel("10 cụm tìm được bởi K-Means (gắn nhãn hậu kiểm theo nhóm chữ nổi trội)", fontsize=9.5, fontweight="bold")
ax.set_ylabel("Nhãn chữ cái thật (A – Z)", fontsize=9.5, fontweight="bold")
ax.set_title("Bản đồ phân bố (%) 26 chữ cái vào 10 cụm hình thái vĩ mô của K-Means (k = 10)", fontsize=11.0, fontweight="bold", pad=10)
plt.xticks(fontsize=8.0)
plt.yticks(rotation=0, fontsize=8.5, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig13_cluster_letter_heatmap.png"))
plt.close()

print("Generated all 13 figures successfully in:", FIG_DIR)
