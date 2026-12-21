import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             r2_score, recall_score)
from sklearn.model_selection import (KFold, StratifiedKFold, cross_validate,
                                     train_test_split, validation_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)

# CẤU HÌNH
SEED = 1049
np.random.seed(SEED)

CSV_NAME = "BTCN_2001231049.csv"
TARGET_REG = "fixed_acidity"
TARGET_CLS = "nhan"
DENSITY_MAX = 1.1
SULPHATES_MAX = 3.0
FILL_COLS = ["volatile_acidity", "citric_acid", "density", "sulphates"]
RIDGE_ALPHAS = [0.1, 1, 10, 100]
LASSO_ALPHAS = [0.001, 0.01, 0.1, 0.5]
KNN_K = 11
DT_DEPTH = 3
DT_DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)


# HÀM DÙNG CHUNG
def show(df, title, digits=4, index=False):
    """In DataFrame dạng bảng có viền; số căn phải, chữ căn trái."""
    print("\n" + title)
    if index:
        df = df.reset_index()
    header = [str(c) for c in df.columns]
    rows = []
    for row in df.itertuples(index=False):
        rows.append([(f"{v:.{digits}f}" if isinstance(v, float) else str(v),
                      isinstance(v, (int, float, np.number))) for v in row])
    widths = [max([len(h)] + [len(r[i][0]) for r in rows]) for i, h in enumerate(header)]
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    print(border)
    print("| " + " | ".join(h.center(w) for h, w in zip(header, widths)) + " |")
    print(border)
    for row in rows:
        cells = [text.rjust(w) if is_num else text.ljust(w)
                 for (text, is_num), w in zip(row, widths)]
        print("| " + " | ".join(cells) + " |")
    print(border)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=200, bbox_inches="tight")
    plt.close()


def make_pipeline(model):
    """Điền khuyết bằng trung vị -> chuẩn hoá -> mô hình (chỉ khớp trên tập train)."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("model", model)])


def fit_and_time(model, X, y):
    start = time.perf_counter()
    model.fit(X, y)
    return (time.perf_counter() - start) * 1000


def load_data():
    return pd.read_csv(os.path.join(BASE_DIR, CSV_NAME))


def clean_data(df_raw):
    """Xoá trùng, đổi giá trị vô lý thành NaN (df_fixed), rồi điền trung vị (df_clean)."""
    df_fixed = df_raw.drop_duplicates().copy()
    df_fixed.loc[df_fixed["density"] > DENSITY_MAX, "density"] = np.nan
    df_fixed.loc[df_fixed["sulphates"] > SULPHATES_MAX, "sulphates"] = np.nan
    df_clean = df_fixed.copy()
    for col in FILL_COLS:
        df_clean[col] = df_clean[col].fillna(df_fixed[col].median())
    return df_fixed, df_clean


# PHẦN A. CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ
def quality_table(df):
    table = pd.DataFrame({
        "Số ô khuyết": df.isna().sum(),
        "Tỉ lệ khuyết (%)": df.isna().mean() * 100,
        "Số giá trị khác nhau": df.nunique(),
        "Nhỏ nhất": df.min(),
        "Lớn nhất": df.max(),
        "Trung bình": df.mean(),
        "Trung vị": df.median(),
        "Độ lệch chuẩn": df.std(),
    })
    return table.rename_axis("Tên cột").reset_index()


def count_outliers(df, cols):
    rows = []
    for col in cols:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        is_iqr = (s < low) | (s > high)
        is_z = ((s - s.mean()) / s.std()).abs() > 3
        rows.append({
            "Tên cột": col,
            "Ngưỡng IQR": f"[{low:.2f}, {high:.2f}]",
            "IQR": int(is_iqr.sum()),
            "Z-score": int(is_z.sum()),
            "Cả hai": int((is_iqr & is_z).sum()),
        })
    return pd.DataFrame(rows)


def plot_part_a(df, feature_cols):
    plt.figure(figsize=(7.5, 4.8))
    ax = sns.countplot(data=df, x=TARGET_CLS, color="steelblue")
    ax.bar_label(ax.containers[0], fontsize=9)
    plt.title("Số mẫu theo điểm chất lượng rượu (nhan)")
    plt.xlabel("Điểm chất lượng (nhan)")
    plt.ylabel("Số mẫu")
    save_fig("A1_bar_nhan.png")

    plt.figure(figsize=(7.5, 4.8))
    sns.boxplot(data=df, x=TARGET_CLS, y="alcohol", color="lightgreen")
    plt.title("Nồng độ cồn theo điểm chất lượng (nhan)")
    plt.xlabel("Điểm chất lượng (nhan)")
    plt.ylabel("Nồng độ cồn (% vol)")
    save_fig("A2_box_alcohol.png")

    r = df[TARGET_REG].corr(df["pH"])
    plt.figure(figsize=(7.5, 4.8))
    sns.regplot(data=df, x=TARGET_REG, y="pH", scatter_kws={"alpha": 0.5, "s": 25},
                line_kws={"color": "red"})
    plt.title(f"fixed_acidity và pH (r = {r:.2f})")
    plt.xlabel("fixed_acidity (g/dm3)")
    plt.ylabel("pH")
    save_fig("A3_scatter_fa_ph.png")

    plt.figure(figsize=(7.5, 4.8))
    sns.histplot(df["sulphates"], bins=30, kde=True)
    median = df["sulphates"].median()
    plt.axvline(median, color="red", linestyle="--", label=f"Trung vị = {median:.2f}")
    plt.title("Phân bố sulphates sau làm sạch")
    plt.xlabel("sulphates (g/dm3)")
    plt.ylabel("Số mẫu")
    plt.legend()
    save_fig("A4_hist_sulphates.png")

    plt.figure(figsize=(8.2, 6.5))
    sns.heatmap(df[feature_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, linewidths=0.5)
    plt.title("Ma trận tương quan Pearson")
    save_fig("A5_heatmap_corr.png")


def run_part_a():
    print("\nPHẦN A: CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ")
    df_raw = load_data()
    feature_cols = [c for c in df_raw.columns if c != TARGET_CLS]
    print(f"Kích thước dữ liệu gốc: {df_raw.shape[0]} hàng x {df_raw.shape[1]} cột")
    show(pd.DataFrame({"Tên cột": df_raw.columns, "Kiểu dữ liệu": df_raw.dtypes.astype(str).values}),
         "Kiểu dữ liệu từng cột:")

    show(quality_table(df_raw), "BẢNG KIỂM KÊ CHẤT LƯỢNG DỮ LIỆU GỐC:")
    n_dup = int(df_raw.duplicated().sum())
    print(f"\nSố bản ghi trùng lặp: {n_dup}")

    outliers = count_outliers(df_raw, feature_cols)
    show(outliers, "NGOẠI LAI THEO IQR (1.5 x IQR) VÀ Z-SCORE (|z| > 3) TRÊN DỮ LIỆU GỐC:")
    print(f"Tổng ngoại lai: IQR = {outliers['IQR'].sum()}, Z-score = {outliers['Z-score'].sum()}")

    df_fixed, df_clean = clean_data(df_raw)
    df_dedup = df_raw.drop_duplicates()
    steps = pd.DataFrame({
        "Bước xử lý": ["Xoá bản ghi trùng",
                       f"density > {DENSITY_MAX} -> NaN",
                       f"sulphates > {SULPHATES_MAX} -> NaN",
                       "Điền trung vị các ô khuyết"],
        "Số lượng": [n_dup,
                     int((df_dedup["density"] > DENSITY_MAX).sum()),
                     int((df_dedup["sulphates"] > SULPHATES_MAX).sum()),
                     int(df_fixed.isna().sum().sum())],
    })
    show(steps, "CÁC BƯỚC XỬ LÝ DỮ LIỆU:")
    print(f"Sau xử lý: {len(df_clean)} hàng, {df_clean.isna().sum().sum()} ô khuyết, "
          f"{df_clean.duplicated().sum()} bản ghi trùng")
    outliers_after = count_outliers(df_clean, feature_cols)
    print(f"Ngoại lai IQR còn lại sau xử lý: {outliers_after['IQR'].sum()} giá trị "
          f"trên {(outliers_after['IQR'] > 0).sum()} cột")

    plot_part_a(df_clean, feature_cols)

    corr = df_clean[feature_cols].corr()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().rename_axis(["Đặc trưng 1", "Đặc trưng 2"]).reset_index(name="Hệ số r")
    pairs = pairs[pairs["Hệ số r"].abs() >= 0.5].sort_values("Hệ số r", key=abs, ascending=False)
    show(pairs, "CÁC CẶP ĐẶC TRƯNG TƯƠNG QUAN MẠNH (|r| >= 0.5):")

    return df_fixed, df_clean


# PHẦN B. HỒI QUY
def plot_residuals(y_test, pred):
    resid = y_test - pred
    _, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    axes[0].scatter(y_test, pred, alpha=0.65, s=35)
    low, high = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
    axes[0].plot([low, high], [low, high], "r--", label="y = x")
    axes[0].set(title="(a) Dự đoán so với thực tế (OLS)",
                xlabel="Giá trị thật (g/dm3)", ylabel="Giá trị dự đoán (g/dm3)")
    axes[0].legend()
    axes[1].scatter(pred, resid, alpha=0.65, s=35, color="darkorange")
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set(title="(b) Phần dư (OLS)",
                xlabel="Giá trị dự đoán (g/dm3)", ylabel="Phần dư (g/dm3)")
    save_fig("B_pred_vs_actual_residuals.png")


def run_part_b(df):
    print(f"\nPHẦN B: HỒI QUY - DỰ ĐOÁN {TARGET_REG}")
    X = df.drop(columns=[TARGET_CLS, TARGET_REG])
    y = df[TARGET_REG]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"Chia 80/20: train {X_train.shape}, test {X_test.shape}")

    models = {"Linear Regression": LinearRegression()}
    for a in RIDGE_ALPHAS:
        models[f"Ridge (alpha={a})"] = Ridge(alpha=a)
    for a in LASSO_ALPHAS:
        models[f"Lasso (alpha={a})"] = Lasso(alpha=a, max_iter=10000)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, pipes = [], {}
    for name, model in models.items():
        pipe = make_pipeline(model)
        cv = cross_validate(pipe, X_train, y_train, cv=kf, scoring="r2")
        train_ms = fit_and_time(pipe, X_train, y_train)
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rows.append({
            "Mô hình": name,
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "MAE": mean_absolute_error(y_test, pred),
            "R2 Test": r2_score(y_test, pred),
            "R2 Train": r2_score(y_train, pipe.predict(X_train)),
            "CV R2 Mean": cv["test_score"].mean(),
            "CV R2 Std": cv["test_score"].std(),
            "Thời gian (ms)": train_ms,
        })
        pipes[name] = pipe
    results = pd.DataFrame(rows)
    show(results, "KẾT QUẢ HỒI QUY (TẬP KIỂM TRA VÀ KIỂM ĐỊNH CHÉO 5 PHẦN):")

    # VIF = đường chéo của nghịch đảo ma trận tương quan
    X_train_filled = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X_train),
                                  columns=X.columns)
    vif = np.diag(np.linalg.inv(X_train_filled.corr().values))
    coef = pd.DataFrame({"Đặc trưng": X.columns, "VIF": vif})
    for name in ["Linear Regression", f"Ridge (alpha={RIDGE_ALPHAS[-1]})"] + \
                [f"Lasso (alpha={a})" for a in LASSO_ALPHAS[1:]]:
        coef[name] = pipes[name].named_steps["model"].coef_
    show(coef, "VIF VÀ HỆ SỐ HỒI QUY (đã chuẩn hoá):")

    lasso_rows = []
    for a in LASSO_ALPHAS:
        name = f"Lasso (alpha={a})"
        zero_feats = X.columns[pipes[name].named_steps["model"].coef_ == 0]
        lasso_rows.append({
            "Alpha": a,
            "Số hệ số = 0": len(zero_feats),
            "Đặc trưng bị loại": ", ".join(zero_feats) or "(không có)",
            "R2 Test": results.loc[results["Mô hình"] == name, "R2 Test"].iloc[0],
        })
    show(pd.DataFrame(lasso_rows), "LASSO: SỐ HỆ SỐ BỊ ĐƯA VỀ 0 THEO ALPHA:")

    ols = results[results["Mô hình"] == "Linear Regression"].iloc[0]
    regularized = results[results["Mô hình"] != "Linear Regression"]
    best = regularized.loc[regularized["R2 Test"].idxmax()]
    print(f"\nOLS: R2 Train = {ols['R2 Train']:.4f}, R2 Test = {ols['R2 Test']:.4f}")
    print(f"Ridge/Lasso tốt nhất: {best['Mô hình']} với R2 Test = {best['R2 Test']:.4f} "
          f"(chênh so với OLS: {best['R2 Test'] - ols['R2 Test']:+.5f})")
    print(f"VIF nhỏ nhất / lớn nhất: {vif.min():.2f} / {vif.max():.2f}")

    plot_residuals(y_test, pipes["Linear Regression"].predict(X_test))
    return results


# PHẦN C. PHÂN LỚP
def run_part_c(df):
    print(f"\nPHẦN C: PHÂN LỚP - DỰ ĐOÁN {TARGET_CLS}")
    X = df.drop(columns=[TARGET_CLS])
    y = df[TARGET_CLS].astype(int)
    classes = sorted(y.unique())

    counts = y.value_counts().sort_index()
    dist = pd.DataFrame({"Lớp": counts.index, "Số mẫu": counts.values,
                         "Tỉ lệ (%)": counts.values / len(y) * 100})
    show(dist, "TỈ LỆ CÁC LỚP:", digits=2)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y,
                                                        random_state=SEED)
    print(f"\nChia phân tầng 80/20: train {len(X_train)}, test {len(X_test)}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=SEED),
        f"KNN (k={KNN_K})": KNeighborsClassifier(n_neighbors=KNN_K),
        f"Decision Tree (max_depth={DT_DEPTH})": DecisionTreeClassifier(max_depth=DT_DEPTH,
                                                                        random_state=SEED),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"f1w": "f1_weighted", "acc": "accuracy"}

    rows, recalls = [], {}
    _, axes = plt.subplots(1, len(models), figsize=(16, 4.8))
    for ax, (name, clf) in zip(axes, models.items()):
        pipe = make_pipeline(clf)
        cv = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring)
        train_ms = fit_and_time(pipe, X_train, y_train)
        pred = pipe.predict(X_test)
        f1w = f1_score(y_test, pred, average="weighted", zero_division=0)
        rows.append({
            "Mô hình": name,
            "CV F1-w Mean": cv["test_f1w"].mean(),
            "CV F1-w Std": cv["test_f1w"].std(),
            "CV Acc Mean": cv["test_acc"].mean(),
            "CV Acc Std": cv["test_acc"].std(),
            "Test F1-w": f1w,
            "Test Acc": accuracy_score(y_test, pred),
            "Test F1-macro": f1_score(y_test, pred, average="macro", zero_division=0),
            "Thời gian (ms)": train_ms,
        })
        recalls[name] = recall_score(y_test, pred, labels=classes, average=None, zero_division=0)

        cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=classes),
                          index=[f"Thật {c}" for c in classes],
                          columns=[f"Đoán {c}" for c in classes]).rename_axis("Nhãn thật")
        show(cm, f"MA TRẬN NHẦM LẪN - {name}:", index=True)
        sns.heatmap(cm.values, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set(title=f"{name}\nF1-weighted = {f1w:.4f}", xlabel="Nhãn dự đoán", ylabel="Nhãn thật")
    save_fig("C_confusion_matrices.png")

    results = pd.DataFrame(rows)
    show(results, "KẾT QUẢ PHÂN LỚP (KIỂM ĐỊNH CHÉO PHÂN TẦNG 5 PHẦN VÀ TẬP KIỂM TRA):")

    recall_table = pd.DataFrame(recalls, index=[f"Lớp {c}" for c in classes]).T.rename_axis("Mô hình")
    show(recall_table, "RECALL TỪNG LỚP TRÊN TẬP KIỂM TRA:", digits=2, index=True)
    print(f"\nLớp nhiều nhất gấp {counts.max() / counts.min():.1f} lần lớp ít nhất")
    print(f"Accuracy nếu luôn đoán lớp đa số: {y_test.value_counts(normalize=True).max():.4f}")

    return results, X_train, y_train, skf


# PHẦN D. ĐƯỜNG CONG KIỂM CHỨNG VÀ TỔNG HỢP
def plot_validation_curve(vc):
    plt.figure(figsize=(9.5, 5.6))
    plt.plot(vc["max_depth"], vc["Train Mean"], "o-", color="blue", label="Train")
    plt.fill_between(vc["max_depth"], vc["Train Mean"] - vc["Train Std"],
                     vc["Train Mean"] + vc["Train Std"], color="blue", alpha=0.12)
    plt.plot(vc["max_depth"], vc["CV Mean"], "s-", color="red", label="Cross-validation")
    plt.fill_between(vc["max_depth"], vc["CV Mean"] - vc["CV Std"],
                     vc["CV Mean"] + vc["CV Std"], color="red", alpha=0.15)
    plt.axvline(DT_DEPTH, color="green", linestyle="--", label=f"max_depth = {DT_DEPTH}")
    plt.xticks(vc["max_depth"])
    plt.title("Đường cong kiểm chứng theo max_depth (Decision Tree)")
    plt.xlabel("max_depth")
    plt.ylabel("F1-weighted")
    plt.legend()
    save_fig("D1_validation_curve.png")


def run_part_d(res_b, res_c, X_train, y_train, skf):
    print("\nPHẦN D: ĐƯỜNG CONG KIỂM CHỨNG VÀ BẢNG TỔNG HỢP")
    pipe = make_pipeline(DecisionTreeClassifier(random_state=SEED))
    train_scores, cv_scores = validation_curve(
        pipe, X_train, y_train, param_name="model__max_depth", param_range=DT_DEPTHS,
        cv=skf, scoring="f1_weighted")
    vc = pd.DataFrame({"max_depth": DT_DEPTHS,
                       "Train Mean": train_scores.mean(axis=1),
                       "Train Std": train_scores.std(axis=1),
                       "CV Mean": cv_scores.mean(axis=1),
                       "CV Std": cv_scores.std(axis=1)})
    vc["Train - CV"] = vc["Train Mean"] - vc["CV Mean"]
    show(vc, "ĐƯỜNG CONG KIỂM CHỨNG (Decision Tree, F1-weighted):")

    # Quy tắc 1 độ lệch chuẩn: chọn cây nông nhất có CV >= (CV cao nhất - 1 std)
    best = vc.loc[vc["CV Mean"].idxmax()]
    threshold = best["CV Mean"] - best["CV Std"]
    shallowest = int(vc.loc[vc["CV Mean"] >= threshold, "max_depth"].min())
    print(f"\nmax_depth có CV cao nhất: {int(best['max_depth'])} "
          f"(CV = {best['CV Mean']:.4f} ± {best['CV Std']:.4f})")
    print(f"Ngưỡng quy tắc 1 độ lệch chuẩn: {threshold:.4f} "
          f"-> max_depth nông nhất đạt ngưỡng: {shallowest}")
    plot_validation_curve(vc)

    summary = pd.concat([
        pd.DataFrame({"Nhóm": "Hồi quy", "Mô hình": res_b["Mô hình"], "Độ đo": "R2",
                      "Test": res_b["R2 Test"], "CV Mean": res_b["CV R2 Mean"],
                      "CV Std": res_b["CV R2 Std"], "Thời gian (ms)": res_b["Thời gian (ms)"]}),
        pd.DataFrame({"Nhóm": "Phân lớp", "Mô hình": res_c["Mô hình"], "Độ đo": "F1-weighted",
                      "Test": res_c["Test F1-w"], "CV Mean": res_c["CV F1-w Mean"],
                      "CV Std": res_c["CV F1-w Std"], "Thời gian (ms)": res_c["Thời gian (ms)"]}),
    ], ignore_index=True)
    show(summary, "BẢNG TỔNG HỢP CÁC MÔ HÌNH:")

    best_b = res_b.loc[res_b["R2 Test"].idxmax()]
    best_c = res_c.loc[res_c["CV F1-w Mean"].idxmax()]
    print(f"\nHồi quy tốt nhất: {best_b['Mô hình']} (R2 = {best_b['R2 Test']:.4f}, "
          f"RMSE = {best_b['RMSE']:.4f}, MAE = {best_b['MAE']:.4f})")
    print(f"Phân lớp tốt nhất: {best_c['Mô hình']} (CV F1-w = {best_c['CV F1-w Mean']:.4f}, "
          f"Test F1-w = {best_c['Test F1-w']:.4f}, Test Acc = {best_c['Test Acc']:.4f})")


# PHẦN E. PCA
def run_part_e(df):
    print("\nPHẦN E: PHÂN TÍCH THÀNH PHẦN CHÍNH (PCA)")
    X_scaled = StandardScaler().fit_transform(df.drop(columns=[TARGET_CLS]))
    pca = PCA().fit(X_scaled)
    ratio = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    n_90 = int(np.argmax(cumulative >= 0.9) + 1)
    show(pd.DataFrame({"Thành phần": [f"PC{i + 1}" for i in range(len(ratio))],
                       "Phương sai giải thích": ratio, "Tích luỹ": cumulative}),
         "PHƯƠNG SAI GIẢI THÍCH:")
    print(f"\nCần {n_90}/{len(ratio)} thành phần để giữ >= 90% phương sai")

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(range(1, len(ratio) + 1), cumulative, "o-")
    plt.axhline(0.9, color="red", linestyle="--", label="90%")
    plt.title("Phương sai tích luỹ theo số thành phần chính")
    plt.xlabel("Số thành phần chính")
    plt.ylabel("Phương sai tích luỹ")
    plt.legend()
    save_fig("E1_pca_variance.png")

    z = pca.transform(X_scaled)[:, :2]
    plt.figure(figsize=(7.5, 5.2))
    points = plt.scatter(z[:, 0], z[:, 1], c=df[TARGET_CLS], cmap="viridis", s=12, alpha=0.7)
    plt.colorbar(points, label="nhan")
    plt.title("Dữ liệu trên 2 thành phần chính đầu tiên")
    plt.xlabel(f"PC1 ({ratio[0] * 100:.1f}%)")
    plt.ylabel(f"PC2 ({ratio[1] * 100:.1f}%)")
    save_fig("E2_pca_2d.png")


def main():
    df_fixed, df_clean = run_part_a()
    res_b = run_part_b(df_fixed)
    res_c, X_train, y_train, skf = run_part_c(df_fixed)
    run_part_d(res_b, res_c, X_train, y_train, skf)
    run_part_e(df_clean)
    print(f"\nĐã lưu hình vào thư mục: {FIG_DIR}")


if __name__ == "__main__":
    main()
