import os
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict, validation_curve
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score
)
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CACHE = os.path.join(SCRIPT_DIR, "data_cache")
OUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(DATA_CACHE, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

print("=== 1. LOAD DATA ===")
d = fetch_openml("letter", version=1, as_frame=True, parser="auto", data_home=DATA_CACHE)
X = d.data.copy()
y = d.target.astype(str).copy()
print("Shape:", X.shape, "Classes:", y.nunique())

# Inventory & summary stats
inventory = []
for col in X.columns:
    s = X[col]
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    n_out = int(((s < low) | (s > high)).sum())
    inventory.append({
        "feature": col,
        "dtype": str(s.dtype),
        "nunique": int(s.nunique()),
        "missing": int(s.isna().sum()),
        "min": int(s.min()),
        "q1": float(q1),
        "median": float(s.median()),
        "mean": round(float(s.mean()), 3),
        "std": round(float(s.std()), 3),
        "q3": float(q3),
        "max": int(s.max()),
        "skew": round(float(skew(s)), 3),
        "iqr_low": float(low),
        "iqr_high": float(high),
        "n_outliers_iqr": n_out,
        "pct_outliers_iqr": round(100.0 * n_out / len(s), 2),
    })
inv_df = pd.DataFrame(inventory)
inv_df.to_csv(os.path.join(OUT_DIR, "inventory.csv"), index=False)

# Outliers across rows
out_mask = pd.DataFrame(False, index=X.index, columns=X.columns)
for row in inventory:
    col = row["feature"]
    out_mask[col] = (X[col] < row["iqr_low"]) | (X[col] > row["iqr_high"])
rows_with_outlier = int(out_mask.any(axis=1).sum())
print(f"Rows with >=1 IQR outlier: {rows_with_outlier} ({100*rows_with_outlier/len(X):.2f}%)")

# Outlier rate by class
outlier_by_class = pd.DataFrame({"class": y, "has_outlier": out_mask.any(axis=1)}).groupby("class")["has_outlier"].mean().sort_values(ascending=False)
print("Top 8 classes with highest IQR outlier rate:\n", (outlier_by_class.head(8)*100).round(2))

# Duplicates check
df_full = X.copy()
df_full["class"] = y
n_dup_full = int(df_full.duplicated().sum())
n_dup_X = int(X.duplicated().sum())
# Check conflicting labels for identical feature vectors
grp_conf = df_full.groupby(list(X.columns))["class"].nunique()
n_conflict_vectors = int((grp_conf > 1).sum())
print(f"Duplicate rows (X+y): {n_dup_full} ({100*n_dup_full/len(X):.2f}%)")
print(f"Duplicate feature vectors (X): {n_dup_X} ({100*n_dup_X/len(X):.2f}%)")
print(f"Feature vectors with conflicting labels: {n_conflict_vectors}")

# Class counts
class_counts = y.value_counts().sort_index()
print(f"Min class: {class_counts.idxmin()} ({class_counts.min()}), Max class: {class_counts.idxmax()} ({class_counts.max()}), Ratio: {class_counts.max()/class_counts.min():.4f}")

# Correlation matrix
corr = X.corr(method="pearson")
corr.to_csv(os.path.join(OUT_DIR, "correlation_matrix.csv"))
pairs = []
cols = list(X.columns)
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        r = float(corr.iloc[i, j])
        pairs.append((cols[i], cols[j], r, abs(r)))
pairs.sort(key=lambda t: t[3], reverse=True)
pairs_gt_09 = [p for p in pairs if p[3] > 0.9]
print(f"Pairs with |r| > 0.9: {len(pairs_gt_09)}")
print("Top 12 correlated pairs:")
for p in pairs[:12]:
    print(f"  {p[0]} - {p[1]}: r = {p[2]:.4f}")

# Feature ranking for 2D scatter selection
le = LabelEncoder()
y_enc = le.fit_transform(y)
classes = list(le.classes_)

f_vals, _ = f_classif(X, y_enc)
mi_vals = mutual_info_classif(X, y_enc, random_state=RANDOM_STATE)
rf_imp = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
rf_imp.fit(X, y_enc)
feat_rank = pd.DataFrame({
    "feature": cols,
    "anova_f": f_vals,
    "mutual_info": mi_vals,
    "rf_importance": rf_imp.feature_importances_
}).sort_values("rf_importance", ascending=False)
feat_rank.to_csv(os.path.join(OUT_DIR, "feature_ranking.csv"), index=False)
print("\nFeature ranking:\n", feat_rank.to_string(index=False))

# Check top 2D pairs accuracy via 5-fold KNN/RF to objectively confirm best 2 features for 2D scatter
top6 = list(feat_rank["feature"].head(6))
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
pair_scores = []
for i in range(len(top6)):
    for j in range(i + 1, len(top6)):
        f1, f2 = top6[i], top6[j]
        clf_pair = RandomForestClassifier(n_estimators=50, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)
        sc = cross_validate(clf_pair, X[[f1, f2]], y_enc, cv=cv3, scoring="accuracy")["test_score"].mean()
        r_pair = float(corr.loc[f1, f2])
        pair_scores.append((f1, f2, sc, r_pair))
pair_scores.sort(key=lambda t: t[2], reverse=True)
print("\nTop 2D feature pairs (3-fold RF accuracy on 2 features):")
for p in pair_scores[:8]:
    print(f"  ({p[0]}, {p[1]}): acc={p[2]:.4f}, r={p[3]:.4f}")

print("\n=== 2. CLASSIFICATION (5-FOLD STRATIFIED CV) ===")
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ]),
    "KNN (k=3, dist)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=3, weights="distance", n_jobs=-1))
    ]),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE),
    "SVM (RBF, C=10)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", random_state=RANDOM_STATE))
    ]),
}

clf_results = []
oof_preds = {}
for name, model in models.items():
    t0_all = time.perf_counter()
    fold_acc, fold_f1m, fold_f1w, fold_pm, fold_rm, fold_fit, fold_pred = [], [], [], [], [], [], []
    y_pred_oof = np.zeros_like(y_enc)
    for train_idx, val_idx in cv5.split(X, y_enc):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y_enc[train_idx], y_enc[val_idx]
        t_fit0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        t_fit1 = time.perf_counter()
        t_pr0 = time.perf_counter()
        yp = model.predict(X_va)
        t_pr1 = time.perf_counter()
        y_pred_oof[val_idx] = yp
        fold_acc.append(accuracy_score(y_va, yp))
        pm, rm, f1m, _ = precision_recall_fscore_support(y_va, yp, average="macro", zero_division=0)
        _, _, f1w, _ = precision_recall_fscore_support(y_va, yp, average="weighted", zero_division=0)
        fold_pm.append(pm)
        fold_rm.append(rm)
        fold_f1m.append(f1m)
        fold_f1w.append(f1w)
        fold_fit.append(t_fit1 - t_fit0)
        fold_pred.append(t_pr1 - t_pr0)
    total_time = time.perf_counter() - t0_all
    oof_preds[name] = y_pred_oof
    res = {
        "model": name,
        "acc_mean": float(np.mean(fold_acc)), "acc_std": float(np.std(fold_acc, ddof=1)),
        "macro_prec_mean": float(np.mean(fold_pm)), "macro_prec_std": float(np.std(fold_pm, ddof=1)),
        "macro_rec_mean": float(np.mean(fold_rm)), "macro_rec_std": float(np.std(fold_rm, ddof=1)),
        "macro_f1_mean": float(np.mean(fold_f1m)), "macro_f1_std": float(np.std(fold_f1m, ddof=1)),
        "weighted_f1_mean": float(np.mean(fold_f1w)), "weighted_f1_std": float(np.std(fold_f1w, ddof=1)),
        "fit_time_mean": float(np.mean(fold_fit)), "fit_time_std": float(np.std(fold_fit, ddof=1)),
        "pred_time_mean": float(np.mean(fold_pred)), "pred_time_std": float(np.std(fold_pred, ddof=1)),
        "total_cv_time": float(total_time),
    }
    clf_results.append(res)
    print(f"  {name:22s} | Acc={res['acc_mean']:.4f}±{res['acc_std']:.4f} | MacroF1={res['macro_f1_mean']:.4f}±{res['macro_f1_std']:.4f} | Fit={res['fit_time_mean']:.2f}±{res['fit_time_std']:.2f}s | Pred={res['pred_time_mean']:.2f}s")

clf_df = pd.DataFrame(clf_results)
clf_df.to_csv(os.path.join(OUT_DIR, "classification_cv_results.csv"), index=False)

# Also check sensitivity to deduplication on best model + RF
X_dedup = df_full.drop_duplicates().drop(columns=["class"])
y_dedup = le.transform(df_full.drop_duplicates()["class"])
dedup_scores = {}
for name in ["KNN (k=3, dist)", "RandomForest", "SVM (RBF, C=10)"]:
    sc = cross_validate(models[name], X_dedup, y_dedup, cv=cv5, scoring="accuracy")["test_score"]
    dedup_scores[name] = (float(sc.mean()), float(sc.std(ddof=1)))
    print(f"  [Dedup {len(X_dedup)} rows] {name}: Acc={sc.mean():.4f}±{sc.std(ddof=1):.4f}")

print("\n=== 3. PER-CLASS METRICS & CONFUSION ANALYSIS (RESEARCH QUESTION) ===")
per_class_all = {}
top_confusions_all = {}
for name, yp in oof_preds.items():
    p, r, f1, sup = precision_recall_fscore_support(y_enc, yp, labels=range(26), zero_division=0)
    df_pc = pd.DataFrame({
        "letter": classes,
        "precision": p,
        "recall": r,
        "f1": f1,
        "support": sup
    })
    per_class_all[name] = df_pc
    df_pc.to_csv(os.path.join(OUT_DIR, f"per_class_{name.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '').replace('=', '')}.csv"), index=False)
    cm = confusion_matrix(y_enc, yp, labels=range(26))
    np.save(os.path.join(OUT_DIR, f"cm_{name.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '').replace('=', '')}.npy"), cm)
    # Undirected confused pairs
    pair_errs = []
    for i in range(26):
        for j in range(i + 1, 26):
            cnt = int(cm[i, j] + cm[j, i])
            if cnt > 0:
                pair_errs.append((classes[i], classes[j], int(cm[i, j]), int(cm[j, i]), cnt))
    pair_errs.sort(key=lambda t: t[4], reverse=True)
    top_confusions_all[name] = pair_errs[:15]

best_name = clf_df.sort_values("acc_mean", ascending=False).iloc[0]["model"]
print(f"\nBest model: {best_name}")
print("Per-class metrics (sorted by F1 ascending, worst 10):")
print(per_class_all[best_name].sort_values("f1").head(10).to_string(index=False))
print("Best 5 classes:")
print(per_class_all[best_name].sort_values("f1", ascending=False).head(5).to_string(index=False))
print("\nTop 12 confused pairs (Best model - SVM):")
for a, b, ab, ba, tot in top_confusions_all[best_name][:12]:
    print(f"  {a} <-> {b}: total={tot} ({a}->{b}: {ab}, {b}->{a}: {ba})")

print("\nTop 10 confused pairs (RandomForest):")
for a, b, ab, ba, tot in top_confusions_all["RandomForest"][:10]:
    print(f"  {a} <-> {b}: total={tot} ({a}->{b}: {ab}, {b}->{a}: {ba})")

print("\nTop 10 confused pairs (LogisticRegression):")
for a, b, ab, ba, tot in top_confusions_all["LogisticRegression"][:10]:
    print(f"  {a} <-> {b}: total={tot} ({a}->{b}: {ab}, {b}->{a}: {ba})")

# Geometric centroids (standardized) of 26 letters to explain confusions
scaler_full = StandardScaler()
X_scaled = scaler_full.fit_transform(X)
df_scaled = pd.DataFrame(X_scaled, columns=cols)
df_scaled["class"] = y.values
centroids_raw = X.copy()
centroids_raw["class"] = y.values
centroids_raw_mean = centroids_raw.groupby("class").mean()
centroids_raw_mean.to_csv(os.path.join(OUT_DIR, "letter_centroids_raw.csv"))
centroids_std_mean = df_scaled.groupby("class").mean()
centroids_std_mean.to_csv(os.path.join(OUT_DIR, "letter_centroids_std.csv"))

# Closest pairs of letter centroids in 16D standardized space
dist_pairs = []
for i in range(26):
    for j in range(i + 1, 26):
        c1, c2 = classes[i], classes[j]
        d_euclid = float(np.linalg.norm(centroids_std_mean.loc[c1].values - centroids_std_mean.loc[c2].values))
        dist_pairs.append((c1, c2, d_euclid))
dist_pairs.sort(key=lambda t: t[2])
print("\nClosest 12 letter centroid pairs in 16D standardized space:")
for c1, c2, d_e in dist_pairs[:12]:
    print(f"  {c1} - {c2}: Euclid dist = {d_e:.3f}")

print("\n=== 4. VALIDATION CURVES ===")
# Curve 1: KNN n_neighbors (uniform)
knn_k_range = [1, 2, 3, 5, 7, 11, 15, 25, 40, 60]
knn_pipe = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(weights="uniform", n_jobs=-1))])
tr_knn, va_knn = validation_curve(
    knn_pipe, X, y_enc, param_name="clf__n_neighbors", param_range=knn_k_range,
    cv=cv5, scoring="accuracy", n_jobs=-1
)
vc_knn = pd.DataFrame({
    "k": knn_k_range,
    "train_mean": tr_knn.mean(axis=1), "train_std": tr_knn.std(axis=1, ddof=1),
    "val_mean": va_knn.mean(axis=1), "val_std": va_knn.std(axis=1, ddof=1)
})
vc_knn.to_csv(os.path.join(OUT_DIR, "val_curve_knn.csv"), index=False)
print("KNN Validation Curve:\n", vc_knn.to_string(index=False))

# Curve 2: RandomForest max_depth
rf_depths = [2, 4, 6, 8, 10, 14, 18, 24, 32, 45]
tr_rf, va_rf = validation_curve(
    RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    X, y_enc, param_name="max_depth", param_range=rf_depths,
    cv=cv5, scoring="accuracy", n_jobs=-1
)
vc_rf = pd.DataFrame({
    "max_depth": rf_depths,
    "train_mean": tr_rf.mean(axis=1), "train_std": tr_rf.std(axis=1, ddof=1),
    "val_mean": va_rf.mean(axis=1), "val_std": va_rf.std(axis=1, ddof=1)
})
vc_rf.to_csv(os.path.join(OUT_DIR, "val_curve_rf.csv"), index=False)
print("\nRF max_depth Validation Curve:\n", vc_rf.to_string(index=False))

# Curve 3: SVM C
svm_c_range = [0.05, 0.2, 1.0, 5.0, 10.0, 30.0, 100.0]
svm_pipe = Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", gamma="scale", random_state=RANDOM_STATE))])
tr_svm, va_svm = validation_curve(
    svm_pipe, X, y_enc, param_name="clf__C", param_range=svm_c_range,
    cv=cv5, scoring="accuracy", n_jobs=-1
)
vc_svm = pd.DataFrame({
    "C": svm_c_range,
    "train_mean": tr_svm.mean(axis=1), "train_std": tr_svm.std(axis=1, ddof=1),
    "val_mean": va_svm.mean(axis=1), "val_std": va_svm.std(axis=1, ddof=1)
})
vc_svm.to_csv(os.path.join(OUT_DIR, "val_curve_svm.csv"), index=False)
print("\nSVM C Validation Curve:\n", vc_svm.to_string(index=False))

print("\n=== 5. CLUSTERING ===")
# 5a. K-Means across k
k_list = [2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 22, 24, 26, 28, 30, 35]
km_rows = []
for k in k_list:
    t0 = time.perf_counter()
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_scaled)
    dt = time.perf_counter() - t0
    sil = silhouette_score(X_scaled, labels, sample_size=5000, random_state=RANDOM_STATE)
    db = davies_bouldin_score(X_scaled, labels)
    ch = calinski_harabasz_score(X_scaled, labels)
    ari = adjusted_rand_score(y_enc, labels)
    nmi = normalized_mutual_info_score(y_enc, labels)
    km_rows.append({
        "k": k, "inertia": float(km.inertia_), "silhouette": float(sil),
        "davies_bouldin": float(db), "calinski_harabasz": float(ch),
        "ari": float(ari), "nmi": float(nmi), "time_s": float(dt)
    })
km_df = pd.DataFrame(km_rows)
km_df.to_csv(os.path.join(OUT_DIR, "clustering_kmeans_sweep.csv"), index=False)
print("K-Means sweep:\n", km_df.to_string(index=False))

# Save K-Means labels for k=10 and k=26 for contingency analysis
for k_save in [6, 10, 20, 26]:
    km = KMeans(n_clusters=k_save, n_init=10, random_state=RANDOM_STATE)
    lbl = km.fit_predict(X_scaled)
    ct = pd.crosstab(y, lbl)
    ct.to_csv(os.path.join(OUT_DIR, f"kmeans_k{k_save}_crosstab.csv"))

# 5b. Agglomerative Clustering (Ward) on stratified sample of 5200 (200/class) due to O(N^2) memory
rng = np.random.RandomState(RANDOM_STATE)
sub_idx = []
for c in range(26):
    idx_c = np.where(y_enc == c)[0]
    chosen = rng.choice(idx_c, size=200, replace=False)
    sub_idx.extend(chosen)
sub_idx = np.array(sub_idx)
X_sub = X_scaled[sub_idx]
y_sub = y_enc[sub_idx]

agg_rows = []
for k in [2, 4, 6, 8, 10, 15, 20, 26, 30]:
    t0 = time.perf_counter()
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
    lbl = agg.fit_predict(X_sub)
    dt = time.perf_counter() - t0
    agg_rows.append({
        "k": k,
        "silhouette": float(silhouette_score(X_sub, lbl)),
        "davies_bouldin": float(davies_bouldin_score(X_sub, lbl)),
        "calinski_harabasz": float(calinski_harabasz_score(X_sub, lbl)),
        "ari": float(adjusted_rand_score(y_sub, lbl)),
        "nmi": float(normalized_mutual_info_score(y_sub, lbl)),
        "time_s": float(dt)
    })
agg_df = pd.DataFrame(agg_rows)
agg_df.to_csv(os.path.join(OUT_DIR, "clustering_agg_sweep.csv"), index=False)
print("\nAgglomerative (Ward, n=5200 stratified) sweep:\n", agg_df.to_string(index=False))

# 5c. Gaussian Mixture Model (EM, full covariance) on full 20,000 samples
gmm_rows = []
for k in [4, 8, 10, 15, 20, 26, 30]:
    t0 = time.perf_counter()
    gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=RANDOM_STATE)
    lbl = gmm.fit_predict(X_scaled)
    dt = time.perf_counter() - t0
    gmm_rows.append({
        "k": k,
        "bic": float(gmm.bic(X_scaled)),
        "aic": float(gmm.aic(X_scaled)),
        "silhouette": float(silhouette_score(X_scaled, lbl, sample_size=5000, random_state=RANDOM_STATE)),
        "davies_bouldin": float(davies_bouldin_score(X_scaled, lbl)),
        "ari": float(adjusted_rand_score(y_enc, lbl)),
        "nmi": float(normalized_mutual_info_score(y_enc, lbl)),
        "time_s": float(dt)
    })
gmm_df = pd.DataFrame(gmm_rows)
gmm_df.to_csv(os.path.join(OUT_DIR, "clustering_gmm_sweep.csv"), index=False)
print("\nGMM (full, N=20000) sweep:\n", gmm_df.to_string(index=False))

# 5d. DBSCAN (density-based) on full 20,000 samples
db_rows = []
for eps in [1.5, 2.0, 2.5, 3.0, 3.5]:
    for ms in [10, 20]:
        t0 = time.perf_counter()
        dbscan = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1)
        lbl = dbscan.fit_predict(X_scaled)
        dt = time.perf_counter() - t0
        n_clusters = len(set(lbl)) - (1 if -1 in lbl else 0)
        n_noise = int((lbl == -1).sum())
        pct_noise = 100.0 * n_noise / len(lbl)
        if n_clusters >= 2:
            mask_valid = lbl != -1
            sil = float(silhouette_score(X_scaled[mask_valid], lbl[mask_valid], sample_size=min(5000, int(mask_valid.sum())), random_state=RANDOM_STATE))
            dbi = float(davies_bouldin_score(X_scaled[mask_valid], lbl[mask_valid]))
        else:
            sil, dbi = np.nan, np.nan
        ari = float(adjusted_rand_score(y_enc, lbl))
        nmi = float(normalized_mutual_info_score(y_enc, lbl))
        db_rows.append({
            "eps": eps, "min_samples": ms, "n_clusters": n_clusters,
            "n_noise": n_noise, "pct_noise": round(pct_noise, 2),
            "silhouette_non_noise": sil, "davies_bouldin_non_noise": dbi,
            "ari": ari, "nmi": nmi, "time_s": float(dt)
        })
db_df = pd.DataFrame(db_rows)
db_df.to_csv(os.path.join(OUT_DIR, "clustering_dbscan_sweep.csv"), index=False)
print("\nDBSCAN sweep:\n", db_df.to_string(index=False))

# Save summary JSON
summary = {
    "shape": list(X.shape),
    "n_classes": int(y.nunique()),
    "missing_total": int(X.isna().sum().sum()),
    "n_dup_full": n_dup_full,
    "n_dup_X": n_dup_X,
    "n_conflict_vectors": n_conflict_vectors,
    "rows_with_iqr_outlier": rows_with_outlier,
    "pct_rows_with_iqr_outlier": round(100.0 * rows_with_outlier / len(X), 2),
    "min_class": [str(class_counts.idxmin()), int(class_counts.min())],
    "max_class": [str(class_counts.idxmax()), int(class_counts.max())],
    "imbalance_ratio": round(float(class_counts.max() / class_counts.min()), 4),
    "pairs_corr_gt_09": len(pairs_gt_09),
    "top_corr_pairs": pairs[:10],
    "top_2d_pairs": pair_scores[:6],
    "dedup_sensitivity": dedup_scores,
    "best_model": best_name,
    "top_confusions_best": top_confusions_all[best_name][:15],
    "top_confusions_rf": top_confusions_all["RandomForest"][:10],
    "top_confusions_lr": top_confusions_all["LogisticRegression"][:10],
    "closest_centroids": dist_pairs[:12],
}
with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\nALL EXPERIMENTS DONE!")
