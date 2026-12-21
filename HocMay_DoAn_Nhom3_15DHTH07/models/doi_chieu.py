"""Bản thư viện (scikit-learn, SciPy) dùng để đối chiếu với các thuật toán tự viết."""

import numpy as np
from scipy.cluster.hierarchy import cophenet as scipy_cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def pca_sklearn(Z_tr, n_components=None):
    """PCA của scikit-learn để so với `models/giam_chieu.py`."""
    Z = np.asarray(Z_tr, dtype=np.float64)
    sk = SklearnPCA(n_components=n_components)
    sk.fit(Z)
    return {
        "mean": sk.mean_,
        "Vt": sk.components_,
        "phuong_sai": sk.explained_variance_,
        "ty_le": sk.explained_variance_ratio_,
        "Z_proj": sk.transform(Z),
    }


def kmeans_sklearn(X, k, init='k-means++', n_init=10, max_iter=300, tol=0.0001, seed=0):
    """KMeans (Lloyd) của scikit-learn để so với `models/kmeans.py`."""
    n_init_eff = 1 if isinstance(init, np.ndarray) else int(n_init)
    sk = SklearnKMeans(
        n_clusters=int(k), init=init, n_init=n_init_eff,
        max_iter=int(max_iter), tol=float(tol), algorithm="lloyd", random_state=int(seed),
    )
    sk.fit(np.asarray(X, dtype=float))
    return {"tam": sk.cluster_centers_, "nhan": sk.labels_.astype(np.int64), "sse": float(sk.inertia_)}


def ward_scipy(X, k):
    """Ward linkage của SciPy để so với `models/phan_cap.py`."""
    X_arr = np.asarray(X, dtype=np.float64)
    Z = linkage(X_arr, method="ward")
    nhan = fcluster(Z, t=int(k), criterion="maxclust") - 1
    coph, _ = scipy_cophenet(Z, pdist(X_arr))
    return {"Z": Z, "nhan": nhan.astype(np.int64), "cophenetic": float(coph)}


def chi_so_sklearn(X, y_true, nhan):
    """ARI, NMI và Silhouette của scikit-learn để so với độ đo tự viết."""
    sil_val = 0.0
    if len(np.unique(nhan)) >= 2:
        sil_val = float(silhouette_score(X, nhan, metric="euclidean"))
    return {
        "ari": float(adjusted_rand_score(y_true, nhan)),
        "nmi": float(normalized_mutual_info_score(y_true, nhan, average_method="arithmetic")),
        "sil": sil_val,
    }
