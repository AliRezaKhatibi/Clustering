"""Comparable estimators with explicit settings, plus educational NumPy algorithms."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import (KMeans, MiniBatchKMeans, BisectingKMeans,
    AgglomerativeClustering, DBSCAN, HDBSCAN, OPTICS, SpectralClustering,
    AffinityPropagation, MeanShift, Birch)
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler

METHODS = (
    "kmeans", "minibatch", "bisecting", "ward", "complete", "average",
    "single", "dbscan", "hdbscan", "optics", "spectral_rbf", "spectral_neighbors",
    "affinity", "meanshift", "birch", "gmm_full", "gmm_diag", "bayesian_gmm",
    "numpy_kmeans", "kmedoids",
)


def numpy_kmeans(x, k, seed=42, steps=100, trace=False):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    history = [centers.copy()]
    for _ in range(steps):
        labels = cdist(x, centers).argmin(axis=1)
        updated = np.array([x[labels == i].mean(axis=0) if np.any(labels == i) else centers[i] for i in range(k)])
        history.append(updated.copy())
        if np.allclose(updated, centers):
            centers = updated
            break
        centers = updated
    labels = cdist(x, centers).argmin(axis=1)
    return (labels, history) if trace else labels


def kmedoids(x, k, seed=42, steps=50):
    """Small-data alternating medoid assignment; not full PAM swap search."""
    d = cdist(x, x)
    medoids = np.random.default_rng(seed).choice(len(x), k, replace=False)
    for _ in range(steps):
        y = d[:, medoids].argmin(axis=1)
        updated = medoids.copy()
        for i in range(k):
            members = np.flatnonzero(y == i)
            if len(members):
                updated[i] = members[d[np.ix_(members, members)].sum(axis=1).argmin()]
        if np.array_equal(updated, medoids):
            break
        medoids = updated
    return d[:, medoids].argmin(axis=1)


def cluster(x, method, k=3, seed=42, scale=True):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 2 <= k < len(x):
        raise ValueError("finite two-dimensional features and 2 <= k < n required")
    z = StandardScaler().fit_transform(x) if scale else x.copy()
    if method == "numpy_kmeans":
        return numpy_kmeans(z, k, seed)
    if method == "kmedoids":
        return kmedoids(z, k, seed)
    if method in {"ward", "complete", "average", "single"}:
        model = AgglomerativeClustering(n_clusters=k, linkage=method)
    else:
        options = {
            "kmeans": lambda: KMeans(n_clusters=k, n_init=10, random_state=seed),
            "minibatch": lambda: MiniBatchKMeans(n_clusters=k, n_init=10, random_state=seed, batch_size=32),
            "bisecting": lambda: BisectingKMeans(n_clusters=k, random_state=seed),
            "dbscan": lambda: DBSCAN(eps=.38, min_samples=5),
            "hdbscan": lambda: HDBSCAN(min_cluster_size=8),
            "optics": lambda: OPTICS(min_samples=5, xi=.05, min_cluster_size=.08),
            "spectral_rbf": lambda: SpectralClustering(n_clusters=k, affinity="rbf", random_state=seed),
            "spectral_neighbors": lambda: SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=10, random_state=seed),
            "affinity": lambda: AffinityPropagation(random_state=seed, damping=.8),
            "meanshift": lambda: MeanShift(),
            "birch": lambda: Birch(n_clusters=k, threshold=.35),
            "gmm_full": lambda: GaussianMixture(n_components=k, covariance_type="full", random_state=seed),
            "gmm_diag": lambda: GaussianMixture(n_components=k, covariance_type="diag", random_state=seed),
            "bayesian_gmm": lambda: BayesianGaussianMixture(n_components=k, random_state=seed, max_iter=500),
        }
        if method not in options:
            raise ValueError(f"Unknown method: {method}")
        model = options[method]()
    return model.fit_predict(z)
