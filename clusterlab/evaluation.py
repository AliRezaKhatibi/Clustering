"""Noise-aware metrics and a repeated-seed benchmark."""
import time
import numpy as np
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score)
from sklearn.preprocessing import StandardScaler
from .algorithms import cluster


def evaluate(x, labels, reference=None):
    labels = np.asarray(labels)
    x = np.asarray(x)
    keep = labels != -1
    k = len(np.unique(labels[keep]))
    result = {"clusters": k, "coverage": float(keep.mean()), "silhouette": None,
              "davies_bouldin": None, "calinski_harabasz": None, "ari": None, "nmi": None}
    if 2 <= k < int(keep.sum()):
        z = StandardScaler().fit_transform(x)[keep]
        result.update(silhouette=float(silhouette_score(z, labels[keep])),
                      davies_bouldin=float(davies_bouldin_score(z, labels[keep])),
                      calinski_harabasz=float(calinski_harabasz_score(z, labels[keep])))
    if reference is not None:
        reference = np.asarray(reference)
        valid = reference != -1
        if len(np.unique(reference[valid])) >= 2:
            # Include predicted noise as a label on reference-assigned rows;
            # never silently discard missed points.
            result.update(ari=float(adjusted_rand_score(reference[valid], labels[valid])),
                          nmi=float(normalized_mutual_info_score(reference[valid], labels[valid])))
    return result


def run(x, reference, method, k=3, seed=42, scale=True):
    start = time.perf_counter()
    labels = cluster(x, method, k, seed, scale)
    elapsed = time.perf_counter()-start
    return labels, {**evaluate(x, labels, reference), "seconds": elapsed}


def stability(x, method, k=3, seeds=(42, 43, 44, 45)):
    """Pairwise ARI on the same observations across algorithm seeds."""
    predictions = [cluster(x, method, k, seed) for seed in seeds]
    return [float(adjusted_rand_score(a, b)) for i, a in enumerate(predictions) for b in predictions[i+1:]]
