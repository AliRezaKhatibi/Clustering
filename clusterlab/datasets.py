"""Seeded synthetic scenarios; labels describe generator groups, not universal truth."""
from pathlib import Path
import csv
import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons

FAMILIES = {
    "blobs": "Separated spherical groups",
    "overlap": "Overlapping groups",
    "anisotropic": "Elongated rotated groups",
    "unequal_density": "Different within-group dispersion",
    "imbalanced": "Unequal group sizes",
    "moons": "Two nonlinear arcs",
    "rings": "Concentric rings",
    "spirals": "Interleaved spirals",
    "outliers": "Blobs with uniform anomalies",
    "high_dim": "Signal mixed with irrelevant dimensions",
    "manifold": "Curved three-dimensional surface",
    "uniform_null": "No generated clusters",
    "grid": "Nine spatial cells",
    "mixed_scale": "Features with incompatible units",
    "bridges": "Two groups connected by a sparse bridge",
}


def make_dataset(family, seed=42, n=120):
    if family not in FAMILIES or n < 60:
        raise ValueError("known family and at least 60 samples required")
    rng = np.random.default_rng(seed)
    centers = [[-3, -2], [3, -1], [0, 3]]
    if family == "moons":
        x, y = make_moons(n_samples=n, noise=.075, random_state=seed)
    elif family == "rings":
        x, y = make_circles(n_samples=n, noise=.035, factor=.38, random_state=seed)
    elif family == "spirals":
        y = np.arange(n) % 2
        t = rng.uniform(.25, 2.8 * np.pi, n)
        theta = t + y * np.pi
        x = np.c_[t * np.cos(theta), t * np.sin(theta)] + rng.normal(0, .13, (n, 2))
    elif family == "uniform_null":
        x, y = rng.uniform(-4, 4, (n, 2)), np.full(n, -1)
    elif family == "grid":
        x, y = make_blobs(n_samples=n, centers=[(i*3, j*3) for i in range(3) for j in range(3)], cluster_std=.32, random_state=seed)
    elif family == "imbalanced":
        x, y = make_blobs(n_samples=[n*7//10, n*2//10, n-n*7//10-n*2//10], centers=centers, cluster_std=.55, random_state=seed)
    elif family in {"outliers", "bridges"}:
        m = n//8
        x, y = make_blobs(n_samples=n-m, centers=[[-3, 0], [3, 0]], cluster_std=.55, random_state=seed)
        extra = rng.uniform(-6, 6, (m, 2)) if family == "outliers" else np.c_[rng.uniform(-2.2, 2.2, m), rng.normal(0, .1, m)]
        x, y = np.vstack([x, extra]), np.r_[y, np.full(m, -1)]
    else:
        std = 1.65 if family == "overlap" else [.2, .8, 1.5] if family == "unequal_density" else .62
        x, y = make_blobs(n_samples=n, centers=centers, cluster_std=std, random_state=seed)
        if family == "anisotropic":
            x = x @ np.array([[.7, 1.7], [.1, .35]])
        elif family == "high_dim":
            x = np.c_[x, rng.normal(0, 2.0, (n, 6))]
        elif family == "manifold":
            x = np.c_[x, x[:, 0]**2/4 + rng.normal(0, .15, n)]
        elif family == "mixed_scale":
            x[:, 1] *= 100
    order = rng.permutation(n)
    return x[order], y[order]


def save_atlas(directory, seeds=range(42, 50), n=120):
    """Write actual CSVs and a manifest, with deterministic ordering."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for family, description in FAMILIES.items():
        for seed in seeds:
            x, y = make_dataset(family, seed, n)
            name = f"{family}_{seed}.csv"
            np.savetxt(directory / name, np.c_[x, y], fmt=["%.6f"]*x.shape[1]+["%d"], delimiter=",", comments="", header=",".join([f"x{i+1}" for i in range(x.shape[1])]+["reference_label"]))
            rows.append([name, family, seed, n, x.shape[1], len(set(y)-{-1}), int((y == -1).sum()), description])
    with (directory / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["file", "family", "seed", "n", "features", "reference_groups", "unassigned", "description"])
        writer.writerows(rows)
    return rows
