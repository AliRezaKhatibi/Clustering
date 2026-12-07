<div align="center">

<img src="assets/banner.svg" alt="XVARNA Clustering Lab" width="100%">

# XVARNA Clustering Lab

**From geometry to discovery — a reproducible unsupervised learning laboratory.**

[![version](https://img.shields.io/badge/version-0.1.0-44c4c0)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-4475ba)](pyproject.toml)
[![CI](https://github.com/AliRezaKhatibi/Clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/AliRezaKhatibi/Clustering/actions/workflows/ci.yml)
[![Data](https://img.shields.io/badge/synthetic_CSVs-120-bc8df5)](data/synthetic/manifest.csv)

[Quickstart](#quickstart) · [Learning path](#learning-path) · [Projects](#practical-projects) · [Atlas](#synthetic-data-atlas) · [Research](docs/research.md)

</div>

## What is inside?

| Collection | Contents |
|---|---|
| Algorithms | 20 configurations across partitioning, hierarchy, density, spectral and mixtures |
| Data atlas | 15 geometries × 8 seeds = 120 reproducible synthetic CSVs |
| Learning | 14 runnable notebooks with recorded outputs |
| Applied laboratory | 13 project notebooks, including 10 synthetic CSV case studies |
| Benchmark | 600 measured runs (15 geometries × 2 seeds × 20 configurations) |
| Visualization | 51 scatter diagrams, comparison gallery and animated Lloyd illustration |
| Original material | Mall and Iris notebooks, CSVs and HTML exports preserved |

## Quickstart

```bash
git clone https://github.com/AliRezaKhatibi/Clustering.git
cd Clustering
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[notebooks]"
python -m clusterlab.cli --family moons --method spectral_neighbors --k 2
jupyter lab
```

Open the notebook collection from the repository root. See [the gallery](docs/gallery.html) locally in a browser; GitHub's file viewer may display HTML source rather than execute JavaScript. No server is required.

Run the verification suite and regenerate evidence:

```bash
python -m unittest discover -s tests -v
python scripts/build_lab.py
```

## Learning path

| Module | Topics |
|---|---|
| [01](notebooks/01_geometry.ipynb) · [02](notebooks/02_lloyd.ipynb) | Geometry and Lloyd's algorithm |
| [03](notebooks/03_scaling.ipynb) · [04](notebooks/04_choose_k.ipynb) | Scaling and the choice of k |
| [05](notebooks/05_hierarchy.ipynb) · [06](notebooks/06_density.ipynb) | Linkage, noise and density |
| [07](notebooks/07_nonconvex.ipynb) · [08](notebooks/08_mixture.ipynb) | Nonconvex groups and probabilistic mixtures |
| [09](notebooks/09_highdim.ipynb) · [10](notebooks/10_stability.ipynb) | PCA, dimensionality and stability |
| [11](notebooks/11_null.ipynb) · [12](notebooks/12_benchmark.ipynb) | Null examples and scientific benchmark |
| [13](notebooks/13_iris.ipynb) · [14](notebooks/14_mall.ipynb) | Real-data exploration |

<p align="center"><img src="assets/moons_kmeans.svg" width="48%" alt="Kmeans on moons"> <img src="assets/moons_spectral_neighbors.svg" width="48%" alt="Spectral on moons"></p>

The same nonlinear geometry can give strikingly different partitions. No method is universally best.

## Synthetic data atlas

| Geometry | Illustration | Geometry | Illustration |
|---|---|---|---|
| Spherical | <img src="assets/blobs.svg" width="180" alt="Spherical clusters"> | Overlapping | <img src="assets/overlap.svg" width="180" alt="Overlapping clusters"> |
| Anisotropic | <img src="assets/anisotropic.svg" width="180" alt="Elongated anisotropic clusters"> | Imbalanced | <img src="assets/imbalanced.svg" width="180" alt="Unequal cluster sizes"> |
| Moons | <img src="assets/moons.svg" width="180" alt="Two interlocking crescent-shaped clusters"> | Rings | <img src="assets/rings.svg" width="180" alt="Concentric ring-shaped clusters"> |
| Spirals | <img src="assets/spirals.svg" width="180" alt="Intertwined spiral clusters"> | Outliers | <img src="assets/outliers.svg" width="180" alt="Clusters with isolated outliers"> |
| Unequal density | <img src="assets/unequal_density.svg" width="180" alt="Clusters with differing point densities"> | High dimensional | <img src="assets/high_dim.svg" width="180" alt="Projection of high-dimensional data"> |
| Manifold | <img src="assets/manifold.svg" width="180" alt="Projected manifold geometry"> | Null | <img src="assets/uniform_null.svg" width="180" alt="Uniform null data without planted clusters"> |
| Grid | <img src="assets/grid.svg" width="180" alt="Grid-arranged clusters"> | Mixed scale | <img src="assets/mixed_scale.svg" width="180" alt="Clusters at different feature scales"> |
| Bridges | <img src="assets/bridges.svg" width="180" alt="Clusters connected by bridge points"> | | |

See the [manifest](data/synthetic/manifest.csv) and [data dictionary](docs/data.md).

## Practical projects

These are educational simulations, not operational models or real customer records. Each case contains a CSV, executed notebook, exploratory questions, metrics and two visualization outputs.

| Domain | Notebook | Research question |
|---|---|---|
| Retail | [Customer segments](projects/retail_segments.ipynb) | Distinct purchase patterns |
| Industry | [Machine regimes](projects/factory_regimes.ipynb) | Unequal dispersion |
| Energy | [Energy profiles](projects/energy_profiles.ipynb) | Incompatible units |
| Transport | [Urban mobility](projects/urban_mobility.ipynb) | Nonlinear demand structure |
| Environment | [Water quality](projects/water_quality.ipynb) | Unassigned readings |
| Logistics | [Warehouse zones](projects/warehouse_layout.ipynb) | Sensitivity to k |
| Audio | [Music features](projects/music_features.ipynb) | Overlapping styles |
| Agriculture | [Crop conditions](projects/crop_conditions.ipynb) | Minority groups |
| Materials | [Microstructure](projects/material_microstructure.ipynb) | Concentric patterns |
| Manufacturing | [Quality-control null](projects/quality_control_null.ipynb) | False structure in noise |
| Computer vision | [Image palette](projects/image_palette.ipynb) | RGB quantization error |
| NLP | [Text topics](projects/text_topics.ipynb) | TF-IDF topic discovery |
| Time series | [Temporal patterns](projects/temporal_patterns.ipynb) | Daily profile clustering |

## Algorithm families

| Family | Available configurations |
|---|---|
| Centroid / medoid | K-means, MiniBatch, Bisecting, NumPy Lloyd, alternating k-medoids |
| Hierarchical | Ward, complete, average, single |
| Density | DBSCAN, HDBSCAN, OPTICS |
| Graph / kernel | spectral RBF, spectral nearest neighbors |
| Adaptive | affinity propagation, mean shift, BIRCH |
| Mixture | full GMM, diagonal GMM, Bayesian GMM |

These are 20 configurations, not 20 unrelated mathematical algorithms. The medoid implementation is educational alternating optimization, not full PAM.

<p align="center"><img src="assets/lloyd.svg" width="620" alt="Animated Lloyd assignment and center progression"></p>

## Scientific evaluation

Download [raw benchmark measurements](results/benchmark.csv) or [per-method summaries](results/summary.csv).

- Every fit uses features only; generated reference labels are used for external evaluation.
- Fixed configurations—not tuned on benchmark labels—compare ARI, NMI, silhouette, Davies–Bouldin, Calinski–Harabasz, coverage and elapsed time.
- Cluster-count-aware methods receive a reference-derived k as an explicit **oracle-k** exploratory comparison, not a fully blind discovery benchmark.
- Internal metrics exclude predicted noise; report coverage alongside them. External metrics score only assigned reference rows, counting predicted noise as a label.
- Null examples have no external reference scores. Undefined metrics stay blank instead of being replaced by zero.
- Timing is descriptive and hardware-dependent; no speed ranking claim is made.

See [protocol and limitations](docs/research.md).

## Repository map

```text
clusterlab/        reusable algorithms, datasets, evaluation, CLI
data/synthetic/    120 CSVs + manifest
data/projects/     10 scenario datasets
notebooks/         14 lessons
projects/          13 applied notebooks
assets/            SVG illustrations and animation
results/           raw measurements and summaries
scripts/           reproducible generation
tests/             automated regression tests
docs/              gallery and scientific protocol
```

## Original examples

- [Mall segmentation notebook](Code_Mall.ipynb) · [HTML export](Mall.html)
- [Iris supervised KNN classification notebook](code_iris.ipynb) · [HTML export](iris.html)

The original notebooks and corresponding datasets were retained. KNN classification is supervised learning; it is not a clustering algorithm.

---

Designed and maintained by **XVARNA**.

