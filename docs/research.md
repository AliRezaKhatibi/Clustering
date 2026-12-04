# Research protocol

## Questions

1. What happens when Euclidean centroid assumptions do not hold?
2. How do distance scale, linkage and density rejection alter partitions?
3. What differs between internal validation and agreement with known generative groups?
4. Can a null sample still give apparent clusters?

## Evaluation

Use the same generated observations for all methods per family and seed. Standardize features by default. Clusterers receive no reference labels as features; methods needing a target count receive a generator-derived k, an oracle assumption that limits interpretation. Null control uses k=3 arbitrarily. Density methods infer the number of groups with fixed parameters and may reject many observations.

ARI and NMI exclude generator-unassigned rows, but predicted noise is retained as a distinct label. Internal metrics exclude predicted noise and can reward small high-quality subsets; report coverage. Metrics remain undefined for degenerate cases. Timings include standardization and fitting but exclude scoring. Warnings are counted, not silently interpreted as success.

The committed 600 runs compare two seeds at n=120. They are descriptive and not evidence for statistically significant superiority. A rigorous follow-up should increase n, seed repetitions, feature dimensionality and independent datasets, select hyperparameters without consulting reference labels, and report uncertainty and computational environment.

## Mathematical reading map

- Lloyd, S. (1982), Least squares quantization in PCM — [DOI](https://doi.org/10.1109/TIT.1982.1056489).
- Ester et al. (1996), A density-based algorithm for discovering clusters in large spatial databases with noise — [KDD proceedings](https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf).
- Von Luxburg (2007), A tutorial on spectral clustering — [DOI](https://doi.org/10.1007/s11222-007-9033-z).
- Rousseeuw (1987), Silhouettes: a graphical aid to interpretation and validation of cluster analysis — [DOI](https://doi.org/10.1016/0377-0427(87)90125-7).
- [Scikit-learn clustering user guide](https://scikit-learn.org/stable/modules/clustering.html) and [mixture models](https://scikit-learn.org/stable/modules/mixture.html).

## Exercises

Derive Lloyd's alternating minimization; compare linkage distances; plot an epsilon sensitivity curve; compare covariance structures by BIC; design a bootstrap stability experiment; test a null calibration rather than choosing an arbitrary number of groups. Never use a two-dimensional illustration as evidence of high-dimensional validity.
