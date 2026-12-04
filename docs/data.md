# Data dictionary

The atlas contains 120 deterministic synthetic datasets: 15 families, eight integer seeds (42–49), 120 samples each. Every CSV has numeric features x1...xd and a reference_label column. Label -1 describes unassigned generator rows or an unstructured null, never a mathematically established real anomaly.

The manifest records family, seed, sample and feature counts, number of assigned reference groups and unassigned count. Features are rounded to six decimal places in CSVs; benchmarks use full-precision generated data. The first two raw dimensions are depicted when there are two; higher-dimensional data is visualized by PCA. Plot axis ranges are independently normalized for display; distances must be computed from the numerical data.

The ten datasets under data/projects are synthetic scenarios with named numerical features, not records of actual customers, facilities or locations. Units and offsets are illustrative. No individual or operational conclusion is justified.

Original Mall_Customers.csv and iris.csv are preserved unchanged. The Iris lesson uses scikit-learn's packaged Iris dataset. Mall analysis uses two numeric features and does not have known true cluster labels.
