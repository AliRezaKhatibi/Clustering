"""Run an example or evaluate a CSV without a notebook."""
import argparse
import json
import pandas as pd
from .algorithms import METHODS
from .datasets import FAMILIES, make_dataset
from .evaluation import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--family", choices=FAMILIES)
    source.add_argument("--csv")
    parser.add_argument("--method", choices=METHODS, default="kmeans")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labels-out")
    args = parser.parse_args()
    if args.csv:
        frame = pd.read_csv(args.csv)
        reference = frame.pop("reference_label").to_numpy() if "reference_label" in frame else None
        x = frame.to_numpy(dtype=float)
    else:
        x, reference = make_dataset(args.family, args.seed)
    labels, metrics = run(x, reference, args.method, args.k, args.seed)
    print(json.dumps(metrics, indent=2))
    if args.labels_out:
        pd.DataFrame({"cluster": labels}).to_csv(args.labels_out, index=False)


if __name__ == "__main__":
    main()
