"""Compare sparse moment orders and training sizes on fixed test folds."""

import argparse
from itertools import product
from math import comb
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.soft import HyperbolicSVMSoftSOSSparsePrimal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--orders", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--C", type=float, default=10.0)
    args = parser.parse_args()
    if min(args.orders) < 2 or any(not 0 < f <= 1 for f in args.fractions):
        parser.error("Use orders >= 2 and training fractions in (0, 1].")
    if args.folds < 2 or args.C <= 0:
        parser.error("Use at least two folds and C > 0.")

    X, y = np.load(args.data), np.load(args.labels).reshape(-1)
    if X.ndim != 2 or len(X) != len(y):
        parser.error("Expected a 2D feature array and one label per row.")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or counts.min() < args.folds:
        parser.error("Each class must have at least one sample per fold.")
    folds = list(StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    ).split(X, y))
    subsets = {}
    for fraction in dict.fromkeys(args.fractions):
        subsets[fraction] = []
        for i, (train, test) in enumerate(folds):
            if fraction < 1:
                try:
                    train, _ = train_test_split(
                        train, train_size=fraction, stratify=y[train],
                        random_state=args.seed + i,
                    )
                except ValueError as exc:
                    parser.error(f"Training fraction {fraction}: {exc}")
            if len(np.unique(y[train])) != len(classes):
                parser.error(f"Training fraction {fraction} drops a class.")
            subsets[fraction].append((train, test))

    d = X.shape[1]
    print(f"Samples: {len(X)}; input features: {d}; classes: {len(classes)}; "
          f"folds: {args.folds}; C: {args.C}; seed: {args.seed}\n")
    print("| Order | Training fraction | Train rows/fold | Test rows/fold | "
          "Moment block side | Fit time total (s) | Test accuracy mean ± SD | Weighted F1 | Status |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---|", flush=True)
    failed = False
    for order, fraction in product(dict.fromkeys(args.orders), subsets):
        splits = subsets[fraction]
        times, accuracy, scores = [], [], []
        status = "completed"
        for train, test in splits:
            model = HyperbolicSVMSoftSOSSparsePrimal(args.C, multi_class="ovr")
            try:
                start = perf_counter()
                model.fit(X[train], y[train], kappa=order)
                times.append(perf_counter() - start)
                predicted = model.predict(X[test])
                accuracy.append(float(np.mean(predicted == y[test])))
                scores.append(f1_score(y[test], predicted, average="weighted"))
            except Exception as exc:
                failed = True
                status = f"failed ({len(accuracy)}/{args.folds} folds)"
                print(f"order={order} fraction={fraction}: {exc}", file=sys.stderr)
                break
        train_sizes = [len(train) for train, _ in splits]
        test_sizes = [len(test) for _, test in splits]
        block_side = comb(d + 1 + order, order)
        metrics = (
            f"{sum(times):.3f} | {statistics.mean(accuracy):.2%} ± "
            f"{statistics.pstdev(accuracy):.2%} | {statistics.mean(scores):.2%}"
            if status == "completed" else "— | — | —"
        )
        print(f"| {order} | {fraction:g} | {min(train_sizes)}–{max(train_sizes)} | "
              f"{min(test_sizes)}–{max(test_sizes)} | {block_side} | {metrics} | {status} |",
              flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
