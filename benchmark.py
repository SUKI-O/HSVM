"""Run the train.py model matrix and write Markdown and CSV summaries."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("tree_1", "fashion-mnist", "cifar")
MODELS = ("euclidean", "gd", "sdp", "moment")
METRICS = ("train_acc", "test_acc", "test_f1", "optimality_gap")
FIELDS = (
    "dataset",
    "model",
    "samples",
    "features",
    "classes",
    "status",
    "wall_seconds",
    "cv_seconds",
    "train_acc_mean",
    "test_acc_mean",
    "test_acc_std",
    "test_f1_mean",
    "relaxation_gap_mean",
    "relaxation_gap_max",
    "mosek_nonoptimal_statuses",
    "log",
)


def summarize(row, result):
    folds = [value for key, value in result.items() if key.startswith("fold_")]
    row["cv_seconds"] = result["time"]
    for metric in METRICS:
        values = [fold[metric] for fold in folds if metric in fold]
        if metric == "optimality_gap":
            values = [gap for per_class in values for gap in per_class.values()]
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            continue
        name = "relaxation_gap" if metric == "optimality_gap" else metric
        row[f"{name}_mean"] = float(values.mean())
        if metric == "test_acc":
            row["test_acc_std"] = statistics.pstdev(values.tolist())
        if metric == "optimality_gap":
            row["relaxation_gap_max"] = float(values.max())


def write_tables(output, rows):
    with (output / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (output / "comparison.md").open("w") as file:
        print("| " + " | ".join(FIELDS) + " |", file=file)
        print("|" + "---|" * len(FIELDS), file=file)
        for row in rows:
            values = [row.get(field, "—") for field in FIELDS]
            cells = [
                f"{value:.6g}" if isinstance(value, float) else str(value)
                for value in values
            ]
            print("| " + " | ".join(cells) + " |", file=file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=730)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--kappa", type=int, default=2)
    parser.add_argument("--rho", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=3600, help="Seconds per run")
    parser.add_argument("--output", type=Path, default=ROOT / "result")
    parser.add_argument("--verbose", action="store_true", help="Include MOSEK logs")
    args = parser.parse_args()
    if args.folds < 2 or args.timeout <= 0:
        parser.error("Use at least two folds and a positive timeout")

    args.output.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="benchmark-", dir=args.output.resolve()))
    print(f"Results: {output}", flush=True)
    (output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    rows = []
    for dataset, model in itertools.product(
        dict.fromkeys(args.datasets), dict.fromkeys(args.models)
    ):
        run = output / f"{dataset}__{model}"
        run.mkdir()
        (run / "data").symlink_to(ROOT / "data", target_is_directory=True)
        X = np.load(ROOT / "data" / dataset / "X_lorentz.npy", mmap_mode="r")
        y = np.load(ROOT / "data" / dataset / "y.npy", mmap_mode="r")
        command = [
            sys.executable,
            "-u",
            str(ROOT / "src" / "train.py"),
            "--data",
            dataset,
            "--model",
            model,
            "--folds",
            str(args.folds),
            "--seed",
            str(args.seed),
            "--C",
            str(args.C),
            "--kappa",
            str(args.kappa),
            "--rho",
            str(args.rho),
        ]
        if args.verbose:
            command.append("--verbose")
        log = run / "train.log"
        row = dict(
            dataset=dataset,
            model=model,
            samples=len(X),
            features=X.shape[1],
            classes=len(np.unique(y)),
            log=str(log.relative_to(output)),
        )
        start = perf_counter()
        with log.open("w") as file:
            try:
                process = subprocess.run(
                    command,
                    cwd=run,
                    stdout=file,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                )
                row["status"] = (
                    "completed"
                    if process.returncode == 0
                    else f"failed ({process.returncode})"
                )
            except subprocess.TimeoutExpired:
                row["status"] = "timeout"
        row["wall_seconds"] = perf_counter() - start
        with log.open(errors="replace") as file:
            statuses = {
                match
                for line in file
                for match in re.findall(r"MOSEK returned (solsta\.\w+)", line)
            }
        if statuses:
            row["mosek_nonoptimal_statuses"] = ", ".join(sorted(statuses))
        if row["status"] == "completed":
            reports = list(run.glob("result/*/info.json"))
            if len(reports) == 1:
                summarize(row, json.loads(reports[0].read_text()))
            else:
                row["status"] = "missing results"
        rows.append(row)
        write_tables(output, rows)
        print(f"{dataset} / {model}: {row['status']}", flush=True)
    return int(any(row["status"] != "completed" for row in rows))


if __name__ == "__main__":
    sys.exit(main())
