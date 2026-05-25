"""
Summarize evaluation results across seeds.
Reads eval_results_*.json files from results/seed*/condition/ directories
and prints mean ± std tables for all metrics.

Usage:
    python summarize.py --results_dir ./results
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np


CONDITIONS = ["base_direct", "base_cot", "finetuned_direct"]
DATASETS = ["popqa", "triviaqa"]
SEEDS = [42, 112, 876]


def compute_metrics(results: list[dict]) -> dict:
    """Compute all metrics from a list of per-example result dicts."""
    parsed = [r for r in results if r.get("confidence") is not None]
    if not parsed:
        return {}

    n_total = len(results)
    unparsed_rate = 1 - len(parsed) / n_total
    accuracy = sum(r["correct"] for r in parsed) / len(parsed)

    high = [r for r in parsed if r["confidence"] == "high"]
    low  = [r for r in parsed if r["confidence"] == "low"]
    high_acc  = sum(r["correct"] for r in high) / len(high) if high else float("nan")
    low_acc   = sum(r["correct"] for r in low)  / len(low)  if low  else float("nan")
    high_rate = len(high) / len(parsed)

    # ECE
    conf_map = {"high": 0.9, "low": 0.1}
    ece = 0.0
    for conf_label, bucket in [("high", high), ("low", low)]:
        if not bucket:
            continue
        acc = sum(r["correct"] for r in bucket) / len(bucket)
        ece += (len(bucket) / len(parsed)) * abs(conf_map[conf_label] - acc)

    # Calibration gap
    cal_gap = high_acc - low_acc if high and low else float("nan")

    return {
        "n": len(parsed),
        "unparsed_rate": unparsed_rate,
        "accuracy": accuracy,
        "ece": ece,
        "high_conf_acc": high_acc,
        "low_conf_acc": low_acc,
        "high_conf_rate": high_rate,
        "calibration_gap": cal_gap,
    }


def load_results(results_dir: str, condition: str, dataset: str, seed: int) -> list[dict] | None:
    """Load raw results JSON for a given condition/dataset/seed."""
    # Try both prompt mode suffixes
    for mode in ["direct", "cot"]:
        path = os.path.join(
            results_dir,
            f"seed{seed}",
            condition,
            f"eval_results_{dataset}_{mode}.json",
        )
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def mean_std(values: list[float]) -> str:
    values = [v for v in values if not np.isnan(v)]
    if not values:
        return "   n/a  "
    m = np.mean(values)
    s = np.std(values)
    return f"{m:.3f} ± {s:.3f}"


def print_table(dataset: str, all_metrics: dict):
    """Print a formatted table for one dataset."""
    metrics = ["ece", "accuracy", "high_conf_acc", "low_conf_acc", "high_conf_rate", "calibration_gap", "unparsed_rate"]
    labels  = ["ECE", "Accuracy", "High-conf acc", "Low-conf acc", "High-conf rate", "Calib. gap", "Unparsed rate"]

    col_w = 18
    header = f"{'Metric':<18}" + "".join(f"{c:<{col_w}}" for c in CONDITIONS)
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset.upper()}")
    print(f"{'='*60}")
    print(header)
    print("-" * (18 + col_w * len(CONDITIONS)))

    for metric, label in zip(metrics, labels):
        row = f"{label:<18}"
        for cond in CONDITIONS:
            key = (dataset, cond)
            if key not in all_metrics or metric not in all_metrics[key][0]:
                row += f"{'n/a':<{col_w}}"
            else:
                values = [m[metric] for m in all_metrics[key] if metric in m]
                row += f"{mean_std(values):<{col_w}}"
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--datasets", type=str, nargs="+", default=DATASETS)
    parser.add_argument("--conditions", type=str, nargs="+", default=CONDITIONS)
    args = parser.parse_args()

    # Collect metrics per (dataset, condition) across seeds
    all_metrics = defaultdict(list)
    missing = []

    for seed in args.seeds:
        for condition in args.conditions:
            for dataset in args.datasets:
                results = load_results(args.results_dir, condition, dataset, seed)
                if results is None:
                    missing.append(f"seed{seed}/{condition}/{dataset}")
                    continue
                metrics = compute_metrics(results)
                if metrics:
                    all_metrics[(dataset, condition)].append(metrics)

    if missing:
        print(f"\nMissing results ({len(missing)} files):")
        for m in missing:
            print(f"  {m}")

    for dataset in args.datasets:
        print_table(dataset, all_metrics)

    # Per-seed detail
    print(f"\n{'='*60}")
    print("Per-seed ECE detail")
    print(f"{'='*60}")
    for dataset in args.datasets:
        print(f"\n{dataset.upper()}")
        header = f"  {'seed':<8}" + "".join(f"{c:<20}" for c in args.conditions)
        print(header)
        for seed in args.seeds:
            row = f"  {seed:<8}"
            for condition in args.conditions:
                results = load_results(args.results_dir, condition, dataset, seed)
                if results is None:
                    row += f"{'n/a':<20}"
                else:
                    m = compute_metrics(results)
                    ece = m.get("ece", float("nan"))
                    row += f"{ece:.3f}{'':<15}"
            print(row)


if __name__ == "__main__":
    main()
