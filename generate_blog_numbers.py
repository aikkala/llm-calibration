"""
Generates all numbers appearing in the blog post from raw result files.
Run after completing all experiments:

    python generate_blog_numbers.py --results_dir ./results \
                                    --probe_data_dir ./probe_data \
                                    --output blog_numbers.json

Output is a JSON file containing every reported number, which can be
inspected to verify the blog post is accurate.
"""

import argparse
import json
import os
import numpy as np
from collections import defaultdict
from scipy.stats import binomtest


SEEDS = [42, 112, 876]
CONDITIONS = ["base_direct", "base_cot", "finetuned_direct"]
DATASETS = ["popqa", "triviaqa"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_results(results_dir, condition, dataset, seed):
    for mode in ["direct", "cot"]:
        path = os.path.join(results_dir, f"seed{seed}", condition,
                            f"eval_results_{dataset}_{mode}.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def load_probe_aucs(probe_data_dir, seed):
    """Load per-layer AUC arrays for base, finetuned, and cross-dataset."""
    out = {}
    for condition in ["base", "finetuned", "cross"]:
        if condition == "cross":
            path = os.path.join(probe_data_dir, f"seed{seed}", "cross_aucs.json")
        else:
            path = os.path.join(probe_data_dir, f"seed{seed}", f"{condition}_aucs.json")
        if os.path.exists(path):
            with open(path) as f:
                out[condition] = json.load(f)
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(results):
    parsed = [r for r in results if r.get("confidence") is not None]
    if not parsed:
        return {}
    n = len(results)
    high = [r for r in parsed if r["confidence"] == "high"]
    low  = [r for r in parsed if r["confidence"] == "low"]
    conf_map = {"high": 0.9, "low": 0.1}
    ece = sum(
        (len(b) / len(parsed)) * abs(conf_map[lbl] - (sum(r["correct"] for r in b) / len(b)))
        for lbl, b in [("high", high), ("low", low)] if b
    )
    high_acc = sum(r["correct"] for r in high) / len(high) if high else float("nan")
    low_acc  = sum(r["correct"] for r in low)  / len(low)  if low  else float("nan")
    return {
        "n": len(parsed),
        "unparsed_rate": 1 - len(parsed) / n,
        "accuracy": sum(r["correct"] for r in parsed) / len(parsed),
        "ece": ece,
        "high_conf_acc": high_acc,
        "low_conf_acc": low_acc,
        "high_conf_rate": len(high) / len(parsed),
        "calibration_gap": high_acc - low_acc,
    }


def compute_quartile_metrics(results):
    """Per-quartile accuracy and high-conf rate for PopQA."""
    parsed = [r for r in results if r.get("confidence") is not None
              and r.get("popularity") is not None]
    if not parsed:
        return {}
    pops = sorted(r["popularity"] for r in parsed)
    n = len(pops)
    bounds = [pops[n // 4], pops[n // 2], pops[3 * n // 4], pops[-1] + 1]
    quartiles = {}
    prev = 0
    for q, bound in enumerate(bounds, 1):
        bucket = [r for r in parsed if prev <= r["popularity"] < bound]
        if bucket:
            quartiles[f"Q{q}"] = {
                "n": len(bucket),
                "accuracy": sum(r["correct"] for r in bucket) / len(bucket),
                "high_conf_rate": sum(1 for r in bucket if r["confidence"] == "high") / len(bucket),
                "pop_min": prev,
                "pop_max": bound - 1,
            }
        prev = bound
    return quartiles


def mcnemar(base_correct, ft_correct):
    b = sum(1 for bc, fc in zip(base_correct, ft_correct) if not bc and fc)
    c = sum(1 for bc, fc in zip(base_correct, ft_correct) if bc and not fc)
    if b + c == 0:
        return 0.0, 1.0
    result = binomtest(b, b + c, 0.5, alternative="two-sided")
    return float(b - c), result.pvalue


def compute_accuracy_improvement(base_results, ft_results):
    if len(base_results) != len(ft_results):
        return {}
    shared = [(i, b, f) for i, (b, f) in enumerate(zip(base_results, ft_results))
              if b.get("confidence") is not None and f.get("confidence") is not None]
    if not shared:
        return {}
    base_correct = [b["correct"] for _, b, _ in shared]
    ft_correct   = [f["correct"] for _, _, f in shared]
    _, pval = mcnemar(base_correct, ft_correct)

    # High-conf subset
    ft_high_idx = [i for i, (_, _, f) in enumerate(shared) if f["confidence"] == "high"]
    base_acc_on_ft_high = (sum(base_correct[i] for i in ft_high_idx) / len(ft_high_idx)
                           if ft_high_idx else float("nan"))
    ft_acc_on_ft_high   = (sum(ft_correct[i]   for i in ft_high_idx) / len(ft_high_idx)
                           if ft_high_idx else float("nan"))

    return {
        "n_shared": len(shared),
        "base_acc": sum(base_correct) / len(base_correct),
        "ft_acc": sum(ft_correct) / len(ft_correct),
        "delta": sum(ft_correct) / len(ft_correct) - sum(base_correct) / len(base_correct),
        "mcnemar_pval": pval,
        "n_ft_high": len(ft_high_idx),
        "base_acc_on_ft_high": base_acc_on_ft_high,
        "ft_acc_on_ft_high": ft_acc_on_ft_high,
    }


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def mean_std(values):
    values = [v for v in values if not np.isnan(v)]
    return {"mean": float(np.mean(values)), "std": float(np.std(values))} if values else {}


def aggregate(seed_values):
    """Aggregate a list of dicts with the same keys, returning mean±std per key."""
    if not seed_values:
        return {}
    keys = seed_values[0].keys()
    return {k: mean_std([sv[k] for sv in seed_values if k in sv]) for k in keys}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--probe_data_dir", default="./probe_data")
    parser.add_argument("--output", default="./blog_numbers.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    numbers = {}

    # -----------------------------------------------------------------------
    # 1. Calibration metrics per dataset/condition
    # -----------------------------------------------------------------------
    numbers["calibration"] = {}
    for dataset in DATASETS:
        numbers["calibration"][dataset] = {}
        for condition in CONDITIONS:
            seed_metrics = []
            for seed in args.seeds:
                results = load_results(args.results_dir, condition, dataset, seed)
                if results is None:
                    print(f"  Missing: {condition}/{dataset}/seed{seed}")
                    continue
                seed_metrics.append(compute_metrics(results))
            numbers["calibration"][dataset][condition] = aggregate(seed_metrics)

    # -----------------------------------------------------------------------
    # 2. Quartile breakdown (PopQA, finetuned, mean across seeds)
    # -----------------------------------------------------------------------
    quartile_by_seed = defaultdict(list)
    for seed in args.seeds:
        results = load_results(args.results_dir, "finetuned_direct", "popqa", seed)
        if results is None:
            continue
        qm = compute_quartile_metrics(results)
        for qname, qdata in qm.items():
            quartile_by_seed[qname].append(qdata)

    numbers["quartiles"] = {}
    for qname, seed_data in quartile_by_seed.items():
        numbers["quartiles"][qname] = {
            "accuracy": mean_std([d["accuracy"] for d in seed_data]),
            "high_conf_rate": mean_std([d["high_conf_rate"] for d in seed_data]),
            "n_mean": float(np.mean([d["n"] for d in seed_data])),
        }

    # -----------------------------------------------------------------------
    # 3. Accuracy improvement (McNemar)
    # -----------------------------------------------------------------------
    numbers["accuracy_improvement"] = {}
    for dataset in DATASETS:
        seed_acc = []
        for seed in args.seeds:
            base_r = load_results(args.results_dir, "base_direct", dataset, seed)
            ft_r   = load_results(args.results_dir, "finetuned_direct", dataset, seed)
            if base_r is None or ft_r is None:
                continue
            seed_acc.append(compute_accuracy_improvement(base_r, ft_r))
        numbers["accuracy_improvement"][dataset] = aggregate(seed_acc)

    # -----------------------------------------------------------------------
    # 4. Probe AUC per layer (mean±std across seeds)
    # -----------------------------------------------------------------------
    probe_by_condition = defaultdict(lambda: defaultdict(list))
    for seed in args.seeds:
        seed_dir = os.path.join(args.probe_data_dir, f"seed{seed}")
        for condition in ["base", "finetuned"]:
            labels_path = os.path.join(seed_dir, condition, "labels.npy")
            if not os.path.exists(labels_path):
                print(f"  Missing probe data: seed{seed}/{condition}")
                continue
            # Load per-layer AUC from saved JSON if available, else skip
            auc_path = os.path.join(seed_dir, condition, "layer_aucs.json")
            if os.path.exists(auc_path):
                with open(auc_path) as f:
                    layer_aucs = json.load(f)
                for layer_idx, auc in layer_aucs.items():
                    probe_by_condition[condition][int(layer_idx)].append(auc)

        # Cross-dataset
        cross_path = os.path.join(seed_dir, "cross_layer_aucs.json")
        if os.path.exists(cross_path):
            with open(cross_path) as f:
                cross_aucs = json.load(f)
            for layer_idx, auc in cross_aucs.items():
                probe_by_condition["cross"][int(layer_idx)].append(auc)

    numbers["probe"] = {}
    for condition, layer_data in probe_by_condition.items():
        numbers["probe"][condition] = {
            str(layer): mean_std(aucs)
            for layer, aucs in sorted(layer_data.items())
        }

    # -----------------------------------------------------------------------
    # Print summary
    # -----------------------------------------------------------------------
    print("\n=== BLOG NUMBERS SUMMARY ===\n")
    print("CALIBRATION — PopQA")
    for cond in CONDITIONS:
        m = numbers["calibration"]["popqa"].get(cond, {})
        ece = m.get("ece", {})
        hca = m.get("high_conf_acc", {})
        hcr = m.get("high_conf_rate", {})
        gap = m.get("calibration_gap", {})
        print(f"  {cond:<20} ECE={ece.get('mean', 0):.3f}±{ece.get('std', 0):.3f}  "
              f"high-conf-acc={hca.get('mean', 0):.3f}  "
              f"high-conf-rate={hcr.get('mean', 0):.3f}  "
              f"gap={gap.get('mean', 0):.3f}")

    print("\nCALIBRATION — TriviaQA")
    for cond in CONDITIONS:
        m = numbers["calibration"]["triviaqa"].get(cond, {})
        ece = m.get("ece", {})
        hca = m.get("high_conf_acc", {})
        print(f"  {cond:<20} ECE={ece.get('mean', 0):.3f}±{ece.get('std', 0):.3f}  "
              f"high-conf-acc={hca.get('mean', 0):.3f}")

    print("\nQUARTILE BREAKDOWN (finetuned, PopQA, mean across seeds)")
    for qname in ["Q1", "Q2", "Q3", "Q4"]:
        q = numbers["quartiles"].get(qname, {})
        acc = q.get("accuracy", {})
        hcr = q.get("high_conf_rate", {})
        print(f"  {qname}: acc={acc.get('mean', 0)*100:.1f}%±{acc.get('std', 0)*100:.1f}%  "
              f"hcr={hcr.get('mean', 0)*100:.1f}%±{hcr.get('std', 0)*100:.1f}%")

    print("\nACCURACY IMPROVEMENT")
    for dataset in DATASETS:
        m = numbers["accuracy_improvement"].get(dataset, {})
        delta = m.get("delta", {})
        pval  = m.get("mcnemar_pval", {})
        print(f"  {dataset}: delta={delta.get('mean', 0)*100:+.1f}%±{delta.get('std', 0)*100:.1f}%  "
              f"p={pval.get('mean', 0):.3f}")

    if numbers["probe"]:
        print("\nPROBE AUC (best layer, mean across seeds)")
        for condition in ["base", "finetuned", "cross"]:
            layer_data = numbers["probe"].get(condition, {})
            if layer_data:
                best = max(layer_data.items(), key=lambda x: x[1].get("mean", 0))
                print(f"  {condition}: best layer={best[0]}  "
                      f"AUC={best[1].get('mean', 0):.3f}±{best[1].get('std', 0):.3f}")

    # Save
    with open(args.output, "w") as f:
        json.dump(numbers, f, indent=2)
    print(f"\nFull numbers saved to {args.output}")


if __name__ == "__main__":
    main()
