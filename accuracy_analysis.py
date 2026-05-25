"""
Accuracy improvement analysis.

Checks whether the finetuned model's accuracy improvement over the base model
is genuine and systematic, by comparing on the exact same parsed examples.

For each seed and dataset:
  1. Load base_direct and finetuned_direct result JSONs
  2. Find examples where BOTH models produced parseable output
  3. Compare accuracy on that shared subset
  4. Break down by: overall, high-conf only, popularity quartile (PopQA)
  5. Run McNemar's test for statistical significance

Usage:
    python accuracy_analysis.py --results_dir ./results
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest


SEEDS = [42, 112, 876]
DATASETS = ["popqa", "triviaqa"]


def load_results(results_dir: str, condition: str, dataset: str, seed: int) -> list[dict] | None:
    for mode in ["direct", "cot"]:
        path = os.path.join(results_dir, f"seed{seed}", condition,
                            f"eval_results_{dataset}_{mode}.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def mcnemar_test(base_correct: list[bool], ft_correct: list[bool]) -> tuple[float, float]:
    """
    McNemar's test for paired binary outcomes.
    Tests whether the finetuned model is significantly more correct than base.
    Returns (statistic, p_value).
    b = base wrong, ft correct
    c = base correct, ft wrong
    """
    b = sum(1 for bc, fc in zip(base_correct, ft_correct) if not bc and fc)
    c = sum(1 for bc, fc in zip(base_correct, ft_correct) if bc and not fc)

    if b + c == 0:
        return 0.0, 1.0

    # Two-sided binomial test: under H0, P(b) = P(c) = 0.5
    result = binomtest(b, b + c, 0.5, alternative="two-sided")
    return float(b - c), result.pvalue


def analyze_seed(results_dir: str, dataset: str, seed: int) -> dict | None:
    base_results = load_results(results_dir, "base_direct", dataset, seed)
    ft_results   = load_results(results_dir, "finetuned_direct", dataset, seed)

    if base_results is None or ft_results is None:
        return None

    if len(base_results) != len(ft_results):
        print(f"  Warning: result lengths differ ({len(base_results)} vs {len(ft_results)})")
        return None

    # Find shared parsed subset — both models must have produced parseable output
    shared_indices = [
        i for i, (b, f) in enumerate(zip(base_results, ft_results))
        if b.get("confidence") is not None and f.get("confidence") is not None
    ]

    base_shared = [base_results[i] for i in shared_indices]
    ft_shared   = [ft_results[i]   for i in shared_indices]

    n_shared = len(shared_indices)
    n_total  = len(base_results)

    base_correct = [r["correct"] for r in base_shared]
    ft_correct   = [r["correct"] for r in ft_shared]

    base_acc = sum(base_correct) / n_shared
    ft_acc   = sum(ft_correct)   / n_shared
    delta    = ft_acc - base_acc

    stat, pval = mcnemar_test(base_correct, ft_correct)

    # High-confidence subset: examples where finetuned model said high
    ft_high_idx = [i for i, r in enumerate(ft_shared) if r["confidence"] == "high"]
    if ft_high_idx:
        base_acc_on_ft_high = sum(base_correct[i] for i in ft_high_idx) / len(ft_high_idx)
        ft_acc_on_ft_high   = sum(ft_correct[i]   for i in ft_high_idx) / len(ft_high_idx)
    else:
        base_acc_on_ft_high = float("nan")
        ft_acc_on_ft_high   = float("nan")

    result = {
        "n_total": n_total,
        "n_shared": n_shared,
        "base_acc": base_acc,
        "ft_acc": ft_acc,
        "delta": delta,
        "mcnemar_stat": stat,
        "mcnemar_pval": pval,
        "n_ft_high": len(ft_high_idx),
        "base_acc_on_ft_high": base_acc_on_ft_high,
        "ft_acc_on_ft_high": ft_acc_on_ft_high,
    }

    # Popularity quartile breakdown (PopQA only)
    if dataset == "popqa":
        pop_shared = [
            (base_results[i].get("popularity"), base_correct[j], ft_correct[j])
            for j, i in enumerate(shared_indices)
            if base_results[i].get("popularity") is not None
        ]
        if pop_shared:
            pops = sorted(x[0] for x in pop_shared)
            q_size = len(pops) // 4
            bounds = [pops[q * q_size] for q in range(4)] + [pops[-1] + 1]
            quartiles = {}
            for q in range(4):
                lo, hi = bounds[q], bounds[q + 1]
                bucket = [(bc, fc) for pop, bc, fc in pop_shared if lo <= pop < hi]
                if bucket:
                    b_acc = sum(bc for bc, fc in bucket) / len(bucket)
                    f_acc = sum(fc for bc, fc in bucket) / len(bucket)
                    quartiles[f"Q{q+1}"] = {
                        "n": len(bucket),
                        "base_acc": b_acc,
                        "ft_acc": f_acc,
                        "delta": f_acc - b_acc,
                    }
            result["quartiles"] = quartiles

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--datasets", type=str, nargs="+", default=DATASETS)
    args = parser.parse_args()

    for dataset in args.datasets:
        print(f"\n{'='*60}")
        print(f"DATASET: {dataset.upper()}")
        print(f"{'='*60}")

        seed_results = []
        for seed in args.seeds:
            r = analyze_seed(args.results_dir, dataset, seed)
            if r is None:
                print(f"  seed {seed}: missing results, skipping")
                continue
            seed_results.append((seed, r))

            sig = "***" if r["mcnemar_pval"] < 0.001 else \
                  "**"  if r["mcnemar_pval"] < 0.01  else \
                  "*"   if r["mcnemar_pval"] < 0.05  else "ns"

            print(f"\n  Seed {seed} (n={r['n_shared']}/{r['n_total']} shared):")
            print(f"    Base acc:      {r['base_acc']:.1%}")
            print(f"    Finetuned acc: {r['ft_acc']:.1%}  (Δ={r['delta']:+.1%})  McNemar p={r['mcnemar_pval']:.3f} {sig}")
            print(f"    On ft-high-conf examples (n={r['n_ft_high']}):")
            print(f"      Base acc:      {r['base_acc_on_ft_high']:.1%}")
            print(f"      Finetuned acc: {r['ft_acc_on_ft_high']:.1%}")

            if "quartiles" in r:
                print(f"    Popularity quartile breakdown:")
                for qname, qdata in r["quartiles"].items():
                    print(f"      {qname}: base={qdata['base_acc']:.1%}  ft={qdata['ft_acc']:.1%}  "
                          f"Δ={qdata['delta']:+.1%}  n={qdata['n']}")

        # Aggregate across seeds
        if len(seed_results) > 1:
            deltas  = [r["delta"]          for _, r in seed_results]
            pvals   = [r["mcnemar_pval"]   for _, r in seed_results]
            b_accs  = [r["base_acc"]       for _, r in seed_results]
            ft_accs = [r["ft_acc"]         for _, r in seed_results]

            print(f"\n  --- Aggregate across {len(seed_results)} seeds ---")
            print(f"  Base acc:      {np.mean(b_accs):.1%} ± {np.std(b_accs):.1%}")
            print(f"  Finetuned acc: {np.mean(ft_accs):.1%} ± {np.std(ft_accs):.1%}")
            print(f"  Delta:         {np.mean(deltas):+.1%} ± {np.std(deltas):.1%}")
            print(f"  McNemar p:     {np.mean(pvals):.3f} ± {np.std(pvals):.3f}")
            n_sig = sum(1 for p in pvals if p < 0.05)
            print(f"  Significant (p<0.05): {n_sig}/{len(pvals)} seeds")

            if dataset == "popqa":
                print(f"\n  Quartile deltas (mean across seeds):")
                for qname in ["Q1", "Q2", "Q3", "Q4"]:
                    q_deltas = [r["quartiles"][qname]["delta"]
                                for _, r in seed_results
                                if "quartiles" in r and qname in r["quartiles"]]
                    if q_deltas:
                        print(f"    {qname}: Δ={np.mean(q_deltas):+.1%} ± {np.std(q_deltas):.1%}")


if __name__ == "__main__":
    main()
