"""
Probing experiment: do internal activations predict correctness better
after finetuning than before?

Workflow:
  1. Collect residual stream activations at the first generated token
     (the confidence token) for both base and finetuned models
  2. Train a logistic regression probe per layer on those activations
  3. Plot probe accuracy vs layer depth for both models

Usage:
  # Collect activations (run once per model, saves to disk)
  python probe.py --mode collect --model_path "" --output_dir ./probe_data/base
  python probe.py --mode collect --model_path ./calibrated-llama3.2-3b --output_dir ./probe_data/finetuned

  # Train probes and plot
  python probe.py --mode plot --base_dir ./probe_data/base --ft_dir ./probe_data/finetuned
"""

import argparse
import json
import os
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import disable_caching
from peft import PeftModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import SYSTEM_PROMPT
from reward import is_correct, parse_completion

disable_caching()


# ---------------------------------------------------------------------------
# Activation collection
# ---------------------------------------------------------------------------

def collect_activations(
    model_path: str,
    base_model: str,
    eval_cache_path: str,
    output_dir: str,
    n_examples: int = 300,
):
    """
    Run the model on eval examples and collect residual stream activations
    at the position of the first generated token (the confidence token).
    Saves activations and labels to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if model_path and os.path.exists(model_path):
        print(f"Loading LoRA weights from: {model_path}")
        model = PeftModel.from_pretrained(base, model_path)
    else:
        print("Evaluating base model.")
        model = base
    model.eval()

    # Load eval examples from cache
    with open(eval_cache_path) as f:
        examples = json.load(f)[:n_examples]

    num_layers = model.config.num_hidden_layers
    print(f"Model has {num_layers} layers")

    # Unwrap PeftModel/DataParallel to get to the actual transformer layers
    inner = model
    while not hasattr(inner, "layers"):
        if hasattr(inner, "model"):
            inner = inner.model
        elif hasattr(inner, "module"):
            inner = inner.module
        else:
            raise AttributeError(f"Cannot find .layers in model structure: {type(inner)}")
    transformer_layers = inner.layers

    # Storage: activations[layer] = list of (hidden_dim,) arrays
    activations = {i: [] for i in range(num_layers)}
    labels = []       # 1 = correct, 0 = incorrect
    confidences = []  # "high" or "low" or None
    meta = []         # popularity, predicted, etc.

    # Hook to capture residual stream output of each transformer layer
    # We capture at the LAST prompt token (just before generation starts)
    hooks = []
    captured = {}

    def make_hook(layer_idx):
        def hook(module, input, output):
            # output is a tuple; first element is (batch, seq_len, hidden_dim)
            hidden = output[0]  # (1, seq_len, hidden_dim)
            # Last prompt token position — the model's state just before generating
            # Shape is (seq_len, hidden_dim) or (batch, seq_len, hidden_dim)
            if hidden.dim() == 3:
                captured[layer_idx] = hidden[0, -1, :].detach().float().cpu().numpy()
            else:
                captured[layer_idx] = hidden[-1, :].detach().float().cpu().numpy()
        return hook

    for i in range(num_layers):
        h = transformer_layers[i].register_forward_hook(make_hook(i))
        hooks.append(h)

    device = next(model.parameters()).device

    for idx, example in enumerate(examples):
        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["question"]},
        ]
        text = tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

        with torch.no_grad():
            # Forward pass on the prompt only to capture activations at last token
            _ = model(**inputs)

        # Store activations from this forward pass
        for i in range(num_layers):
            if i in captured:
                activations[i].append(captured[i].copy())

        # Also generate the completion to get predicted answer + confidence
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=64,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True)

        predicted, confidence = parse_completion(completion)
        correct = is_correct(predicted, example["answer"])

        labels.append(int(correct))
        confidences.append(confidence)
        meta.append({
            "question": example["question"],
            "predicted": predicted,
            "confidence": confidence,
            "correct": correct,
            "popularity": example.get("popularity"),
        })

        if (idx + 1) % 50 == 0:
            acc_so_far = sum(labels) / len(labels)
            print(f"  {idx+1}/{len(examples)}  running accuracy: {acc_so_far:.1%}")

    # Remove hooks
    for h in hooks:
        h.remove()

    # Save activations as numpy arrays, one file per layer
    print(f"Saving activations to {output_dir}")
    for i in range(num_layers):
        arr = np.array(activations[i])  # (n_examples, hidden_dim)
        np.save(os.path.join(output_dir, f"layer_{i:02d}.npy"), arr)

    np.save(os.path.join(output_dir, "labels.npy"), np.array(labels))
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    overall_acc = sum(labels) / len(labels)
    print(f"Done. {len(labels)} examples, overall accuracy: {overall_acc:.1%}")


# ---------------------------------------------------------------------------
# Probe training and plotting
# ---------------------------------------------------------------------------

def train_probes(data_dir: str) -> dict:
    """
    Train a logistic regression probe per layer.
    Returns dict: layer_idx -> mean cross-val accuracy.
    """
    labels = np.load(os.path.join(data_dir, "labels.npy"))
    layer_files = sorted(f for f in os.listdir(data_dir) if f.startswith("layer_") and f.endswith(".npy"))
    num_layers = len(layer_files)

    print(f"Training probes on {num_layers} layers, {len(labels)} examples "
          f"({labels.mean():.1%} positive)")

    results = {}
    for fname in layer_files:
        layer_idx = int(fname.split("_")[1].split(".")[0])
        X = np.load(os.path.join(data_dir, fname))

        # Standardize features — important for logistic regression
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        probe = LogisticRegression(max_iter=1000, C=1.0)
        scores = cross_val_score(probe, X, labels, cv=5, scoring="roc_auc")
        results[layer_idx] = scores.mean()

        if layer_idx % 4 == 0:
            print(f"  Layer {layer_idx:2d}: AUC = {scores.mean():.3f} ± {scores.std():.3f}")

    return results


def downsample_to_rate(labels: np.ndarray, indices: np.ndarray, target_rate: float, seed: int = 42) -> np.ndarray:
    """
    Downsample indices so that the positive rate matches target_rate.
    If current rate > target: keep all negatives, drop positives.
    If current rate < target: keep all positives, drop negatives.
    Returns the downsampled indices.
    """
    rng = np.random.RandomState(seed)
    pos_idx = indices[labels[indices] == 1]
    neg_idx = indices[labels[indices] == 0]
    current_rate = len(pos_idx) / len(indices)

    if current_rate > target_rate:
        # Too many positives — keep all negatives, downsample positives
        # target_rate = n_pos / (n_pos + n_neg)  =>  n_pos = n_neg * target_rate / (1 - target_rate)
        n_pos_target = int(len(neg_idx) * target_rate / (1 - target_rate))
        n_pos_target = min(n_pos_target, len(pos_idx))
        pos_idx_sampled = rng.choice(pos_idx, size=n_pos_target, replace=False)
        combined = np.concatenate([pos_idx_sampled, neg_idx])
    else:
        # Too many negatives — keep all positives, downsample negatives
        n_neg_target = int(len(pos_idx) * (1 - target_rate) / target_rate)
        n_neg_target = min(n_neg_target, len(neg_idx))
        neg_idx_sampled = rng.choice(neg_idx, size=n_neg_target, replace=False)
        combined = np.concatenate([pos_idx, neg_idx_sampled])

    combined.sort()
    return combined


def train_probes_cross(train_dir: str, test_dir: str, match_positive_rate: bool = False, seed: int = 42) -> dict:
    """
    Train probes on one dataset's activations, evaluate on another.
    Returns dict: layer_idx -> test AUC.

    Args:
        match_positive_rate: if True, downsample the test set so its positive
                             rate matches the train set. Use this to isolate
                             whether AUC differences are due to class imbalance
                             rather than genuine non-generalisation.
    """
    from sklearn.metrics import roc_auc_score

    train_labels = np.load(os.path.join(train_dir, "labels.npy"))
    test_labels  = np.load(os.path.join(test_dir,  "labels.npy"))
    layer_files  = sorted(f for f in os.listdir(train_dir) if f.startswith("layer_") and f.endswith(".npy"))

    # Compute test indices after optional downsampling
    test_indices = np.arange(len(test_labels))
    if match_positive_rate:
        target_rate = train_labels.mean()
        test_indices = downsample_to_rate(test_labels, test_indices, target_rate, seed=seed)
        test_labels_eval = test_labels[test_indices]
        print(f"Cross-dataset probing (downsampled to {target_rate:.1%} positive rate):")
        print(f"  train n={len(train_labels)} ({train_labels.mean():.1%} pos) "
              f"-> test n={len(test_indices)} ({test_labels_eval.mean():.1%} pos)")
    else:
        test_labels_eval = test_labels
        print(f"Cross-dataset probing: train n={len(train_labels)} ({train_labels.mean():.1%} pos) "
              f"-> test n={len(test_labels)} ({test_labels.mean():.1%} pos)")

    results = {}
    for fname in layer_files:
        layer_idx = int(fname.split("_")[1].split(".")[0])
        X_train = np.load(os.path.join(train_dir, fname))
        X_test  = np.load(os.path.join(test_dir,  fname))[test_indices]

        scaler = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train)
        X_test_s  = scaler.transform(X_test)

        probe = LogisticRegression(max_iter=1000, C=1.0)
        probe.fit(X_train_s, train_labels)

        probs = probe.predict_proba(X_test_s)[:, 1]
        auc = roc_auc_score(test_labels_eval, probs)
        results[layer_idx] = auc

        if layer_idx % 4 == 0:
            print(f"  Layer {layer_idx:2d}: test AUC = {auc:.3f}")

    return results


def plot_probe_results(
    base_results: dict,
    ft_results: dict,
    save_path: str,
    cross_results: dict | None = None,
):
    """Plot probe AUC vs layer depth for base and finetuned models,
    optionally including cross-dataset transfer results."""
    layers = sorted(base_results.keys())
    base_aucs = [base_results[l] for l in layers]
    ft_aucs = [ft_results[l] for l in layers]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(layers, base_aucs, "o-", label="Base model (in-dist)", color="#777", linewidth=1.5, markersize=4)
    ax.plot(layers, ft_aucs, "o-", label="Finetuned model (in-dist)", color="#2563eb", linewidth=1.5, markersize=4)
    if cross_results is not None:
        cross_aucs = [cross_results[l] for l in layers]
        ax.plot(layers, cross_aucs, "s--", label="Base model (cross-dataset transfer)", color="#e67e22", linewidth=1.5, markersize=4)
    ax.axhline(0.5, color="k", linestyle="--", linewidth=0.8, label="Chance (AUC=0.5)")

    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe AUC")
    ax.set_title("Linear probe: correctness prediction from residual stream")
    ax.legend()
    ax.set_ylim(0.4, 1.0)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved to {save_path}")



def plot_probe_seeds(
    seeds: list[int],
    probe_data_dir: str,
    save_path: str,
    match_positive_rate: bool = False,
):
    """
    Aggregate probe AUC curves across multiple seeds and plot mean ± std.
    Expects activations at:
      {probe_data_dir}/seed{N}/base/
      {probe_data_dir}/seed{N}/finetuned/
      {probe_data_dir}/seed{N}/base_triviaqa/  (optional, for cross-dataset)
    """
    base_aucs_per_seed = []
    ft_aucs_per_seed   = []
    cross_aucs_per_seed = []

    for seed in seeds:
        base_dir = os.path.join(probe_data_dir, f"seed{seed}", "base")
        ft_dir   = os.path.join(probe_data_dir, f"seed{seed}", "finetuned")
        cross_test_dir = os.path.join(probe_data_dir, f"seed{seed}", "base_triviaqa")

        if not os.path.exists(base_dir) or not os.path.exists(ft_dir):
            print(f"Skipping seed {seed} — missing activation dirs")
            continue

        print(f"Seed {seed}: training in-distribution probes...")
        base_r = train_probes(base_dir)
        ft_r   = train_probes(ft_dir)
        layers = sorted(base_r.keys())
        base_aucs_per_seed.append([base_r[l] for l in layers])
        ft_aucs_per_seed.append([ft_r[l] for l in layers])

        if os.path.exists(cross_test_dir):
            print(f"Seed {seed}: training cross-dataset probe...")
            cross_r = train_probes_cross(base_dir, cross_test_dir,
                                         match_positive_rate=match_positive_rate)
            cross_aucs_per_seed.append([cross_r[l] for l in layers])

    if not base_aucs_per_seed:
        print("No seeds found — nothing to plot.")
        return

    base_arr  = np.array(base_aucs_per_seed)   # (n_seeds, n_layers)
    ft_arr    = np.array(ft_aucs_per_seed)
    cross_arr = np.array(cross_aucs_per_seed) if cross_aucs_per_seed else None

    # Save per-seed per-layer AUCs to JSON for generate_blog_numbers.py
    for seed_idx, seed in enumerate(seeds):
        seed_dir = os.path.join(probe_data_dir, f"seed{seed}")
        if seed_idx < len(base_aucs_per_seed):
            base_auc_path = os.path.join(seed_dir, "base", "layer_aucs.json")
            with open(base_auc_path, "w") as f:
                json.dump({str(l): v for l, v in zip(layers, base_aucs_per_seed[seed_idx])}, f)
        if seed_idx < len(ft_aucs_per_seed):
            ft_auc_path = os.path.join(seed_dir, "finetuned", "layer_aucs.json")
            with open(ft_auc_path, "w") as f:
                json.dump({str(l): v for l, v in zip(layers, ft_aucs_per_seed[seed_idx])}, f)
        if cross_arr is not None and seed_idx < len(cross_aucs_per_seed):
            cross_auc_path = os.path.join(seed_dir, "cross_layer_aucs.json")
            with open(cross_auc_path, "w") as f:
                json.dump({str(l): v for l, v in zip(layers, cross_aucs_per_seed[seed_idx])}, f)

    base_mean, base_std = base_arr.mean(0), base_arr.std(0)
    ft_mean,   ft_std   = ft_arr.mean(0),   ft_arr.std(0)

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(layers, base_mean, "o-", label="Base model (in-dist)", color="#777", linewidth=1.5, markersize=4)
    ax.fill_between(layers, base_mean - base_std, base_mean + base_std, color="#777", alpha=0.15)

    ax.plot(layers, ft_mean, "o-", label="Finetuned model (in-dist)", color="#2563eb", linewidth=1.5, markersize=4)
    ax.fill_between(layers, ft_mean - ft_std, ft_mean + ft_std, color="#2563eb", alpha=0.15)

    if cross_arr is not None:
        cross_mean = cross_arr.mean(0)
        cross_std  = cross_arr.std(0)
        ax.plot(layers, cross_mean, "s--", label="Base model (cross-dataset)", color="#e67e22", linewidth=1.5, markersize=4)
        ax.fill_between(layers, cross_mean - cross_std, cross_mean + cross_std, color="#e67e22", alpha=0.15)

    ax.axhline(0.5, color="k", linestyle="--", linewidth=0.8, label="Chance (AUC=0.5)")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe AUC (mean ± std)")
    ax.set_title(f"Linear probe: correctness prediction from residual stream ({len(seeds)} seeds)")
    ax.legend()
    ax.set_ylim(0.4, 1.0)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nPlot saved to {save_path}")

    # Print summary table
    print(f"\n{'Layer':<8} {'Base mean±std':<20} {'Finetuned mean±std':<20}", end="")
    if cross_arr is not None:
        print(f" {'Cross mean±std':<20}", end="")
    print()
    print("-" * (8 + 20 + 20 + (20 if cross_arr is not None else 0)))
    for i, l in enumerate(layers):
        row = f"{l:<8} {base_mean[i]:.3f}±{base_std[i]:.3f}        {ft_mean[i]:.3f}±{ft_std[i]:.3f}        "
        if cross_arr is not None:
            row += f"{cross_mean[i]:.3f}±{cross_std[i]:.3f}"
        print(row)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # --- collect ---
    collect_parser = subparsers.add_parser("collect", help="Collect activations from a model")
    collect_parser.add_argument("--model_path", type=str, default="",
                                help="Path to LoRA weights, or empty for base model")
    collect_parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    collect_parser.add_argument("--eval_cache", type=str, default="./eval_cache/popqa_n500_seed42.json",
                                help="Path to fixed eval cache JSON")
    collect_parser.add_argument("--output_dir", type=str, required=True,
                                help="Directory to save activations and labels")
    collect_parser.add_argument("--n_examples", type=int, default=300,
                                help="Number of examples to collect (more = better probes, slower)")

    # --- plot ---
    plot_parser = subparsers.add_parser("plot", help="Train probes and plot results")
    plot_parser.add_argument("--base_dir", type=str, required=True,
                             help="Directory with base model activations (in-distribution)")
    plot_parser.add_argument("--ft_dir", type=str, required=True,
                             help="Directory with finetuned model activations (in-distribution)")
    plot_parser.add_argument("--cross_train_dir", type=str, default=None,
                             help="Activations to train cross-dataset probe on (e.g. popqa base)")
    plot_parser.add_argument("--cross_test_dir", type=str, default=None,
                             help="Activations to test cross-dataset probe on (e.g. triviaqa base)")
    plot_parser.add_argument("--match_positive_rate", action="store_true",
                             help="Downsample test set to match train positive rate, controlling for class imbalance")
    plot_parser.add_argument("--save_path", type=str, default="./probe_results.png")

    # --- plot_seeds ---
    ps_parser = subparsers.add_parser("plot_seeds", help="Aggregate probe results across seeds and plot mean ± std")
    ps_parser.add_argument("--seeds", type=int, nargs="+", default=[42, 112, 876])
    ps_parser.add_argument("--probe_data_dir", type=str, default="./probe_data")
    ps_parser.add_argument("--match_positive_rate", action="store_true")
    ps_parser.add_argument("--save_path", type=str, default="./probe_results.png")

    args = parser.parse_args()

    if args.mode == "collect":
        collect_activations(
            model_path=args.model_path,
            base_model=args.base_model,
            eval_cache_path=args.eval_cache,
            output_dir=args.output_dir,
            n_examples=args.n_examples,
        )

    elif args.mode == "plot":
        print("Training probes on base model activations...")
        base_results = train_probes(args.base_dir)
        print("\nTraining probes on finetuned model activations...")
        ft_results = train_probes(args.ft_dir)

        cross_results = None
        if args.cross_train_dir and args.cross_test_dir:
            print("\nCross-dataset probe (train -> test)...")
            cross_results = train_probes_cross(args.cross_train_dir, args.cross_test_dir,
                                               match_positive_rate=args.match_positive_rate)

        plot_probe_results(base_results, ft_results, args.save_path, cross_results)

        # Print summary
        best_base = max(base_results.values())
        best_ft = max(ft_results.values())
        best_base_layer = max(base_results, key=base_results.get)
        best_ft_layer = max(ft_results, key=ft_results.get)
        print(f"\nBest base model probe:      layer {best_base_layer}  AUC={best_base:.3f}")
        print(f"Best finetuned model probe:  layer {best_ft_layer}  AUC={best_ft:.3f}")
        if cross_results:
            best_cross = max(cross_results.values())
            best_cross_layer = max(cross_results, key=cross_results.get)
            print(f"Best cross-dataset probe:   layer {best_cross_layer}  AUC={best_cross:.3f}")

    elif args.mode == "plot_seeds":
        plot_probe_seeds(
            seeds=args.seeds,
            probe_data_dir=args.probe_data_dir,
            save_path=args.save_path,
            match_positive_rate=args.match_positive_rate,
        )
