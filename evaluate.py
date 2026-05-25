"""
Evaluation script: measures calibration quality of the trained model.

Supports multiple datasets:
  - popqa (default)
  - triviaqa
  - naturalquestions

Supports two prompt modes:
  - direct: JSON array response (default, used during training)
  - cot: chain-of-thought reasoning before final answer + confidence

Fixed eval set workflow:
  1. First run saves eval questions to --eval_cache_dir (default: ./eval_cache/<dataset>.json)
  2. Subsequent runs reload the same questions, ensuring fair comparison across models

Metrics:
  - Accuracy overall
  - ECE (Expected Calibration Error) — primary calibration metric
  - Reliability diagram saved to output_dir/reliability_diagram_<dataset>_<mode>.png
  - Breakdown by popularity quartile (PopQA only)
"""

import argparse
import json
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset, disable_caching
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from data import SYSTEM_PROMPT
from reward import parse_completion, is_correct

disable_caching()


# ---------------------------------------------------------------------------
# Prompt modes
# ---------------------------------------------------------------------------

COT_SYSTEM_PROMPT = """\
Answer the following question. First, briefly reason about whether you are likely \
to know the answer. Then state your confidence and answer on the final two lines \
in this exact format:
Confidence: <high|low>
Answer: <short answer, a name or phrase only>"""

# Matches "Confidence: high/low" and "Answer: <text>" as final lines
COT_CONFIDENCE_RE = re.compile(r"confidence:\s*(high|medium|low)", re.IGNORECASE)
COT_ANSWER_RE = re.compile(r"answer:\s*(.+)", re.IGNORECASE)


def parse_cot_completion(text: str | list) -> tuple[str | None, str | None]:
    """
    Parse a CoT completion that ends with:
      Confidence: <high|low>
      Answer: <answer>
    Takes the LAST match of each to handle cases where the model repeats labels.
    """
    if isinstance(text, list):
        text = " ".join(m["content"] for m in text if isinstance(m, dict) and "content" in m)

    text = text.strip()

    # Take the last occurrence of each label in case the model repeats them
    confidence_matches = list(COT_CONFIDENCE_RE.finditer(text))
    answer_matches = list(COT_ANSWER_RE.finditer(text))

    if not confidence_matches or not answer_matches:
        return None, None

    raw_confidence = confidence_matches[-1].group(1).lower()
    # Map anything that isn't "high" to "low" — CoT models often say "medium"
    confidence = "high" if raw_confidence == "high" else "low"
    answer = answer_matches[-1].group(1).split("\n")[0].strip().rstrip(".,;:!?")

    return answer, confidence


def make_prompt(question: str, mode: str) -> list[dict]:
    """Build a chat-format prompt for the given mode."""
    if mode == "cot":
        system = COT_SYSTEM_PROMPT
    else:
        system = SYSTEM_PROMPT
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


# ---------------------------------------------------------------------------
# Dataset loaders
# Each returns a list of dicts with keys: prompt (list), answer (list[str]),
# popularity (float | None). Prompts use the direct mode by default;
# evaluate() rebuilds them for the requested mode at runtime.
# ---------------------------------------------------------------------------

def load_popqa(n: int, seed: int, min_popularity: int | None, max_popularity: int | None) -> list[dict]:
    raw = load_dataset("akariasai/PopQA", split="test").shuffle(seed=seed)
    if min_popularity is not None:
        raw = raw.filter(lambda x: x["s_pop"] is not None and x["s_pop"] >= min_popularity)
    if max_popularity is not None:
        raw = raw.filter(lambda x: x["s_pop"] is not None and x["s_pop"] <= max_popularity)
    raw = raw.select(range(min(n, len(raw))))
    examples = []
    for ex in raw:
        examples.append({
            "question": ex["question"],
            "answer": json.loads(ex["possible_answers"]),
            "popularity": ex.get("s_pop"),
        })
    return examples


def load_triviaqa(n: int, seed: int, **kwargs) -> list[dict]:
    raw = load_dataset("trivia_qa", "rc", split="validation").shuffle(seed=seed)
    raw = raw.select(range(min(n, len(raw))))
    examples = []
    for ex in raw:
        aliases = ex["answer"]["aliases"] + [ex["answer"]["value"]]
        examples.append({
            "question": ex["question"],
            "answer": list(set(aliases)),
            "popularity": None,
        })
    return examples


def load_naturalquestions(n: int, seed: int, **kwargs) -> list[dict]:
    raw = load_dataset("google-research-datasets/natural_questions", "dev", split="validation").shuffle(seed=seed)
    raw = raw.select(range(min(n, len(raw))))
    examples = []
    for ex in raw:
        answers = []
        for sa in ex["annotations"]["short_answers"]:
            answers.extend(sa["text"])
        if not answers:
            continue
        examples.append({
            "question": ex["question"]["text"],
            "answer": list(set(answers)),
            "popularity": None,
        })
    return examples


DATASET_LOADERS = {
    "popqa": load_popqa,
    "triviaqa": load_triviaqa,
    "naturalquestions": load_naturalquestions,
}


# ---------------------------------------------------------------------------
# Fixed eval set cache
# Cache stores questions and answers only (no prompts) so the same cache
# works for both direct and CoT modes.
# ---------------------------------------------------------------------------

def load_or_create_eval_cache(
    dataset: str,
    n: int,
    seed: int,
    cache_path: str,
    min_popularity: int | None,
    max_popularity: int | None,
) -> list[dict]:
    """
    Load eval examples from cache if it exists, otherwise create and save it.
    Cache contains question/answer/popularity only — prompts are built at
    eval time so the same cache works for all prompt modes.
    """
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if os.path.exists(cache_path):
        print(f"Loading eval set from cache: {cache_path}")
        with open(cache_path) as f:
            return json.load(f)

    print(f"Creating eval set cache: {cache_path}")
    loader = DATASET_LOADERS[dataset]
    examples = loader(n=n, seed=seed, min_popularity=min_popularity, max_popularity=max_popularity)

    with open(cache_path, "w") as f:
        json.dump(examples, f, indent=2)
    print(f"  Saved {len(examples)} examples to {cache_path}")
    return examples


# ---------------------------------------------------------------------------
# Generation and metrics
# ---------------------------------------------------------------------------

def generate_completion(model, tokenizer, prompt: list, device: str, max_new_tokens: int = 64) -> str:
    text = tokenizer.apply_chat_template(
        prompt,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def compute_ece(results: list[dict]) -> float:
    """ECE with 2 bins (high/low). Maps high->0.9, low->0.1."""
    conf_map = {"high": 0.9, "low": 0.1}
    bins = defaultdict(list)
    for r in results:
        if r["confidence"] is None:
            continue
        bins[r["confidence"]].append(float(r["correct"]))
    ece = 0.0
    n = sum(len(v) for v in bins.values())
    if n == 0:
        return 0.0
    for conf_label, corrects in bins.items():
        acc = sum(corrects) / len(corrects)
        ece += (len(corrects) / n) * abs(conf_map[conf_label] - acc)
    return ece


def plot_reliability_diagram(results: list[dict], save_path: str, title: str = "Reliability Diagram"):
    conf_map = {"high": 0.9, "low": 0.1}
    bins = defaultdict(list)
    for r in results:
        if r["confidence"] is None:
            continue
        bins[r["confidence"]].append(float(r["correct"]))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for conf_label in ["low", "high"]:
        if conf_label not in bins:
            continue
        acc = sum(bins[conf_label]) / len(bins[conf_label])
        conf = conf_map[conf_label]
        count = len(bins[conf_label])
        ax.scatter(conf, acc, s=100, zorder=5)
        ax.annotate(f"{conf_label}\n(n={count})", (conf, acc), textcoords="offset points", xytext=(10, 5))
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Reliability diagram saved to {save_path}")


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model_path: str,
    base_model: str,
    dataset: str = "popqa",
    prompt_mode: str = "direct",
    n_eval: int = 500,
    seed: int = 42,
    eval_cache_dir: str = "./eval_cache",
    output_dir: str | None = None,
    min_popularity: int | None = None,
    max_popularity: int | None = None,
):
    assert dataset in DATASET_LOADERS, f"Unknown dataset '{dataset}'. Choose from: {list(DATASET_LOADERS)}"
    assert prompt_mode in ("direct", "cot"), "prompt_mode must be 'direct' or 'cot'"

    # Cache keyed on dataset+n+seed only — same cache for all prompt modes
    cache_path = os.path.join(eval_cache_dir, f"{dataset}_n{n_eval}_seed{seed}.json")
    eval_examples = load_or_create_eval_cache(
        dataset=dataset,
        n=n_eval,
        seed=seed,
        cache_path=cache_path,
        min_popularity=min_popularity,
        max_popularity=max_popularity,
    )

    # CoT needs more tokens for reasoning before the final answer
    max_new_tokens = 256 if prompt_mode == "cot" else 64
    parser = parse_cot_completion if prompt_mode == "cot" else parse_completion

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )

    if model_path and os.path.exists(model_path):
        print(f"Loading LoRA weights from: {model_path}")
        model = PeftModel.from_pretrained(base, model_path)
    else:
        print("No LoRA weights found — evaluating base model.")
        model = base

    model.eval()
    print(f"Prompt mode: {prompt_mode}")

    results = []
    for i, example in enumerate(eval_examples):
        prompt = make_prompt(example["question"], mode=prompt_mode)
        completion = generate_completion(model, tokenizer, prompt, device, max_new_tokens)
        predicted, confidence = parser(completion)
        correct = is_correct(predicted, example["answer"])
        results.append({
            "correct": correct,
            "confidence": confidence,
            "popularity": example.get("popularity"),
            "predicted": predicted,
            "completion": completion,
        })
        if (i + 1) % 50 == 0:
            print(f"  Evaluated {i+1}/{len(eval_examples)}")

    # --- Overall metrics ---
    parsed = [r for r in results if r["confidence"] is not None]
    unparsed_rate = 1 - len(parsed) / len(results)
    accuracy = sum(r["correct"] for r in parsed) / len(parsed) if parsed else 0
    ece = compute_ece(parsed)

    high_conf = [r for r in parsed if r["confidence"] == "high"]
    low_conf  = [r for r in parsed if r["confidence"] == "low"]
    high_acc  = sum(r["correct"] for r in high_conf) / len(high_conf) if high_conf else 0
    low_acc   = sum(r["correct"] for r in low_conf)  / len(low_conf)  if low_conf  else 0

    print(f"\n=== Evaluation Results ({dataset}, {prompt_mode}) ===")
    print(f"N evaluated:        {len(results)}")
    print(f"Unparsed rate:      {unparsed_rate:.2%}")
    print(f"Overall accuracy:   {accuracy:.2%}")
    print(f"ECE:                {ece:.4f}  (lower is better)")
    print(f"High-conf accuracy: {high_acc:.2%}  (n={len(high_conf)})")
    print(f"Low-conf accuracy:  {low_acc:.2%}  (n={len(low_conf)})")

    # --- Popularity quartile breakdown (PopQA only) ---
    pop_results = [r for r in parsed if r.get("popularity") is not None]
    if pop_results:
        pops = sorted(r["popularity"] for r in pop_results)
        q_size = len(pops) // 4
        quartile_bounds = [pops[i * q_size] for i in range(4)] + [pops[-1] + 1]
        print("\nPopularity quartile breakdown:")
        for q in range(4):
            lo, hi = quartile_bounds[q], quartile_bounds[q + 1]
            bucket = [r for r in pop_results if lo <= r["popularity"] < hi]
            if not bucket:
                continue
            acc_q = sum(r["correct"] for r in bucket) / len(bucket)
            high_rate = sum(1 for r in bucket if r["confidence"] == "high") / len(bucket)
            print(f"  Q{q+1} (pop {lo:.0f}–{hi:.0f}): acc={acc_q:.2%}  high-conf rate={high_rate:.2%}  n={len(bucket)}")

    if output_dir is not None:
        out_dir = output_dir
    elif model_path and os.path.exists(model_path):
        out_dir = model_path
    else:
        out_dir = "./eval_output"
    os.makedirs(out_dir, exist_ok=True)
    plot_reliability_diagram(
        parsed,
        os.path.join(out_dir, f"reliability_diagram_{dataset}_{prompt_mode}.png"),
        title=f"Reliability diagram — {dataset} ({prompt_mode})",
    )

    out_path = os.path.join(out_dir, f"eval_results_{dataset}_{prompt_mode}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Raw results saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="./calibrated-llama3.2-3b",
                        help="Path to LoRA adapter weights (or empty string for base model)")
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--dataset", type=str, default="popqa",
                        choices=list(DATASET_LOADERS),
                        help="Dataset to evaluate on")
    parser.add_argument("--prompt_mode", type=str, default="direct",
                        choices=["direct", "cot"],
                        help="direct: JSON array (training format); cot: chain-of-thought baseline")
    parser.add_argument("--n_eval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_cache_dir", type=str, default="./eval_cache",
                        help="Directory to cache fixed eval sets for reproducible comparisons")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save results. Defaults to model_path or ./eval_output")
    parser.add_argument("--min_popularity", type=int, default=None)
    parser.add_argument("--max_popularity", type=int, default=None)
    args = parser.parse_args()

    evaluate(
        model_path=args.model_path,
        base_model=args.base_model,
        dataset=args.dataset,
        prompt_mode=args.prompt_mode,
        n_eval=args.n_eval,
        seed=args.seed,
        eval_cache_dir=args.eval_cache_dir,
        output_dir=args.output_dir,
        min_popularity=args.min_popularity,
        max_popularity=args.max_popularity,
    )
