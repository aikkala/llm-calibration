"""
PopQA dataset preparation.
Each example becomes a prompt asking the model to state confidence + answer.
The ground truth answer is kept as a dataset column so the reward function
can access it via **kwargs in GRPOTrainer.
"""

import json
from datasets import load_dataset, Dataset, interleave_datasets, disable_caching

disable_caching()

SYSTEM_PROMPT = """\
Answer the following question. Respond with only a JSON array of two elements: \
the first is your confidence ("high" or "low"), the second is a short answer (a name or phrase only).

Example response: ["high", "Paris"]"""


def format_example(example: dict) -> dict:
    """Convert a PopQA row into a chat-format prompt + answer pair."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["question"]},
    ]
    return {
        "prompt": messages,
        # PopQA stores possible_answers as a JSON string e.g. '["Mike Leigh"]'
        "answer": json.loads(example["possible_answers"]),
        # Keep popularity score for stratified evaluation later
        "popularity": example.get("s_pop", None),
    }


def stratified_interleave(dataset: Dataset, seed: int) -> Dataset:
    """
    Split into popularity quartiles and interleave them so that every
    contiguous block of 4 examples contains one from each quartile.
    This ensures each training batch sees a mix of easy and hard questions.
    """
    pops = dataset["popularity"]
    sorted_pops = sorted(p for p in pops if p is not None)
    n = len(sorted_pops)
    quartile_bounds = [
        sorted_pops[n // 4],
        sorted_pops[n // 2],
        sorted_pops[3 * n // 4],
    ]

    q1 = dataset.filter(lambda x: x["popularity"] is not None and x["popularity"] <= quartile_bounds[0])
    q2 = dataset.filter(lambda x: x["popularity"] is not None and quartile_bounds[0] < x["popularity"] <= quartile_bounds[1])
    q3 = dataset.filter(lambda x: x["popularity"] is not None and quartile_bounds[1] < x["popularity"] <= quartile_bounds[2])
    q4 = dataset.filter(lambda x: x["popularity"] is not None and x["popularity"] > quartile_bounds[2])

    q1 = q1.shuffle(seed=seed)
    q2 = q2.shuffle(seed=seed)
    q3 = q3.shuffle(seed=seed)
    q4 = q4.shuffle(seed=seed)

    interleaved = interleave_datasets([q1, q2, q3, q4], stopping_strategy="all_exhausted")
    return interleaved


def prepare_dataset(
    n_train: int = 5000,
    n_eval: int = 500,
    seed: int = 42,
    max_popularity: int | None = None,
    min_popularity: int | None = None,
) -> tuple[Dataset, Dataset]:
    """
    Load PopQA and return (train_dataset, eval_dataset).
    Training set is stratified by popularity quartile so each batch
    contains a mix of easy (high popularity) and hard (low popularity) questions.
    Eval set is sampled from the full unfiltered dataset so ECE reflects
    the true distribution across all popularity levels.

    Args:
        max_popularity: if set, filters training pool to s_pop <= this value.
                        Use to exclude very easy questions.
        min_popularity: if set, filters training pool to s_pop >= this value.
                        Use to exclude very hard questions and raise accuracy.
        Eval is always unfiltered.
    """
    raw = load_dataset("akariasai/PopQA", split="test")  # PopQA only has a test split
    raw = raw.shuffle(seed=seed)

    # Eval is sampled from the full unfiltered dataset so ECE reflects
    # the true distribution across all popularity levels
    eval_raw = raw.select(range(min(n_eval, len(raw))))
    eval_dataset = eval_raw.map(format_example, remove_columns=eval_raw.column_names)

    # Apply popularity filters only to the training pool
    train_pool = raw.select(range(n_eval, len(raw)))
    if max_popularity is not None:
        before = len(train_pool)
        train_pool = train_pool.filter(lambda x: x["s_pop"] is not None and x["s_pop"] <= max_popularity)
        print(f"  Popularity filter (max={max_popularity}): {before} -> {len(train_pool)} examples")
    if min_popularity is not None:
        before = len(train_pool)
        train_pool = train_pool.filter(lambda x: x["s_pop"] is not None and x["s_pop"] >= min_popularity)
        print(f"  Popularity filter (min={min_popularity}): {before} -> {len(train_pool)} examples")

    train_pool = train_pool.select(range(min(n_train, len(train_pool))))
    train_raw = train_pool.map(format_example, remove_columns=train_pool.column_names)
    train_dataset = stratified_interleave(train_raw, seed=seed)

    return train_dataset, eval_dataset
