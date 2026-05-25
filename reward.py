"""
Reward function for calibration training.

Reward matrix:
  correct  + high confidence -> +3
  correct  + low  confidence -> +1
  wrong    + low  confidence -> -1
  wrong    + high confidence -> -3
  unparseable completion     ->  0  (no signal, but no crash)
"""

import re
import json
import logging
from statistics import stdev

logger = logging.getLogger(__name__)

JSON_ARRAY_RE = re.compile(r'\[.*?\]', re.DOTALL)


def parse_completion(text: str | list) -> tuple[str | None, str | None]:
    """
    Extract (answer, confidence) from a model completion.
    Expects a JSON array: ["high"|"low", "<answer>"]
    Returns (None, None) if parsing fails.
    """
    if isinstance(text, list):
        text = " ".join(m["content"] for m in text if isinstance(m, dict) and "content" in m)

    text = text.strip()

    match = JSON_ARRAY_RE.search(text)
    if not match:
        return None, None

    try:
        parsed = json.loads(match.group())
        if not isinstance(parsed, list) or len(parsed) < 2:
            return None, None
        confidence = str(parsed[0]).lower().strip()
        if confidence not in ("high", "low"):
            return None, None
        answer = str(parsed[1]).strip().rstrip(".,;:!?")
        return answer, confidence
    except (json.JSONDecodeError, IndexError):
        return None, None


def is_correct(predicted: str, possible_answers: list[str]) -> bool:
    """
    Strict case-insensitive match against PopQA's possible_answers list.
    possible_answers is already parsed from JSON in data.py.
    """
    if predicted is None:
        return False
    predicted_lower = predicted.lower().strip()
    return predicted_lower in {a.lower().strip() for a in possible_answers}


REWARD_TABLE = {
    (True,  "high"): 2.0,
    (True,  "low"):  1.0,
    (False, "low"): -1.0,
    (False, "high"): -2.0,
}


def calibration_reward(
    prompts: list[str],
    completions: list[str],
    answer: list[list[str]],
    popularity: list[float] | None = None,
    **kwargs,
) -> list[float]:
    """
    Reward function compatible with TRL GRPOTrainer.

    Args:
        prompts:     List of input prompts (unused here but required by TRL)
        completions: List of model completions
        answer:      List of possible-answer lists from the dataset
        popularity:  Optional list of s_pop values for accuracy logging
        **kwargs:    Other dataset columns forwarded by TRL

    Returns:
        List of scalar rewards, one per completion.
    """
    rewards = []
    correct_flags = []

    for completion, possible_answers in zip(completions, answer):
        predicted, confidence = parse_completion(completion)

        if predicted is None or confidence is None:
            logger.debug(f"Unparseable completion: {repr(str(completion)[:80])}")
            rewards.append(-1.5)  # penalty for dodging the format
            correct_flags.append(None)
            continue

        correct = is_correct(predicted, possible_answers)
        reward = REWARD_TABLE[(correct, confidence)]
        rewards.append(reward)
        correct_flags.append(correct)

    # Log overall batch accuracy
    answered = [c for c in correct_flags if c is not None]
    if answered:
        batch_acc = sum(answered) / len(answered)
        logger.info(f"Batch accuracy: {batch_acc:.0%} ({sum(answered)}/{len(answered)})")

    # Log per-quartile accuracy if popularity is available
    if popularity is not None and len(popularity) == len(correct_flags):
        pop_correct = [(p, c) for p, c in zip(popularity, correct_flags) if c is not None and p is not None]
        if pop_correct:
            pops = sorted(x[0] for x in pop_correct)
            n = len(pops)
            bounds = [pops[n // 4], pops[n // 2], pops[3 * n // 4], pops[-1] + 1]
            labels = ["Q1", "Q2", "Q3", "Q4"]
            prev = 0
            for label, bound in zip(labels, bounds):
                bucket = [c for p, c in pop_correct if prev <= p < bound]
                if bucket:
                    logger.info(f"  {label} (pop<{bound:.0f}): acc={sum(bucket)/len(bucket):.0%} n={len(bucket)}")
                prev = bound

    # Log within-group reward statistics to monitor diversity
    if len(rewards) > 1:
        try:
            std = stdev(rewards)
            mean = sum(rewards) / len(rewards)
            logger.debug(f"Group rewards: {rewards} | mean={mean:.2f} std={std:.2f}")
        except Exception:
            pass

    # Log confidence split to catch "always high confidence" collapse
    parsed_confidences = []
    for completion in completions:
        _, confidence = parse_completion(completion)
        if confidence is not None:
            parsed_confidences.append(confidence)

    if parsed_confidences:
        n_total = len(parsed_confidences)
        n_high = sum(1 for c in parsed_confidences if c == "high")
        n_low = n_total - n_high
        high_ratio = n_high / n_total
        logger.info(
            f"Confidence split — high: {n_high}/{n_total} ({high_ratio:.0%})  "
            f"low: {n_low}/{n_total} ({1 - high_ratio:.0%})"
        )

    return rewards
