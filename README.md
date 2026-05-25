# LLM Calibration via GRPO

Code for the blog post [**Do LLMs Know What They Don't Know? Teaching Confidence with RL**](https://aikkala.github.io/residual-thoughts/posts/llm-calibration).

We finetune Llama 3.2 3B Instruct using GRPO with a calibration reward matrix, then probe the model's internal representations to understand what changes mechanistically.

## Setup

```bash
pip install -r requirements.txt
huggingface-cli login  # requires access to meta-llama/Llama-3.2-3B-Instruct
```

## Reproducing the Blog Post Numbers

There are four steps: train, evaluate, probe, verify. Running all four produces everything needed to reproduce the reported numbers.

### Step 1: Train

Finetunes Llama 3.2 3B on PopQA using GRPO with the calibration reward matrix. Saves the finetuned model to `./calibrated-llama3.2-3b`.

```bash
python train.py
```

### Step 2: Evaluate

Runs 18 evaluation combinations: three conditions (base direct, base chain-of-thought, finetuned) × two datasets (PopQA, TriviaQA) × three random seeds. Saves per-example result JSONs to `./results/seed{N}/{condition}/`.

```bash
bash run_experiments.sh 2>&1 | tee experiments.log
```

After this step you can inspect aggregated results across seeds:

```bash
python summarize.py --results_dir ./results
python accuracy_analysis.py --results_dir ./results
```

### Step 3: Probe

Collects residual stream activations from both models and trains logistic regression probes per layer to predict whether the model will answer correctly. This investigates whether calibration-relevant information exists internally before finetuning, and how it changes after.

Run for each seed:

```bash
for SEED in 42 112 876; do
    # Base model activations on PopQA
    python probe.py collect \
        --model_path "" \
        --eval_cache ./eval_cache/popqa_n500_seed${SEED}.json \
        --output_dir ./probe_data/seed${SEED}/base

    # Finetuned model activations on PopQA
    python probe.py collect \
        --model_path ./calibrated-llama3.2-3b \
        --eval_cache ./eval_cache/popqa_n500_seed${SEED}.json \
        --output_dir ./probe_data/seed${SEED}/finetuned

    # Base model activations on TriviaQA (for cross-dataset transfer)
    python probe.py collect \
        --model_path "" \
        --eval_cache ./eval_cache/triviaqa_n500_seed${SEED}.json \
        --output_dir ./probe_data/seed${SEED}/base_triviaqa
done
```

Then train probes and generate the probe figure:

```bash
python probe.py plot_seeds \
    --seeds 42 112 876 \
    --probe_data_dir ./probe_data \
    --match_positive_rate \
    --save_path ./probe_results.png
```

This saves `probe_results.png` and writes `layer_aucs.json` files alongside each model's activations, which are needed for Step 4.

### Step 4: Verify blog numbers

Reads all result JSONs and probe AUC files, computes every number reported in the blog post, and prints a summary. Use this to verify the blog post is accurate.

```bash
python generate_blog_numbers.py \
    --results_dir ./results \
    --probe_data_dir ./probe_data \
    --output blog_numbers.json
```

## Project Structure

```
├── config.py                  # Training hyperparameters
├── data.py                    # PopQA loading, prompt formatting, stratified sampling
├── reward.py                  # Calibration reward function and answer parser
├── train.py                   # GRPO training entry point
├── evaluate.py                # ECE, calibration gap, reliability diagram
├── probe.py                   # Activation collection, probe training, plotting
├── summarize.py               # Mean ± std tables across seeds
├── accuracy_analysis.py       # McNemar's test for accuracy improvement
├── generate_blog_numbers.py   # Reproduces every number in the blog post
└── run_experiments.sh         # Runs all 18 evaluation combinations (Step 2)
```

## Reward Structure

| | High confidence | Low confidence |
|---|---|---|
| **Correct** | +2 | +1 |
| **Incorrect** | −2 | −1 |
| **Unparseable** | −1.5 | — |

High confidence is rational only when the model expects to be correct more than 50% of the time.

## Output Format

The model responds with a JSON array — confidence first, answer second:

```json
["high", "Paris"]
```

## Key Hyperparameter: `min_popularity`

`min_popularity=20000` in `config.py` filters the training pool to moderately popular PopQA entities, giving ~30–40% training accuracy. This is important: too easy (e.g. `min_popularity=50000`) causes the model to collapse to always saying "high confidence"; too hard causes collapse to "low confidence". The value 20,000 places the model in a regime where both labels are sometimes optimal and the reward signal is informative.

