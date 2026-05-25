#!/bin/bash
# Runs all 18 evaluation combinations and saves results to per-seed directories.
#
# Conditions:
#   - base model, direct prompt  -> ./results/seed{N}/base_direct/
#   - base model, CoT prompt     -> ./results/seed{N}/base_cot/
#   - finetuned model, direct    -> ./results/seed{N}/finetuned_direct/
#
# Datasets: popqa, triviaqa
# Seeds: 42, 112, 876
#
# Usage:
#   bash run_experiments.sh 2>&1 | tee experiments.log

set -e

BASE_MODEL="meta-llama/Llama-3.2-3B-Instruct"
FINETUNED_MODEL="./calibrated-llama3.2-3b"
DATASETS=("popqa" "triviaqa")
SEEDS=(42 112 876)

log() {
    echo ""
    echo "========================================"
    echo "$1"
    echo "========================================"
}

for SEED in "${SEEDS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do

        log "Base model | direct | ${DATASET} | seed ${SEED}"
        python evaluate.py \
            --model_path "" \
            --base_model "$BASE_MODEL" \
            --dataset "$DATASET" \
            --prompt_mode direct \
            --seed "$SEED" \
            --eval_cache_dir "./eval_cache" \
            --output_dir "./results/seed${SEED}/base_direct"

        log "Base model | cot | ${DATASET} | seed ${SEED}"
        python evaluate.py \
            --model_path "" \
            --base_model "$BASE_MODEL" \
            --dataset "$DATASET" \
            --prompt_mode cot \
            --seed "$SEED" \
            --eval_cache_dir "./eval_cache" \
            --output_dir "./results/seed${SEED}/base_cot"

        log "Finetuned model | direct | ${DATASET} | seed ${SEED}"
        python evaluate.py \
            --model_path "$FINETUNED_MODEL" \
            --base_model "$BASE_MODEL" \
            --dataset "$DATASET" \
            --prompt_mode direct \
            --seed "$SEED" \
            --eval_cache_dir "./eval_cache" \
            --output_dir "./results/seed${SEED}/finetuned_direct"

    done
done

log "All experiments done. Running summary..."
python summarize.py --results_dir ./results

log "Running probe collection for all seeds..."
for SEED in "${SEEDS[@]}"; do
    log "Collecting activations | base | seed ${SEED}"
    python probe.py collect \
        --model_path "" \
        --base_model "$BASE_MODEL" \
        --eval_cache "./eval_cache/popqa_n500_seed${SEED}.json" \
        --output_dir "./probe_data/seed${SEED}/base"

    log "Collecting activations | base | triviaqa | seed ${SEED}"
    python probe.py collect \
        --model_path "" \
        --base_model "$BASE_MODEL" \
        --eval_cache "./eval_cache/triviaqa_n500_seed${SEED}.json" \
        --output_dir "./probe_data/seed${SEED}/base_triviaqa"

    log "Collecting activations | finetuned | seed ${SEED}"
    python probe.py collect \
        --model_path "$FINETUNED_MODEL" \
        --base_model "$BASE_MODEL" \
        --eval_cache "./eval_cache/popqa_n500_seed${SEED}.json" \
        --output_dir "./probe_data/seed${SEED}/finetuned"
done

log "Plotting probe results across seeds..."
python probe.py plot_seeds \
    --seeds 42 112 876 \
    --probe_data_dir ./probe_data \
    --save_path ./probe_results.png

log "All done."
