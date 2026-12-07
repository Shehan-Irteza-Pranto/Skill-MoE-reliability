#!/bin/bash
# Step 3 for all 14 models. Runs one model per GPU at a time; each model answers
# the validation and test questions of both tasks. Safe to re-run: finished
# model/task/split combinations are skipped.
#
# Usage:   bash run_all_models.sh            (uses GPUs 0 and 1)
#          GPUS="0" bash run_all_models.sh   (single GPU)
# Progress: tail -f logs/run_all.log     Per-model details: logs/<Model>.log
# Exit status: 0 if every model finished, 1 if any model failed.

cd "$(dirname "$0")" || exit 1
mkdir -p logs
GPUS=(${GPUS:-0 1})
# Small/fast models first so problems show up early.
MODELS=(Phi Qwen Llama Gemma GLM Exaone Granite InternLM Mistral Mathstral QwenCode QwenMath DeepSeekMath BioLlama)
SUMMARY=logs/run_all.log
echo "Started at $(date) on GPUs: ${GPUS[*]}" | tee "$SUMMARY"

run_queue() {
    local slot=$1 gpu=$2 i
    for i in "${!MODELS[@]}"; do
        (( i % ${#GPUS[@]} == slot )) || continue
        local m=${MODELS[$i]}
        echo "[GPU $gpu] $m started $(date +%T)" | tee -a "$SUMMARY"
        if CUDA_VISIBLE_DEVICES=$gpu python 03_run_model.py --agent "$m" > "logs/$m.log" 2>&1; then
            echo "[GPU $gpu] $m finished $(date +%T)" | tee -a "$SUMMARY"
        else
            echo "[GPU $gpu] $m FAILED $(date +%T), see logs/$m.log" | tee -a "$SUMMARY"
        fi
        sleep 5
    done
}

for slot in "${!GPUS[@]}"; do
    run_queue "$slot" "${GPUS[$slot]}" &
done
wait
echo "All queues done at $(date)" | tee -a "$SUMMARY"
failed=$(grep -c FAILED "$SUMMARY")
echo "$failed model(s) failed" | tee -a "$SUMMARY"
# Exit with a non-zero status if any model failed, so the failure is not missed.
[ "$failed" -eq 0 ] || exit 1
