#!/bin/bash
# Step 3 for all 14 models. Runs one model per GPU at a time; each model answers
# the validation and test questions of both tasks. Safe to re-run: finished
# model/task/split combinations are skipped.
#
# Usage:   bash run_all_models.sh              (uses every GPU available to the job)
#          GPUS="0 1" bash run_all_models.sh   (choose the GPUs yourself)
# GPUs are taken from, in this order: the GPUS variable, CUDA_VISIBLE_DEVICES
# (set by Slurm to the GPUs allocated to the job), then the list from nvidia-smi.
# It works with one GPU or several; with no GPU it stops with an error.
# Progress: tail -f logs/run_all.log     Per-model details: logs/<Model>.log
# Exit status: 0 if every model finished, 1 if any model failed.

cd "$(dirname "$0")" || exit 1
mkdir -p logs
if [ -n "$GPUS" ]; then
    GPUS=(${GPUS//,/ })
elif [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
elif command -v nvidia-smi > /dev/null 2>&1; then
    GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null))
else
    GPUS=()
fi
# Small/fast models first so problems show up early.
MODELS=(Phi Qwen Llama Gemma GLM Exaone Granite InternLM Mistral Mathstral QwenCode QwenMath DeepSeekMath BioLlama)
SUMMARY=logs/run_all.log
if [ ${#GPUS[@]} -eq 0 ]; then
    echo "No GPU found (GPUS and CUDA_VISIBLE_DEVICES are empty and nvidia-smi lists none)." | tee "$SUMMARY"
    echo "Step 3 needs at least one NVIDIA GPU. On a cluster, request one for the job." | tee -a "$SUMMARY"
    exit 1
fi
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
