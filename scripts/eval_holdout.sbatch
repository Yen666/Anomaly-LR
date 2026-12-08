#!/bin/bash
#SBATCH --job-name=eval-holdout
#SBATCH --output=/path/to/workspace/logs/%x-%A_%a.out
#SBATCH --error=/path/to/workspace/logs/%x-%A_%a.err
#SBATCH --partition=dev
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --array=0-7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=150G
#SBATCH --time=03:00:00

# 0-shot MMAD evaluation on the held-out split, as an 8-task job array (one shard per GPU).
# Questions whose image appears in TRAIN_JSON are excluded (1,600 images -> 32,059 questions).
# At most 1280 visual tokens per image, 320 new tokens, LVR_STEPS = K = 8 latent steps
# (LVR_STEPS=0 gives the K=0 ablation). The SFT baselines are evaluated the same way.
#
#   MODEL_PATH=/path/to/workspace/runs/anomaly_lr_3b OUTPUT_DIR=/path/to/workspace/results/anomaly_lr_3b \
#     sbatch scripts/eval_holdout.sbatch
#   python analysis/score_holdout.py \
#     "Anomaly-LR 3B=/path/to/workspace/results/anomaly_lr_3b/shard_*/mmad_holdout_answers_zero_shot.json"

set -euo pipefail
REPO="${REPO:-/path/to/workspace/Anomaly-LR}"
cd "$REPO"; mkdir -p /path/to/workspace/logs

SIF_PATH="${SIF_PATH:-$REPO/lvr.sif}"
MODEL_PATH="${MODEL_PATH:-/path/to/workspace/runs/anomaly_lr_3b}"
MMAD_JSON="${MMAD_JSON:-/path/to/workspace/datasets/mmad.json}"
IMAGE_ROOT="${IMAGE_ROOT:-/path/to/workspace/datasets/MMAD}"
TRAIN_JSON="${TRAIN_JSON:-$REPO/data/IAD-LR-7.6K.json}"
OUTPUT_DIR="${OUTPUT_DIR:-/path/to/workspace/results/holdout}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_SHARDS="${NUM_SHARDS:-8}"
LVR_STEPS="${LVR_STEPS:-8}"
# IMPORTANT: the trained human prompt is just "question\nOptions:..." with NO extra
# instruction, so we MUST use --no-extra-prompt; otherwise the model is told to answer
# with only a letter and never emits <think>/<lvr> (the coconut reasoning never fires).
# This also matches run_mmad_sft_pred.py's prompt -> fair LVR-vs-SFT comparison.
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-320}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
IMG_MAX_TOKEN="${IMG_MAX_TOKEN:-1280}"
IMG_MAX_PIXELS=$((IMG_MAX_TOKEN * 28 * 28))
SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"

# Without this the array dies instantly with `singularity: command not found`
# (exit 127) -- singularity is not on PATH by default on the dev nodes.
module purge 2>/dev/null || true
module load singularity 2>/dev/null || module load singularity/3.7.1 2>/dev/null || true
module load cuda/12.4 2>/dev/null || true
command -v singularity >/dev/null || { echo "FATAL: singularity still not on PATH"; exit 127; }

test -d "$MODEL_PATH"; test -f "$MMAD_JSON"; test -d "$IMAGE_ROOT"; test -f "$TRAIN_JSON"
echo "shard $SHARD_ID/$NUM_SHARDS  MODEL_PATH=$MODEL_PATH  OUTPUT_DIR=$OUTPUT_DIR on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

singularity exec --nv --no-home \
    -B "$REPO":/workspace/lvr -B /path/to/workspace:/path/to/workspace \
    "$SIF_PATH" \
    bash -lc '
        set -euo pipefail
        cd /workspace/lvr
        mkdir -p /path/to/workspace/triton-cache /path/to/workspace/home
        export HOME=/path/to/workspace/home
        export XDG_CACHE_HOME=/path/to/workspace/triton-cache
        export TRITON_CACHE_DIR=/path/to/workspace/triton-cache
        export PYTHONPATH=/workspace/lvr:/workspace/lvr/src:/workspace/lvr/src/train:${PYTHONPATH:-}
        export TOKENIZERS_PARALLELISM=false
        export TORCH_CUDA_ARCH_LIST=9.0
        export OMP_NUM_THREADS=8
        export MKL_NUM_THREADS=8

        MS_ARG=""
        if [ "'"$MAX_SAMPLES"'" -gt 0 ]; then MS_ARG="--max-samples '"$MAX_SAMPLES"'"; fi
        python evaluation/run_mmad_holdout_zero_shot.py \
            $MS_ARG \
            --model-path "'"$MODEL_PATH"'" \
            --mmad-json "'"$MMAD_JSON"'" \
            --image-root "'"$IMAGE_ROOT"'" \
            --exclude-train-json "'"$TRAIN_JSON"'" \
            --output-dir "'"$OUTPUT_DIR"'/shard_'"$SHARD_ID"'" \
            --num-shards "'"$NUM_SHARDS"'" --shard-id "'"$SHARD_ID"'" \
            --image-max-pixels '"$IMG_MAX_PIXELS"' \
            --lvr-steps "'"$LVR_STEPS"'" \
            --max-new-tokens "'"$MAX_NEW_TOKENS"'" \
            --no-extra-prompt \
            --batch-size "'"$BATCH_SIZE"'"
    '
