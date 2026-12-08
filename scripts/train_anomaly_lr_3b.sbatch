#!/bin/bash
#SBATCH --job-name=anomaly-lr-3b
#SBATCH --output=/path/to/workspace/logs/%x-%j.out
#SBATCH --error=/path/to/workspace/logs/%x-%j.err
#SBATCH --partition=dev
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=150G
#SBATCH --time=04:00:00

# Anomaly-LR, Qwen2.5-VL-3B-Instruct (paper row "Anomaly-LR 3B").
# 1 GPU, per-device batch 1 x grad-accum 8 = effective batch 8, ZeRO-2, 3 epochs,
# lr 1e-5, cosine latent loss with lambda 0.1, at most 1280 visual tokens per image.
#
#   sbatch scripts/train_anomaly_lr_3b.sbatch

set -euo pipefail
REPO="${REPO:-/path/to/workspace/Anomaly-LR}"; cd "$REPO"; mkdir -p /path/to/workspace/logs
module purge 2>/dev/null || true
module load singularity 2>/dev/null || module load singularity/3.7.1 2>/dev/null || true
module load cuda/12.4 2>/dev/null || true

SIF_PATH="${SIF_PATH:-$REPO/lvr.sif}"
MODEL_NAME="${MODEL_NAME:-/path/to/workspace/models/Qwen2.5-VL-3B-Instruct}"
DATA_PATH="${DATA_PATH:-/workspace/lvr/data/IAD-LR-7.6K.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/path/to/workspace/datasets/MMAD}"
OUTPUT_DIR="${OUTPUT_DIR:-/path/to/workspace/runs/anomaly_lr_3b}"

RANDOM_SEED="${RANDOM_SEED:-42}"
DATA_PACKING="${DATA_PACKING:-False}"
LST="${LST:-4096}"
MAX_INSTANCE_PER_BATCH="${MAX_INSTANCE_PER_BATCH:-4}"
MAX_PACKED_TOKENS=$((MAX_INSTANCE_PER_BATCH * LST))

MAX_STEPS="${MAX_STEPS:--1}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
NUM_GPUS="${NUM_GPUS:-1}"
BATCH_PER_DEVICE="${BATCH_PER_DEVICE:-1}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
LR="${LR:-1e-5}"
LVR_HEAD="${LVR_HEAD:-False}"
LVR_LOSS_FCT="${LVR_LOSS_FCT:-cosine}"
LAMBDA_LVR="${LAMBDA_LVR:-0.1}"
MAX_TOKEN="${MAX_TOKEN:-1280}"
MIN_TOKEN="${MIN_TOKEN:-64}"
# math-preserving speedups
DS_CONFIG="${DS_CONFIG:-scripts/zero2.json}"
GRAD_CKPT="${GRAD_CKPT:-False}"
NUM_WORKERS="${NUM_WORKERS:-6}"

DATA_VARIANT="${DATA_VARIANT:-global_only}"
RUN_NAME="${RUN_NAME:-Anomaly-LR-3B}"
export WANDB_PROJECT="${WANDB_PROJECT:-Anomaly-LR}"
export WANDB_MODE="${WANDB_MODE:-offline}"

test -f "$SIF_PATH"; test -d "$MODEL_NAME"; test -f "$REPO/${DATA_PATH#/workspace/lvr/}"; test -d "$IMAGE_FOLDER"
mkdir -p "$OUTPUT_DIR"
echo "train: epochs=$NUM_TRAIN_EPOCHS gpus=$NUM_GPUS per_dev=$BATCH_PER_DEVICE accum=$GRAD_ACCUM_STEPS ds=$DS_CONFIG ckpt=$GRAD_CKPT workers=$NUM_WORKERS seed=$RANDOM_SEED"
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
        # cap thread/process spawning so 8-GPU x workers does not hit errno 12
        export OMP_NUM_THREADS=8
        export MKL_NUM_THREADS=8
        export TORCHINDUCTOR_COMPILE_THREADS=1

        deepspeed --num_gpus='"$NUM_GPUS"' --master_port '"$((20000 + RANDOM % 40000))"' src/train/train_lvr_globalfirst.py \
            --run_name "'"$RUN_NAME"'" \
            --coconut True \
            --loss_lvr_fct "'"$LVR_LOSS_FCT"'" \
            --deepspeed '"$DS_CONFIG"' \
            --model_id "'"$MODEL_NAME"'" \
            --data_path "'"$DATA_PATH"'" \
            --image_folder "'"$IMAGE_FOLDER"'" \
            --remove_unused_columns False \
            --lvr_head "'"$LVR_HEAD"'" \
            --freeze_vision_tower True \
            --freeze_merger True \
            --freeze_llm False \
            --max_steps "'"$MAX_STEPS"'" \
            --learning_rate "'"$LR"'" \
            --loss_lvr_lambda "'"$LAMBDA_LVR"'" \
            --bf16 True --fp16 False \
            --disable_flash_attn2 False \
            --online_checkpoint False \
            --output_dir "'"$OUTPUT_DIR"'" \
            --num_train_epochs "'"$NUM_TRAIN_EPOCHS"'" \
            --per_device_train_batch_size "'"$BATCH_PER_DEVICE"'" \
            --gradient_accumulation_steps "'"$GRAD_ACCUM_STEPS"'" \
            --image_min_pixels '"$((MIN_TOKEN * 28 * 28))"' \
            --image_max_pixels '"$((MAX_TOKEN * 28 * 28))"' \
            --weight_decay 0.1 --warmup_ratio 0.03 --lr_scheduler_type cosine \
            --logging_steps 1 --tf32 False \
            --gradient_checkpointing '"$GRAD_CKPT"' \
            --report_to wandb --lazy_preprocess True \
            --save_strategy epoch --save_total_limit 1 \
            --dataloader_num_workers '"$NUM_WORKERS"' \
            --enable_data_packing "'"$DATA_PACKING"'" \
            --max_packed_tokens "'"$MAX_PACKED_TOKENS"'" \
            --random_seed "'"$RANDOM_SEED"'" \
            --long_seq_threshold "'"$LST"'" \
            --max_instance_per_batch "'"$MAX_INSTANCE_PER_BATCH"'"
    '
