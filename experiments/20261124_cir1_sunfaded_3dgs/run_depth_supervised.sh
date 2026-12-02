#!/usr/bin/env bash
# ==============================================================================
# Script: run_depth_supervised.sh
# Runs Depth-Supervised 3DGS on circumferential weld sequence (cir1)
# ==============================================================================

set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DIR/../.." && pwd)"

PYTHON="/ist-nas/users/pratchp/conda_envs/gsplat/bin/python"
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"
export CUDA_HOME="/usr/local/cuda-11.8"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

DATA_DIR="$DIR/data_cir1_depth"
MASK_PATH="$DIR/static_chassis_mask.png"
TRAIN_SCRIPT="$DIR/train_depth_supervised.py"

MODE=${1:-"l20"} # "l20", "l50", or "rel"
GPU_ID=${2:-0}

case "$MODE" in
  "l20")
    RESULT_DIR="$DIR/results_depth_supervised_l20"
    echo "=== Running Depth-Supervised 3DGS (L1 Metric, lambda=20.0) on GPU $GPU_ID ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON "$TRAIN_SCRIPT" \
        --data-dir "$DATA_DIR" \
        --result-dir "$RESULT_DIR" \
        --mask-chassis \
        --chassis-mask-path "$MASK_PATH" \
        --depth-lambda 20.0 \
        --depth-loss-type "l1" \
        --sh-degree 3 \
        --max-steps 15000 \
        --test-every 16
    ;;

  "l50")
    RESULT_DIR="$DIR/results_depth_supervised_l50"
    echo "=== Running Depth-Supervised 3DGS (L1 Metric Strong, lambda=50.0) on GPU $GPU_ID ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON "$TRAIN_SCRIPT" \
        --data-dir "$DATA_DIR" \
        --result-dir "$RESULT_DIR" \
        --mask-chassis \
        --chassis-mask-path "$MASK_PATH" \
        --depth-lambda 50.0 \
        --depth-loss-type "l1" \
        --sh-degree 3 \
        --max-steps 15000 \
        --test-every 16
    ;;

  "rel")
    RESULT_DIR="$DIR/results_depth_supervised_rel"
    echo "=== Running Depth-Supervised 3DGS (Relative Depth, lambda=1.0) on GPU $GPU_ID ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON "$TRAIN_SCRIPT" \
        --data-dir "$DATA_DIR" \
        --result-dir "$RESULT_DIR" \
        --mask-chassis \
        --chassis-mask-path "$MASK_PATH" \
        --depth-lambda 1.0 \
        --depth-loss-type "relative" \
        --sh-degree 3 \
        --max-steps 15000 \
        --test-every 16
    ;;

  *)
    echo "Unknown mode: $MODE"
    exit 1
    ;;
esac
