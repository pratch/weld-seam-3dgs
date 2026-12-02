#!/usr/bin/env bash
# ==============================================================================
# Script: run_vanilla_variants.sh
# Benchmarks Vanilla 3DGS variants on circumferential weld sequence (cir1)
# with robot chassis masking and ZERO opacity regularization.
# ==============================================================================

set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DIR/../.." && pwd)"

PYTHON="/ist-nas/users/pratchp/conda_envs/gsplat/bin/python"
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"
export CUDA_HOME="/usr/local/cuda-11.8"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

DATA_DIR="$DIR/data_cir1"
MASK_PATH="$DIR/static_chassis_mask.png"
TRAIN_SCRIPT="$ROOT_DIR/experiments/20261123_masking_highlight_ablation/train_ablation.py"

VARIANT=${1:-"sh1_fixedpose"}
GPU_ID=${2:-0}

case "$VARIANT" in
  "sh1_fixedpose")
    RESULT_DIR="$DIR/results_vanilla_sh1_fixedpose"
    echo "=== Running Variant 1: Vanilla SH=1 + Fixed Poses + Chassis Mask on GPU $GPU_ID ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON "$TRAIN_SCRIPT" \
        --data-dir "$DATA_DIR" \
        --result-dir "$RESULT_DIR" \
        --mask-chassis \
        --chassis-mask-path "$MASK_PATH" \
        --no-sunfaded-opt \
        --no-app-opt \
        --no-pose-opt \
        --sh-degree 1 \
        --max-steps 15000 \
        --test-every 16
    ;;

  "sh3_fixedpose")
    RESULT_DIR="$DIR/results_vanilla_sh3_fixedpose"
    echo "=== Running Variant 2: Vanilla SH=3 + Fixed Poses + Chassis Mask on GPU $GPU_ID ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON "$TRAIN_SCRIPT" \
        --data-dir "$DATA_DIR" \
        --result-dir "$RESULT_DIR" \
        --mask-chassis \
        --chassis-mask-path "$MASK_PATH" \
        --no-sunfaded-opt \
        --no-app-opt \
        --no-pose-opt \
        --sh-degree 3 \
        --max-steps 15000 \
        --test-every 16
    ;;

  "classic_fixedpose")
    RESULT_DIR="$DIR/results_vanilla_classic_fixedpose"
    echo "=== Running Variant 3: Classic 3DGS Strategy + Fixed Poses + Chassis Mask on GPU $GPU_ID ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON "$TRAIN_SCRIPT" \
        --data-dir "$DATA_DIR" \
        --result-dir "$RESULT_DIR" \
        --mask-chassis \
        --chassis-mask-path "$MASK_PATH" \
        --no-sunfaded-opt \
        --no-app-opt \
        --no-pose-opt \
        --sh-degree 1 \
        --max-steps 15000 \
        --test-every 16 \
        strategy:default-strategy
    ;;

  *)
    echo "Unknown variant: $VARIANT"
    exit 1
    ;;
esac
