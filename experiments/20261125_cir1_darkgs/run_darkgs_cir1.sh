#!/usr/bin/env bash
# ==============================================================================
# Script: run_darkgs_cir1.sh
# Trains DarkGS (IROS 2024 Oral) on circumferential weld sequence (cir1)
# with static robot chassis masking and calibrated FAST-LIO2 poses.
# ==============================================================================

set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DIR/../.." && pwd)"

export CUDA_VISIBLE_DEVICES=${1:-0}
export CUDA_HOME="/usr/local/cuda-12.4"
export PATH="/usr/local/cuda-12.4/bin:/ist-nas/users/pratchp/conda_envs/gaussian_splatting/bin:$PATH"
export PYTHON="/ist-nas/users/pratchp/conda_envs/gaussian_splatting/bin/python"
export PYTHONUNBUFFERED=1

DATA_DIR="$ROOT_DIR/experiments/20261124_cir1_sunfaded_3dgs/data_cir1"
MASK_PATH="$ROOT_DIR/experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png"
OUTPUT_DIR="$DIR/output/darkgs_cir1"
TRAIN_SCRIPT="$ROOT_DIR/third_party/darkgs/train.py"

echo "=== Launching DarkGS Training on cir1 (GPU $CUDA_VISIBLE_DEVICES) ==="
echo "Data:   $DATA_DIR"
echo "Mask:   $MASK_PATH"
echo "Output: $OUTPUT_DIR"

$PYTHON "$TRAIN_SCRIPT" \
    -s "$DATA_DIR" \
    -m "$OUTPUT_DIR" \
    --chassis_mask "$MASK_PATH" \
    --iterations 15000 \
    --test_iterations 5000 10000 15000 \
    --save_iterations 5000 10000 15000 \
    --checkpoint_iterations 5000 10000 15000

echo "=== DarkGS Training Completed Successfully ==="
