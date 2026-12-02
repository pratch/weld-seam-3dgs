#!/usr/bin/env bash
# ==============================================================================
# Script: train_cir1.sh
# Trains 3DGS on the circumferential weld sequence (cir1) using:
# - SunFaded neural active lighting module
# - Robot chassis binary loss masking
# - Camera pose optimization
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
RESULT_DIR="$DIR/results_sunfaded_cir1"
MASK_PATH="$DIR/static_chassis_mask.png"

echo "=========================================================="
echo " Starting 3DGS Training on cir1 (Circumferential Seam)    "
echo " Data Directory:   $DATA_DIR"
echo " Results Directory: $RESULT_DIR"
echo " Chassis Mask:     $MASK_PATH"
echo " GPU:              RTX 4090 (Device 1)"
echo "=========================================================="

CUDA_VISIBLE_DEVICES=1 $PYTHON "$ROOT_DIR/experiments/20261123_masking_highlight_ablation/train_sunfaded_masked.py" \
    --data_dir "$DATA_DIR" \
    --result_dir "$RESULT_DIR" \
    --mask_chassis \
    --chassis_mask_path "$MASK_PATH" \
    --sunfaded_opt \
    --pose_opt \
    --sh_degree 1 \
    --sunfaded_tv_weight 0.01 \
    --sunfaded_tile_size 16 \
    --max_steps 15000 \
    --test_every 16

echo "=========================================================="
echo " cir1 3DGS Training Complete!"
echo " Checkpoints saved to: $RESULT_DIR/ckpts"
echo "=========================================================="
