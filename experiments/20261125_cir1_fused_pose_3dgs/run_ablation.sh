#!/usr/bin/env bash
# Controlled pose ablation on cir1: identical trainer/settings as the 24.22 dB vanilla SH3 baseline
# (experiments/20261124_cir1_sunfaded_3dgs/run_vanilla_variants.sh sh3_fixedpose); only data differ.
# Usage: run_ablation.sh <A_orig|B_prevRz|C_fused_raw|D_fused_und> <gpu> [result_tag] [extra trainer args...]
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DIR/../.." && pwd)"
PYTHON="/ist-nas/users/pratchp/conda_envs/gsplat/bin/python"
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"
export CUDA_HOME="/usr/local/cuda-11.8" PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
COND=$1; GPU=${2:-0}; TAG=${3:-$COND}; shift 3 2>/dev/null || shift $#
EXTRA=("$@")   # extra trainer args, e.g. --pose-opt --pose-opt-lr 1e-5 --pose-opt-trans-prior 0 0 0
MASK="$ROOT_DIR/experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png"
[ "$COND" = "D_fused_und" ] && MASK="$DIR/mask_undistorted.png"
[ "$COND" = "D2_fused_und_robotmask" ] && MASK="$DIR/mask_robot_undistorted.png"
cd "$ROOT_DIR"
CUDA_VISIBLE_DEVICES=$GPU $PYTHON experiments/20261123_masking_highlight_ablation/train_ablation.py \
    --data-dir "$DIR/data/$COND" --result-dir "$DIR/results/$TAG" \
    --mask-chassis --chassis-mask-path "$MASK" \
    --no-sunfaded-opt --no-app-opt --no-pose-opt \
    --sh-degree 3 --max-steps 15000 --test-every 16 --disable-viewer "${EXTRA[@]}"
