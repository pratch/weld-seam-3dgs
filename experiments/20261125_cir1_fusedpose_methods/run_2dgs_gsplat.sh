#!/usr/bin/env bash
# Train official gsplat 2DGS (`simple_trainer_2dgs.py` adaptation) on `cir1_fused`.
# Usage: ./run_2dgs_gsplat.sh [gpu=0] [result_dir_name=results] [extra tyro args...]
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DIR/../.." && pwd)"
GPU="${1:-0}"
RES_NAME="${2:-results}"
shift 2 2>/dev/null || shift $#
EXTRA=("$@")

export CUDA_HOME=/usr/local/cuda-11.8
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"

PY=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
OUT="$DIR/methods/2dgs_gsplat/$RES_NAME"
mkdir -p "$DIR/logs"

cd "$ROOT_DIR"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$DIR/methods/2dgs_gsplat/train_simple_2dgs.py" \
    --data-dir "$DIR/data/cir1_fused" \
    --result-dir "$OUT" \
    --chassis-mask-path "$DIR/data/cir1_fused/mask_robot_undistorted.png" \
    "${EXTRA[@]}" 2>&1 | tee "$DIR/logs/2dgs_gsplat_${RES_NAME}.log"
