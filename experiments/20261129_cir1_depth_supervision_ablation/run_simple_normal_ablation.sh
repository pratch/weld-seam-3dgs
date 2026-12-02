#!/usr/bin/env bash
# Simplified Monocular Normal Prior Ablation on cir1_lidar_x10 (ZERO D405 RGB-D):
# Tests dropping the 51x51 frequency split + stopgrad + glare mask completely, using only
# the textbook 1-line MonoSDF/DN-Splatter cosine normal loss:
#     L_mono = lambda_mono * (1 - n_render · n_mono)
#
#   1. pgsr_lidar_simple_yoso         : Official PGSR + LiDAR (λ=5) + Plain Raw Cosine Loss (YOSO 1-step)
#   2. extract_stablenormal_4step.py  : Extract Full 4-Step StableNormal (DINOv2 + DDIM) maps
#   3. pgsr_lidar_simple_stablenormal : Official PGSR + LiDAR (λ=5) + Plain Raw Cosine Loss (Full StableNormal)
#   4. Unified evaluation against D405 held-out depth & 3D Weld-Plane Oracle
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${1:-2}"

export CUDA_VISIBLE_DEVICES="$GPU"
export CUDA_HOME=/usr/local/cuda-11.8
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export HF_HOME=/ist-nas/users/pratchp/.cache/huggingface
export TORCH_HOME=/ist-nas/users/pratchp/.cache/torch
export HF_HUB_OFFLINE=1
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"

GS=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
GSPRIOR=/ist-nas/users/pratchp/conda_envs/gsprior/bin/python
STABLENORM=/ist-nas/users/pratchp/conda_envs/stablenormal/bin/python

DATA_LID_X10="$HERE/data/cir1_lidar_x10"
MASK="$DATA_LID_X10/mask_robot_undistorted.png"
YOSO_DIR="$DATA_LID_X10/normals_yoso"
SN_DIR="$DATA_LID_X10/normals_stablenormal"

COMMON_ARGS=(
    -s "$DATA_LID_X10"
    --data_device cpu
    --iterations 15000
    --densify_until_iter 9000
    --position_lr_max_steps 15000
    --single_view_weight_from_iter 3500
    --multi_view_weight_from_iter 3500
    --max_all_points 1200000
    --spatial_lr_scale 1.5
    --depth_weight 5.0
    --depth_from_iter 300
    --depth_deadzone_mm 1.0
    --depth_scale_scene_per_u16 0.001
    --chassis_mask_path "$MASK"
)

mkdir -p "$HERE/logs" "$HERE/results"

echo "=== [1/4] Training pgsr_lidar_simple_yoso (Plain 1-Line Cosine Loss + YOSO) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" "${COMMON_ARGS[@]}" \
    -m "$HERE/results/pgsr_lidar_simple_yoso" \
    --mono_normal_dir "$YOSO_DIR" \
    --mono_normal_mode raw \
    --mono_normal_weight 0.05 \
    --mono_normal_from_iter 3500 2>&1 | tee "$HERE/logs/pgsr_lidar_simple_yoso.log"

echo "=== [2/4] Extracting Full 4-Step StableNormal (DINOv2 + DDIM) Priors on GPU $GPU ==="
"$STABLENORM" "$HERE/extract_stablenormal_4step.py" --steps 4 --res 640 2>&1 | tee "$HERE/logs/extract_stablenormal_4step.log"

echo "=== [3/4] Training pgsr_lidar_simple_stablenormal (Plain 1-Line Cosine Loss + Full StableNormal) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" "${COMMON_ARGS[@]}" \
    -m "$HERE/results/pgsr_lidar_simple_stablenormal" \
    --mono_normal_dir "$SN_DIR" \
    --mono_normal_mode raw \
    --mono_normal_weight 0.05 \
    --mono_normal_from_iter 3500 2>&1 | tee "$HERE/logs/pgsr_lidar_simple_stablenormal.log"

echo "=== [4/4] Evaluating Simplified Normal Runs ==="
"$GSPRIOR" "$HERE/export_pgsr_new_eval.py" 2>&1 | tee "$HERE/logs/eval_simple_normal.log"
"$GS" "$HERE/eval_lidar_and_official_pgsr.py" 2>&1 | tee -a "$HERE/logs/eval_simple_normal.log"
echo "=== SIMPLIFIED NORMAL ABLATION COMPLETE ==="
