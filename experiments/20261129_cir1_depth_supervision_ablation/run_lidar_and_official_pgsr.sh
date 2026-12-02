#!/usr/bin/env bash
# Sequential runner for:
#   1. 3dgs_lidar_l5          (Vanilla 3DGS + LiDAR init & LiDAR depth supervision, ZERO D405)
#   2. pgsr_official_no_depth (Bug-fixed Official PGSR without depth supervision, lambda=0)
#   3. pgsr_official_lidar_l5 (Bug-fixed Official PGSR + LiDAR init & LiDAR depth supervision, ZERO D405)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$HERE/../.." && pwd)"
METHODS_DIR="$ROOT_DIR/experiments/20261125_cir1_fusedpose_methods"

GPU="${1:-2}"
export CUDA_VISIBLE_DEVICES="$GPU"
export CUDA_HOME=/usr/local/cuda-11.8
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"

GS=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
GSPRIOR=/ist-nas/users/pratchp/conda_envs/gsprior/bin/python

mkdir -p "$HERE/logs" "$HERE/results"

echo "=== [1/3] Training Vanilla 3DGS + LiDAR Depth Supervision (ZERO D405) on GPU $GPU ==="
"$GS" "$HERE/train_3dgs_depth.py" \
    --data-dir "$HERE/data/cir1_lidar" \
    --result-dir "$HERE/results/3dgs_lidar_l5" \
    --chassis-mask-path "$HERE/data/cir1_lidar/mask_robot_undistorted.png" \
    --d405-depth-lambda 5.0 \
    --d405-depth-start-iter 200 \
    --depth-unit-scale 1.0 2>&1 | tee "$HERE/logs/3dgs_lidar_l5.log"

echo "=== [2/3] Training Bug-Fixed Official PGSR WITHOUT Depth Supervision (lambda=0) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" \
    -s "$METHODS_DIR/data/cir1_fused_x10" \
    -m "$HERE/results/pgsr_official_no_depth" \
    --data_device cpu \
    --iterations 15000 \
    --densify_until_iter 9000 \
    --position_lr_max_steps 15000 \
    --single_view_weight_from_iter 3500 \
    --multi_view_weight_from_iter 3500 \
    --max_all_points 1200000 \
    --spatial_lr_scale 1.5 \
    --depth_weight 0.0 \
    --chassis_mask_path "$METHODS_DIR/data/cir1_fused_x10/mask_robot_undistorted.png" 2>&1 | tee "$HERE/logs/pgsr_official_no_depth.log"

echo "=== [3/3] Training Bug-Fixed Official PGSR + LiDAR Depth Supervision (ZERO D405) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" \
    -s "$HERE/data/cir1_lidar_x10" \
    -m "$HERE/results/pgsr_official_lidar_l5" \
    --data_device cpu \
    --iterations 15000 \
    --densify_until_iter 9000 \
    --position_lr_max_steps 15000 \
    --single_view_weight_from_iter 3500 \
    --multi_view_weight_from_iter 3500 \
    --max_all_points 1200000 \
    --spatial_lr_scale 1.5 \
    --depth_weight 5.0 \
    --depth_from_iter 300 \
    --depth_deadzone_mm 1.0 \
    --depth_scale_scene_per_u16 0.001 \
    --chassis_mask_path "$HERE/data/cir1_lidar_x10/mask_robot_undistorted.png" 2>&1 | tee "$HERE/logs/pgsr_official_lidar_l5.log"

echo "=== ALL 3 TRAINING RUNS COMPLETE ==="
