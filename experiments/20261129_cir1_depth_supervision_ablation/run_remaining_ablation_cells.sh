#!/usr/bin/env bash
# Completes all remaining cells of the full (3DGS, 2DGS, Official PGSR) ablation matrix:
#   1. 3dgs_lidar_simple_yoso : Vanilla 3DGS + LiDAR (λ=5) + Simple 1-Line Cosine Normal (YOSO)
#   2. 2dgs_lidar_l5          : 2DGS + LiDAR (λ=5, no RGB-D baseline)
#   3. 2dgs_lidar_simple_yoso : 2DGS + LiDAR (λ=5) + Simple 1-Line Cosine Normal (YOSO)
#   4. pgsr_official_d405_l20 : Bug-fixed Official PGSR + D405 Depth Supervision (λ=20)
#   5. Unified evaluation + 2x3 / 2x4 video regeneration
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

DATA_LID="$HERE/data/cir1_lidar"
MASK_LID="$DATA_LID/mask_robot_undistorted.png"
YOSO_DIR="$HERE/data/cir1_lidar_x10/normals_yoso"

DATA_D405_X10="$METHODS_DIR/data/cir1_fused_x10"
MASK_D405_X10="$DATA_D405_X10/mask_robot_undistorted.png"
D405_SCENE_SCALE_U16=$(python3 -c "print(f'{1e-3 * float(open(\"$METHODS_DIR/depth_scale.txt\").read().strip()):.9f}')")

mkdir -p "$HERE/logs" "$HERE/results"

echo "=== [1/5] Training 3dgs_lidar_simple_yoso (3DGS + LiDAR λ=5 + Simple Cosine YOSO) on GPU $GPU ==="
"$GS" "$HERE/train_3dgs_depth.py" \
    --data-dir "$DATA_LID" \
    --result-dir "$HERE/results/3dgs_lidar_simple_yoso" \
    --chassis-mask-path "$MASK_LID" \
    --d405-depth-lambda 5.0 \
    --d405-depth-start-iter 200 \
    --depth-unit-scale 1.0 \
    --mono-normal-dir "$YOSO_DIR" \
    --mono-normal-lambda 0.05 \
    --mono-normal-start-iter 1500 2>&1 | tee "$HERE/logs/3dgs_lidar_simple_yoso.log"

echo "=== [2/5] Training 2dgs_lidar_l5 (2DGS + LiDAR λ=5 Baseline, No RGB-D) on GPU $GPU ==="
"$GS" "$HERE/train_2dgs_depth_normal.py" \
    --data-dir "$DATA_LID" \
    --result-dir "$HERE/results/2dgs_lidar_l5" \
    --chassis-mask-path "$MASK_LID" \
    --grow-grad2d 0.0006 \
    --d405-depth-lambda 5.0 \
    --d405-depth-start-iter 200 \
    --depth-unit-scale 1.0 2>&1 | tee "$HERE/logs/2dgs_lidar_l5.log"

echo "=== [3/5] Training 2dgs_lidar_simple_yoso (2DGS + LiDAR λ=5 + Simple Cosine YOSO) on GPU $GPU ==="
"$GS" "$HERE/train_2dgs_depth_normal.py" \
    --data-dir "$DATA_LID" \
    --result-dir "$HERE/results/2dgs_lidar_simple_yoso" \
    --chassis-mask-path "$MASK_LID" \
    --grow-grad2d 0.0006 \
    --d405-depth-lambda 5.0 \
    --d405-depth-start-iter 200 \
    --depth-unit-scale 1.0 \
    --mono-normal-dir "$YOSO_DIR" \
    --mono-normal-lambda 0.05 \
    --mono-normal-start-iter 3000 2>&1 | tee "$HERE/logs/2dgs_lidar_simple_yoso.log"

echo "=== [4/5] Training pgsr_official_d405_l20 (Bug-Fixed Official PGSR + D405 Depth λ=20, scale=$D405_SCENE_SCALE_U16) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" \
    -s "$DATA_D405_X10" \
    -m "$HERE/results/pgsr_official_d405_l20" \
    --data_device cpu \
    --iterations 15000 \
    --densify_until_iter 9000 \
    --position_lr_max_steps 15000 \
    --single_view_weight_from_iter 3500 \
    --multi_view_weight_from_iter 3500 \
    --max_all_points 1200000 \
    --spatial_lr_scale 1.5 \
    --depth_weight 20.0 \
    --depth_from_iter 100 \
    --depth_scale_scene_per_u16 "$D405_SCENE_SCALE_U16" \
    --chassis_mask_path "$MASK_D405_X10" 2>&1 | tee "$HERE/logs/pgsr_official_d405_l20.log"

echo "=== [5/5] Evaluating All New Runs & Regenerating Updated 2x3 / 2x4 Comparison Videos ==="
"$GSPRIOR" "$HERE/export_pgsr_new_eval.py" 2>&1 | tee "$HERE/logs/eval_remaining_cells.log"
"$GS" "$HERE/eval_lidar_and_official_pgsr.py" 2>&1 | tee -a "$HERE/logs/eval_remaining_cells.log"
"$GS" "$HERE/render_updated_and_lidar_videos.py" 2>&1 | tee "$HERE/logs/render_updated_videos_d405_pgsr.log"
echo "=== ALL REMAINING ABLATION CELLS & VIDEOS COMPLETE ==="
