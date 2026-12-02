#!/usr/bin/env bash
# Sequential runner for pushing RGB-D-free depth & weld seam accuracy on cir1_lidar_x10:
#   0. Extract YOSO-Normal v0.3 monocular surface normal priors (952 train frames, offline fp16)
#   1. pgsr_lidar_i1_glare  : Official PGSR + LiDAR + Idea 1 (Glare-Masked LNCC & Specular Downweight)
#   2. pgsr_lidar_i2_mono   : Official PGSR + LiDAR + Idea 2 (Freq-Split YOSO-Normal Prior)
#   3. pgsr_lidar_i3_nfps   : Official PGSR + LiDAR + Idea 3 (Near-Field Co-Moving LED Photometric Stereo)
#   4. pgsr_lidar_i123_all  : Official PGSR + LiDAR + Ideas 1 + 2 + 3 Combined
#   5. Unified evaluation against D405 held-out depth & 3D Weld-Plane Oracle
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${1:-2}"

export CUDA_VISIBLE_DEVICES="$GPU"
export CUDA_HOME=/usr/local/cuda-11.8
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export HF_HOME=/ist-nas/users/pratchp/.cache/huggingface
export HF_HUB_OFFLINE=1
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"

GS=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
GSPRIOR=/ist-nas/users/pratchp/conda_envs/gsprior/bin/python
STABLENORM=/ist-nas/users/pratchp/conda_envs/stablenormal/bin/python

DATA_LID_X10="$HERE/data/cir1_lidar_x10"
MASK="$DATA_LID_X10/mask_robot_undistorted.png"
MONO_DIR="$DATA_LID_X10/normals_yoso"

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

echo "=== [0/5] Extracting YOSO-Normal v0.3 Monocular Normal Priors on GPU $GPU ==="
"$STABLENORM" "$HERE/extract_yoso_normals.py" 2>&1 | tee "$HERE/logs/extract_yoso_normals.log"

echo "=== [1/5] Training pgsr_lidar_i1_glare (Idea 1: Glare-Masked LNCC) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" "${COMMON_ARGS[@]}" \
    -m "$HERE/results/pgsr_lidar_i1_glare" \
    --glare_mask_lncc 2>&1 | tee "$HERE/logs/pgsr_lidar_i1_glare.log"

echo "=== [2/5] Training pgsr_lidar_i2_mono (Idea 2: Freq-Split YOSO-Normal Prior) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" "${COMMON_ARGS[@]}" \
    -m "$HERE/results/pgsr_lidar_i2_mono" \
    --mono_normal_dir "$MONO_DIR" \
    --mono_normal_weight 0.05 \
    --mono_normal_from_iter 3500 2>&1 | tee "$HERE/logs/pgsr_lidar_i2_mono.log"

echo "=== [3/5] Training pgsr_lidar_i3_nfps (Idea 3: Near-Field Co-Moving LED Photometric Stereo) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" "${COMMON_ARGS[@]}" \
    -m "$HERE/results/pgsr_lidar_i3_nfps" \
    --nearfield_ps_weight 0.05 2>&1 | tee "$HERE/logs/pgsr_lidar_i3_nfps.log"

echo "=== [4/5] Training pgsr_lidar_i123_all (Ideas 1 + 2 + 3 Combined) on GPU $GPU ==="
"$GSPRIOR" "$HERE/train_official_pgsr.py" "${COMMON_ARGS[@]}" \
    -m "$HERE/results/pgsr_lidar_i123_all" \
    --glare_mask_lncc \
    --mono_normal_dir "$MONO_DIR" \
    --mono_normal_weight 0.05 \
    --mono_normal_from_iter 3500 \
    --nearfield_ps_weight 0.05 2>&1 | tee "$HERE/logs/pgsr_lidar_i123_all.log"

echo "=== [5/5] Evaluating All RGB-D-Free Ablation Cells ==="
"$GSPRIOR" "$HERE/export_pgsr_new_eval.py" 2>&1 | tee "$HERE/logs/eval_rgbd_free_push.log"
"$GS" "$HERE/eval_lidar_and_official_pgsr.py" 2>&1 | tee -a "$HERE/logs/eval_rgbd_free_push.log"
echo "=== ALL RGB-D-FREE ABLATION CELLS COMPLETE ==="
