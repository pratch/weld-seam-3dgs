#!/usr/bin/env bash
set -e

echo "=== Starting Batch 2 Experiments ==="
# Run 3: Retinex Preprocessing + Chassis Mask on GPU 0
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261123_masking_highlight_ablation/train_ablation.py \
    --no-sunfaded_opt --app_opt --mask_chassis --no-mask_specular \
    --data_dir experiments/20261123_masking_highlight_ablation/data_forward_retinex \
    --result_dir experiments/20261123_masking_highlight_ablation/results_retinex_chassis &
PID_RETINEX=$!

# Run 4: SunFaded Active Lighting + Chassis Mask + Specular Mask on GPU 1
CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261123_masking_highlight_ablation/train_ablation.py \
    --sunfaded_opt --mask_chassis --mask_specular \
    --result_dir experiments/20261123_masking_highlight_ablation/results_sunfaded_chassis_specular &
PID_SUNFADED=$!

echo "Launched Retinex (PID $PID_RETINEX) on GPU 0 and SunFaded+Masks (PID $PID_SUNFADED) on GPU 1"
wait $PID_RETINEX
wait $PID_SUNFADED
echo "=== Batch 2 Completed Successfully ==="
