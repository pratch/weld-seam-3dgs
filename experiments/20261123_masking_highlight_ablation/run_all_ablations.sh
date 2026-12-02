#!/usr/bin/env bash

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/ist-nas/users/pratchp/conda_envs/gsplat/bin/python"

echo "======================================================="
echo " Starting Ablation Benchmark: Chassis Masking & Glare   "
echo "======================================================="

# --- BATCH 1: Retinex + Chassis Mask (GPU 0) & SunFaded + Chassis Mask (GPU 1) ---
echo "[Batch 1/2] Launching:"
echo "  - GPU 0: Retinex Illumination-Flattened + Chassis Mask"
echo "  - GPU 1: SunFaded Active Lighting + Chassis Mask"

CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
$PYTHON "$DIR/train_ablation.py" \
    --no-sunfaded_opt --no-app_opt --sh_degree 1 --mask_chassis --no-mask_specular \
    --data_dir "$DIR/data_forward_retinex" \
    --result_dir "$DIR/results_retinex_chassis" > "$DIR/retinex_chassis.log" 2>&1 &
PID_RETINEX=$!

CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
$PYTHON "$DIR/train_ablation.py" \
    --sunfaded_opt --mask_chassis --no-mask_specular \
    --data_dir "$DIR/data_forward" \
    --result_dir "$DIR/results_sunfaded_chassis" > "$DIR/sunfaded_chassis.log" 2>&1 &
PID_SUNFADED1=$!

echo "Batch 1 PIDs: Retinex=$PID_RETINEX, SunFaded=$PID_SUNFADED1. Waiting for completion (~7 min)..."
wait $PID_RETINEX || true
wait $PID_SUNFADED1 || true
echo "=== Batch 1 Finished ==="

# --- BATCH 2: Pure 3DGS + Chassis Mask (GPU 0) & SunFaded + Dual Masking (GPU 1) ---
echo "[Batch 2/2] Launching:"
echo "  - GPU 0: Pure 3DGS (SH=1) + Chassis Mask"
echo "  - GPU 1: SunFaded + Chassis Mask + Specular Glare Mask"

CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
$PYTHON "$DIR/train_ablation.py" \
    --no-sunfaded_opt --no-app_opt --sh_degree 1 --mask_chassis --no-mask_specular \
    --data_dir "$DIR/data_forward" \
    --result_dir "$DIR/results_mcmc_chassis_pure3dgs" > "$DIR/pure3dgs_chassis.log" 2>&1 &
PID_PURE3DGS=$!

CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
$PYTHON "$DIR/train_ablation.py" \
    --sunfaded_opt --mask_chassis --mask_specular \
    --data_dir "$DIR/data_forward" \
    --result_dir "$DIR/results_sunfaded_chassis_specular" > "$DIR/sunfaded_chassis_specular.log" 2>&1 &
PID_SUNFADED2=$!

echo "Batch 2 PIDs: Pure3DGS=$PID_PURE3DGS, SunFaded+DualMask=$PID_SUNFADED2. Waiting for completion (~7 min)..."
wait $PID_PURE3DGS || true
wait $PID_SUNFADED2 || true
echo "=== Batch 2 Finished ==="

echo "Running full evaluation compilation..."
$PYTHON "$DIR/evaluate_all.py"
echo "=== All Ablation Runs & Evaluations Complete! ==="
