#!/usr/bin/env bash
# 2DGS variant: identical to run_method.sh 2dgs except the densification strategy = MCMC with a 300k cap
# (same budget/strategy as the vanilla 3DGS reference). The original DefaultStrategy recipe grows without bound
# (4.7M surfels) into near-camera shards on the fused poses. Usage: run_2dgs_mcmc.sh <gpu>
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DIR/../.." && pwd)"
DATA="$DIR/data/cir1_fused"; MASK="$DATA/mask_robot_undistorted.png"
export CUDA_HOME=/usr/local/cuda-11.8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"
export D405_M_PER_UNIT=$(python3 -c "print(1e-4*float(open('$DIR/depth_scale.txt').read()))")
GS=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
GPU=${1:-1}; OUT="$DIR/methods/2dgs_mcmc/results"
cd "$ROOT_DIR"
CUDA_VISIBLE_DEVICES=$GPU $GS "$DIR/methods/2dgs/train_2dgs.py" \
    --data_dir "$DATA" --output_dir "$OUT" --chassis_mask "$MASK" --init_ply "$DATA/init_points.ply" \
    --max_steps 15000 --depth_lambda 20.0 --depth_from_iter 100 --normal_lambda 0.05 --dist_lambda 0.0 \
    --save_steps 5000 10000 15000 --strategy mcmc --cap_max 300000
CUDA_VISIBLE_DEVICES=$GPU $GS "$DIR/methods/2dgs/render_and_evaluate_2dgs.py" \
    -m "$OUT" -s "$DATA" --chassis_mask "$MASK" --iteration 15000 --test_every 16
