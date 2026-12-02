#!/bin/bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/ist-nas/users/pratchp/conda_envs/gsplat/bin/python"

echo "=== Launching Run 1: Standoff Prior (no pose_opt) on GPU 1 ==="
CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 $PYTHON $DIR/train.py default \
    --data_dir $DIR/data_standoff \
    --result_dir $DIR/results_standoff_noopt \
    --data_factor 1 \
    --max_steps 15000 \
    --eval_steps 5000 15000 \
    --save_steps 5000 15000 \
    --ply_steps 15000 \
    --disable_video \
    --disable_viewer > $DIR/run_standoff_noopt.log 2>&1 &
PID1=$!

echo "=== Launching Run 2: Standoff Prior + Pose Opt on GPU 0 ==="
CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 $PYTHON $DIR/train.py default \
    --data_dir $DIR/data_standoff \
    --result_dir $DIR/results_standoff_poseopt \
    --data_factor 1 \
    --max_steps 15000 \
    --eval_steps 5000 15000 \
    --save_steps 5000 15000 \
    --ply_steps 15000 \
    --pose_opt \
    --disable_video \
    --disable_viewer > $DIR/run_standoff_poseopt.log 2>&1 &
PID2=$!

echo "Run 1 started with PID $PID1 on GPU 1"
echo "Run 2 started with PID $PID2 on GPU 0"
echo "Waiting for both runs to complete..."

wait $PID1
echo "Run 1 (Standoff no-opt) completed!"

wait $PID2
echo "Run 2 (Standoff + Pose Opt) completed!"

echo "All training runs finished successfully!"
