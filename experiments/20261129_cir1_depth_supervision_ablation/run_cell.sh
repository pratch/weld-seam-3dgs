#!/usr/bin/env bash
# Train missing cells of the (3DGS, 2DGS, PGSR) x (RGB-only vs +D405 Depth) ablation on cir1_fused.
# Usage: ./run_cell.sh <pgsr_no_depth|3dgs_depth_l2|3dgs_depth_l20|2dgs_depth_l20> <gpu>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$HERE/../.." && pwd)"
METHODS_DIR="$ROOT_DIR/experiments/20261125_cir1_fusedpose_methods"

CELL="${1:?cell required}"
GPU="${2:-0}"

export CUDA_HOME=/usr/local/cuda-11.8
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"

GS=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
GSPRIOR=/ist-nas/users/pratchp/conda_envs/gsprior/bin/python
D405_UNIT=$(python3 -c "print(1e-4*float(open('$METHODS_DIR/depth_scale.txt').read()))")
export D405_M_PER_UNIT="$D405_UNIT"

mkdir -p "$HERE/logs" "$HERE/results"
cd "$ROOT_DIR"

case "$CELL" in
  pgsr_no_depth)
    export PGSR_SCENE_SCALE=10
    export D405_M_PER_UNIT=$(python3 -c "print(10*$D405_UNIT)")
    DATA_X10="$METHODS_DIR/data/cir1_fused_x10"
    OUT="$HERE/results/pgsr_no_depth"
    CUDA_VISIBLE_DEVICES="$GPU" "$GSPRIOR" "$METHODS_DIR/methods/pgsr/train_pgsr.py" \
        -s "$DATA_X10" -m "$OUT" --iterations 15000 \
        --depth_weight 0.0 --depth_from_iter 100 \
        --single_view_weight_from_iter 500 --multi_view_weight_from_iter 1000 \
        --saving_iterations 5000 10000 15000 --checkpoint_iterations 15000 \
        --chassis_mask_path "$DATA_X10/mask_robot_undistorted.png" 2>&1 | tee "$HERE/logs/pgsr_no_depth.log"
    CUDA_VISIBLE_DEVICES="$GPU" "$GSPRIOR" "$METHODS_DIR/methods/pgsr/render_and_evaluate_pgsr.py" \
        -m "$OUT" -s "$DATA_X10" --iteration 15000 --test_every 16 2>&1 | tee -a "$HERE/logs/pgsr_no_depth.log"
    ;;
  3dgs_depth_l2)
    CUDA_VISIBLE_DEVICES="$GPU" "$GS" "$HERE/train_3dgs_depth.py" \
        --result-dir "$HERE/results/3dgs_depth_l2" \
        --d405-depth-lambda 2.0 --d405-depth-start-iter 500 2>&1 | tee "$HERE/logs/3dgs_depth_l2.log"
    ;;
  3dgs_depth_l20)
    CUDA_VISIBLE_DEVICES="$GPU" "$GS" "$HERE/train_3dgs_depth.py" \
        --result-dir "$HERE/results/3dgs_depth_l20" \
        --d405-depth-lambda 20.0 --d405-depth-start-iter 100 2>&1 | tee "$HERE/logs/3dgs_depth_l20.log"
    ;;
  2dgs_depth_l20)
    CUDA_VISIBLE_DEVICES="$GPU" "$GS" "$METHODS_DIR/methods/2dgs_gsplat/train_simple_2dgs.py" \
        --data-dir "$METHODS_DIR/data/cir1_fused" \
        --result-dir "$HERE/results/2dgs_depth_l20" \
        --chassis-mask-path "$METHODS_DIR/data/cir1_fused/mask_robot_undistorted.png" \
        --grow-grad2d 0.0006 --d405-depth-lambda 20.0 --d405-depth-start-iter 100 2>&1 | tee "$HERE/logs/2dgs_depth_l20.log"
    ;;
  *)
    echo "Unknown cell: $CELL"
    exit 1
    ;;
esac

