#!/usr/bin/env bash
# Re-run past cir1 methods on the corrected (fused) poses. Each keeps its ORIGINAL cir1 hyper-parameters; only the
# inputs change: fused poses (fixed, no pose-opt), undistorted images, full robot mask, pose-consistent depth scale.
# Usage: run_method.sh <sunfaded|2dgs|pgsr> <gpu>
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DIR/../.." && pwd)"
DATA="$DIR/data/cir1_fused"
MASK="$DATA/mask_robot_undistorted.png"
export CUDA_HOME=/usr/local/cuda-11.8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PATH="/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:$PATH"
# metres per raw D405 unit, at the scale the fused poses were solved with (see prepare.py / depth_scale.txt)
export D405_M_PER_UNIT=$(python3 -c "print(1e-4*float(open('$DIR/depth_scale.txt').read()))")
GS=/ist-nas/users/pratchp/conda_envs/gsplat/bin/python
GSPRIOR=/ist-nas/users/pratchp/conda_envs/gsprior/bin/python
METHOD=$1; GPU=${2:-0}
OUT="$DIR/methods/$METHOD/results"
cd "$ROOT_DIR"
case "$METHOD" in
  sunfaded)   # original: 20261124_cir1_sunfaded_3dgs/train_cir1.sh (SH1, tile 16, TV 0.01, 15k, test_every 16)
    CUDA_VISIBLE_DEVICES=$GPU $GS experiments/20261123_masking_highlight_ablation/train_sunfaded_masked.py \
        --data-dir "$DATA" --result-dir "$OUT" --mask-chassis --chassis-mask-path "$MASK" \
        --sunfaded-opt --no-pose-opt --sh-degree 1 --sunfaded-tv-weight 0.01 --sunfaded-tile-size 16 \
        --max-steps 15000 --test-every 16 --disable-viewer --no-load-exposure
    ;;
  2dgs)       # original: 20261125_cir1_2dgs_surface (depth 20, normal 0.05, dist 0)
    CUDA_VISIBLE_DEVICES=$GPU $GS "$DIR/methods/2dgs/train_2dgs.py" \
        --data_dir "$DATA" --output_dir "$OUT" --chassis_mask "$MASK" --init_ply "$DATA/init_points.ply" \
        --max_steps 15000 --depth_lambda 20.0 --depth_from_iter 100 --normal_lambda 0.05 --dist_lambda 0.0 \
        --save_steps 5000 10000 15000
    CUDA_VISIBLE_DEVICES=$GPU $GS "$DIR/methods/2dgs/render_and_evaluate_2dgs.py" \
        -m "$OUT" -s "$DATA" --chassis_mask "$MASK" --iteration 15000 --test_every 16
    ;;
  pgsr)       # original: 20261125_cir1_pgsr_surface (depth 20 from 100, single-view 500, multi-view 1000)
    # diff-plane-rasterization culls view-space z <= 0.2 and the wall is ~0.074 m away -> train on the x10 scene.
    export PGSR_SCENE_SCALE=10
    export D405_M_PER_UNIT=$(python3 -c "print(10*$D405_M_PER_UNIT)")
    DATA="$DIR/data/cir1_fused_x10"
    CUDA_VISIBLE_DEVICES=$GPU $GSPRIOR "$DIR/methods/pgsr/train_pgsr.py" \
        -s "$DATA" -m "$OUT" --iterations 15000 --depth_weight 20.0 --depth_from_iter 100 \
        --single_view_weight_from_iter 500 --multi_view_weight_from_iter 1000 \
        --saving_iterations 5000 10000 15000 --checkpoint_iterations 15000 --chassis_mask_path "$DATA/mask_robot_undistorted.png"
    CUDA_VISIBLE_DEVICES=$GPU $GSPRIOR "$DIR/methods/pgsr/render_and_evaluate_pgsr.py" \
        -m "$OUT" -s "$DATA" --iteration 15000 --test_every 16
    ;;
  *) echo "unknown method $METHOD"; exit 1 ;;
esac
