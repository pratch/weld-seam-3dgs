"""Re-run the gated (V4) detector on the 8 3DGS/2DGS cells and SAVE the detected line (p1,p2).
Run: CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 nice -n 10 /ist-nas/users/pratchp/conda_envs/gsplat/bin/python save_gsplat_lines.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABL = HERE.parent / "20261129_cir1_depth_supervision_ablation"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ABL))
import capture  # noqa: E402  (must precede evaluate_ablation_matrix)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import evaluate_ablation_matrix as E  # noqa: E402

parser = E.Parser(data_dir=str(E.DATA), factor=1, normalize=True, test_every=16)
mm = float(np.cbrt(np.linalg.det(np.linalg.inv(parser.transform)[:3, :3])))
plid = E.Parser(data_dir=str(ABL / "data/cir1_lidar"), factor=1, normalize=True, test_every=16)
mml = float(np.cbrt(np.linalg.det(np.linalg.inv(plid.transform)[:3, :3])))
ds = float((E.METHODS_EXP / "depth_scale.txt").read_text().strip()); zf = 10.0 / ds
scene = json.loads((E.VIEWER_OUT / "scene_data.json").read_text())
intr, frames = scene["intrinsics"], scene["frames"]
mask = cv2.imread(str(E.DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
R = ABL / "results"
cells = {"3dgs_l0": ("3dgs", E.REF3DGS / "results/D2_fused_und_robotmask/ckpts/ckpt_14999_rank0.pt", parser, mm),
         "3dgs_l20": ("3dgs", R / "3dgs_depth_l20/ckpts/ckpt_14999_rank0.pt", parser, mm),
         "3dgs_lidar_l5": ("3dgs", R / "3dgs_lidar_l5/ckpts/ckpt_14999_rank0.pt", plid, mml),
         "3dgs_lidar_simple_yoso": ("3dgs", R / "3dgs_lidar_simple_yoso/ckpts/ckpt_14999_rank0.pt", plid, mml),
         "2dgs_l20": ("2dgs", R / "2dgs_depth_l20/ckpts/ckpt_29999.pt", parser, mm),
         "2dgs_lidar_l5": ("2dgs", R / "2dgs_lidar_l5/ckpts/ckpt_29999.pt", plid, mml),
         "2dgs_lidar_simple_yoso": ("2dgs", R / "2dgs_lidar_simple_yoso/ckpts/ckpt_29999.pt", plid, mml),
         "2dgs_l0": ("2dgs", E.METHODS_EXP / "methods/2dgs_gsplat/results_pure_rgb/ckpts/ckpt_29999.pt", parser, mm)}
old = json.loads((R / "gsplat_v4_per_frame.json").read_text())
ts = [f["timestamp"] for f in frames]
out = {}
for k, (kind, ck, p, m) in cells.items():
    if not ck.exists():
        print("missing", k, ck); continue
    capture.reset()
    _, v4, _, _ = E.run_seams_on_gsplat(kind, ck, p, m, frames, intr, zf, mask)
    lines = capture.gate([r for r in capture.v4_records()], ts)
    # reproduction check against the stored (line-less) detections
    mism = sum(1 for a, b in zip(lines, old[k]) if (a is None) != (b is None) or (a is not None and abs(a["err_mm"] - b["err_mm"]) > 0.011))
    print(f"done {k}: detected {sum(l is not None for l in lines)}  mismatches vs stored: {mism}", flush=True)
    out[k] = [capture.slim(l) for l in lines]
    json.dump(out, open(HERE / "results/lines_gsplat.json", "w"))
