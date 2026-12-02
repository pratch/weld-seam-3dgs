"""Save per-frame gated (V4) seam detections of the 3DGS/2DGS cells (they were not stored), for re-scoring.
Run: CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 nice -n 10 python save_gsplat_v4_per_frame.py  -> results/gsplat_v4_per_frame.json"""
import json
import cv2, numpy as np
import evaluate_ablation_matrix as E
HERE = E.HERE
parser = E.Parser(data_dir=str(E.DATA), factor=1, normalize=True, test_every=16)
mm = float(np.cbrt(np.linalg.det(np.linalg.inv(parser.transform)[:3, :3])))
plid = E.Parser(data_dir=str(HERE / "data/cir1_lidar"), factor=1, normalize=True, test_every=16)
mml = float(np.cbrt(np.linalg.det(np.linalg.inv(plid.transform)[:3, :3])))
ds = float((E.METHODS_EXP / "depth_scale.txt").read_text().strip()); zf = 10.0 / ds
scene = json.loads((E.VIEWER_OUT / "scene_data.json").read_text())
intr, frames = scene["intrinsics"], scene["frames"]
mask = cv2.imread(str(E.DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
R = HERE / "results"
cells = {"3dgs_l0": ("3dgs", E.REF3DGS / "results/D2_fused_und_robotmask/ckpts/ckpt_14999_rank0.pt", parser, mm),
         "3dgs_l20": ("3dgs", R / "3dgs_depth_l20/ckpts/ckpt_14999_rank0.pt", parser, mm),
         "3dgs_lidar_l5": ("3dgs", R / "3dgs_lidar_l5/ckpts/ckpt_14999_rank0.pt", plid, mml),
         "3dgs_lidar_simple_yoso": ("3dgs", R / "3dgs_lidar_simple_yoso/ckpts/ckpt_14999_rank0.pt", plid, mml),
         "2dgs_l20": ("2dgs", R / "2dgs_depth_l20/ckpts/ckpt_29999.pt", parser, mm),
         "2dgs_lidar_l5": ("2dgs", R / "2dgs_lidar_l5/ckpts/ckpt_29999.pt", plid, mml),
         "2dgs_lidar_simple_yoso": ("2dgs", R / "2dgs_lidar_simple_yoso/ckpts/ckpt_29999.pt", plid, mml),
         "2dgs_l0": ("2dgs", E.METHODS_EXP / "methods/2dgs_gsplat/results_pure_rgb/ckpts/ckpt_29999.pt", parser, mm)}
out = {}
for k, (kind, ck, p, m) in cells.items():
    if not ck.exists():
        print("missing", k, ck); continue
    _, v4, _, _ = E.run_seams_on_gsplat(kind, ck, p, m, frames, intr, zf, mask)
    out[k] = v4
    json.dump(out, open(R / "gsplat_v4_per_frame.json", "w"))
    print("done", k, flush=True)
