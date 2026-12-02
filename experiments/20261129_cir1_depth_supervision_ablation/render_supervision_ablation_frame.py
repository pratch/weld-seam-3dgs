"""Rendered depth + gated seam detection for ONE held-out frame, all 12 cells: {3DGS,2DGS,PGSR} x {none, LiDAR, LiDAR+normal, RGB-D}.
Output: results/qualitative/sup_frame<idx>.npz/.json. Run: CUDA_VISIBLE_DEVICES=2 python render_supervision_ablation_frame.py 160"""
import json, sys
import cv2, numpy as np
from pathlib import Path
import evaluate_ablation_matrix as E
IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 160
HERE = E.HERE; R = HERE / "results"
parser = E.Parser(data_dir=str(E.DATA), factor=1, normalize=True, test_every=16)
mm = float(np.cbrt(np.linalg.det(np.linalg.inv(parser.transform)[:3, :3])))
plid = E.Parser(data_dir=str(HERE / "data/cir1_lidar"), factor=1, normalize=True, test_every=16)
mml = float(np.cbrt(np.linalg.det(np.linalg.inv(plid.transform)[:3, :3])))
ds = float((E.METHODS_EXP / "depth_scale.txt").read_text().strip()); zf = 10.0 / ds
scene = json.loads((E.VIEWER_OUT / "scene_data.json").read_text()); intr, frames = scene["intrinsics"], scene["frames"]
f = frames[IDX]; assert f["is_val"]
mask = cv2.imread(str(E.DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
def new_det():
    return E.ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480, z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20)
def seam(d_m):
    z = np.where(mask & (d_m > 0.0555) & (d_m < 0.0945), d_m * zf, np.nan)
    r, _ = new_det().detect_with_diag(z)
    return None if r is None else dict(err_mm=r["err_mm"], p1=r["p1"], p2=r["p2"], n=r["n"], w_px=float(r["w_mm"] * intr["fx"] / (100.0 * np.nanmedian(z))))
gs = {  # key: (kind, ckpt, parser, metric)
 "3dgs_none": ("3dgs", E.REF3DGS / "results/D2_fused_und_robotmask/ckpts/ckpt_14999_rank0.pt", parser, mm),
 "2dgs_none": ("2dgs", E.METHODS_EXP / "methods/2dgs_gsplat/results_pure_rgb/ckpts/ckpt_29999.pt", parser, mm),
 "3dgs_lidar": ("3dgs", R / "3dgs_lidar_l5/ckpts/ckpt_14999_rank0.pt", plid, mml),
 "2dgs_lidar": ("2dgs", R / "2dgs_lidar_l5/ckpts/ckpt_29999.pt", plid, mml),
 "3dgs_free": ("3dgs", R / "3dgs_lidar_simple_yoso/ckpts/ckpt_14999_rank0.pt", plid, mml),
 "2dgs_free": ("2dgs", R / "2dgs_lidar_simple_yoso/ckpts/ckpt_29999.pt", plid, mml),
 "3dgs_rgbd": ("3dgs", R / "3dgs_depth_l20/ckpts/ckpt_14999_rank0.pt", parser, mm),
 "2dgs_rgbd": ("2dgs", R / "2dgs_depth_l20/ckpts/ckpt_29999.pt", parser, mm)}
out, dets = {}, {}
for k, (kind, ck, p, m) in gs.items():
    _, _, vd, _ = E.run_seams_on_gsplat(kind, ck, p, m, [f], intr, zf, mask)
    out[k] = vd[f["file_name"]].astype(np.float32); dets[k] = seam(out[k] / 1000.0)
stem = Path(f["file_name"]).stem
for k, m in (("pgsr_none", "pgsr_official_no_depth"), ("pgsr_lidar", "pgsr_official_lidar_l5"), ("pgsr_free", "pgsr_lidar_simple_yoso"), ("pgsr_rgbd", "pgsr_official_d405_l20")):
    d = np.load(R / m / "eval_iter_15000/val_depths_mm" / f"{stem}.npy").astype(np.float32); out[k] = d; dets[k] = seam(d / 1000.0)
audit = json.loads((E.TAXONOMY_EXP / "per_frame_audit.json").read_text())[IDX]["oracle"]
np.savez_compressed(R / f"qualitative/sup_frame{IDX}.npz", **out)
json.dump({"file": f["file_name"], "dets": dets, "oracle": audit}, open(R / f"qualitative/sup_frame{IDX}.json", "w"), indent=1)
print({k: (None if v is None else round(abs(v["err_mm"] - audit["err_mm"]), 1)) for k, v in dets.items()})
