"""Render rendered-depth + gated seam detections of 3DGS/2DGS/PGSR (RGB-D and RGB-D-free) for ONE held-out frame.
Output: results/qualitative/frame<idx>.npz, used by report/figures/make_qualitative.py.
Run: CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 /ist-nas/users/pratchp/conda_envs/gsplat/bin/python render_qualitative_frame.py 976
(PGSR depths are read from the saved held-out val_depths_mm; 3DGS/2DGS are rendered from their checkpoints.)"""
import json, sys
import cv2, numpy as np
from pathlib import Path
import evaluate_ablation_matrix as E  # same detector / rendering code as the tables

IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 976
HERE = E.HERE
parser = E.Parser(data_dir=str(E.DATA), factor=1, normalize=True, test_every=16)
metric_m = float(np.cbrt(np.linalg.det(np.linalg.inv(parser.transform)[:3, :3])))
parser_lid = E.Parser(data_dir=str(HERE / "data/cir1_lidar"), factor=1, normalize=True, test_every=16)  # LiDAR-supervised cells use their own normalization
metric_m_lid = float(np.cbrt(np.linalg.det(np.linalg.inv(parser_lid.transform)[:3, :3])))
depth_scale = float((E.METHODS_EXP / "depth_scale.txt").read_text().strip())
sc, zf = 1e-4 * depth_scale, 10.0 / depth_scale
scene = json.loads((E.VIEWER_OUT / "scene_data.json").read_text())
intr, frames = scene["intrinsics"], scene["frames"]
f = frames[IDX]
assert f["is_val"], "pick a held-out frame"
mask = cv2.imread(str(E.DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
def new_det():
    return E.ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480, z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20)
def seam(d_m):  # gated detector, single frame (no temporal gate)
    z = np.where(mask & (d_m > 0.0555) & (d_m < 0.0945), d_m * zf, np.nan)
    r, _ = new_det().detect_with_diag(z)
    return None if r is None else dict(err_mm=r["err_mm"], p1=r["p1"], p2=r["p2"], n=r["n"], w_px=float(r["w_mm"] * intr["fx"] / (100.0 * np.nanmedian(z))))  # band width in px (w_mm is stored in x10 cm units)
out, dets = {}, {}
u16 = cv2.imread(str(E.DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED)
d405 = u16.astype(np.float32) * sc
out["raw"] = np.where(u16 > 0, d405 * 1000, np.nan); dets["raw"] = seam(np.where(u16 > 0, d405, 0))
out["rgb"] = cv2.imread(str(E.DATA / "images" / f["file_name"])) if (E.DATA / "images" / f["file_name"]).exists() else None
cells = {"3dgs_rgbd": ("3dgs", HERE / "results/3dgs_depth_l20/ckpts/ckpt_14999_rank0.pt"),
         "2dgs_rgbd": ("2dgs", HERE / "results/2dgs_depth_l20/ckpts/ckpt_29999.pt"),
         "3dgs_free": ("3dgs", HERE / "results/3dgs_lidar_simple_yoso/ckpts/ckpt_14999_rank0.pt"),
         "2dgs_free": ("2dgs", HERE / "results/2dgs_lidar_simple_yoso/ckpts/ckpt_29999.pt")}
for k, (kind, ck) in cells.items():
    p, mm = (parser_lid, metric_m_lid) if k.endswith("free") else (parser, metric_m)
    _, _, vd, _ = E.run_seams_on_gsplat(kind, ck, p, mm, [f], intr, zf, mask)
    out[k] = vd[f["file_name"]].astype(np.float32); dets[k] = seam(out[k] / 1000.0)
stem = Path(f["file_name"]).stem
for k, m in (("pgsr_rgbd", "pgsr_official_d405_l20"), ("pgsr_free", "pgsr_lidar_simple_yoso")):
    d = np.load(HERE / "results" / m / "eval_iter_15000/val_depths_mm" / f"{stem}.npy")
    out[k] = d.astype(np.float32); dets[k] = seam(d / 1000.0)
audit = json.loads((E.TAXONOMY_EXP / "per_frame_audit.json").read_text())[IDX]["oracle"]
(HERE / "results/qualitative").mkdir(exist_ok=True)
np.savez_compressed(HERE / f"results/qualitative/frame{IDX}.npz", **{k: v for k, v in out.items() if v is not None})
json.dump({"file": f["file_name"], "dets": dets, "oracle": audit}, open(HERE / f"results/qualitative/frame{IDX}.json", "w"), indent=1)
print(f["file_name"], {k: (None if v is None else round(v["err_mm"], 1)) for k, v in dets.items()}, "oracle", audit["err_mm"])
