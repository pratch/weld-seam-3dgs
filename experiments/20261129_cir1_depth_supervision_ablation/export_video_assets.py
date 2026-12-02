"""Per-frame rendered depth (uint16, 0.01 mm) and V4 seam detections WITH endpoints (p1, p2) for the models used in the slide videos.
Same renderer/detector/gates as export_pgsr_new_eval.py.  -> results/video_assets/<cid>/depth/<stem>.png, results/video_assets/<cid>/seams_v4.json
Run (gsprior env): OMP_NUM_THREADS=2 python export_video_assets.py"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "2"
import json, sys
from argparse import ArgumentParser
from pathlib import Path
import cv2, numpy as np, torch
from tqdm import tqdm
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; TAX = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"
VE = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"; PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"
sys.path.insert(0, PGSR_ROOT); sys.path.append(str(TAX)); sys.path.append(str(HERE))
from arguments import ModelParams, PipelineParams
from gaussian_renderer import GaussianModel, render
from scene import Scene
from scene.app_model import AppModel
from analyze_failures import ConfigurableSeamDetector
from export_pgsr_new_eval import apply_v4_temporal_gate
JOBS = [("pgsr_lidar_simple_yoso", HERE / "data/cir1_lidar_x10"), ("pgsr_official_d405_l20", METH / "data/cir1_fused_x10")]
@torch.no_grad()
def run(cid, src, frames, intr, z_from_m, mask):
    S = 10.0; os.environ["PGSR_SCENE_SCALE"] = "10"; md = HERE / "results" / cid
    ps = ArgumentParser(); lp = ModelParams(ps); pp = PipelineParams(ps)
    a = ps.parse_args(["-s", str(src), "-m", str(md), "--data_device", "cpu", "--multi_view_min_dis", str(0.001 * S)])
    ds, pipe = lp.extract(a), pp.extract(a)
    g = GaussianModel(ds.sh_degree); sc = Scene(ds, g, load_iteration=15000, shuffle=False)
    am = AppModel(); w = md / "app_model/iteration_15000/app.pth"
    if w.exists(): am.load_state_dict(torch.load(str(w)))
    am.eval().cuda(); bg = torch.zeros(3, device="cuda")
    cams = {Path(c.image_name).stem: c for c in list(sc.getTrainCameras()) + list(sc.getTestCameras())}
    out = HERE / "results/video_assets" / cid; (out / "depth").mkdir(parents=True, exist_ok=True)
    det = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480, z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20)
    outs = []
    for f in tqdm(frames, desc=cid):
        stem = Path(f["file_name"]).stem
        pkg = render(cams[stem], g, pipe, bg, app_model=am, return_plane=True, return_depth_normal=False)
        d_m = pkg["plane_depth"].squeeze(0).cpu().numpy() / S
        cv2.imwrite(str(out / "depth" / f"{stem}.png"), np.clip(d_m * 1e5, 0, 65535).astype(np.uint16))
        z = np.where(mask & (d_m > 0.0555) & (d_m < 0.0945), d_m * z_from_m, np.nan)
        r, _ = det.detect_with_diag(z); outs.append(r)
    outs = apply_v4_temporal_gate(outs, [f["timestamp"] for f in frames])
    (out / "seams_v4.json").write_text(json.dumps(outs))
    del g, sc, am; torch.cuda.empty_cache()
if __name__ == "__main__":
    sj = json.loads((VE / "scene_data.json").read_text()); intr, frames = sj["intrinsics"], sj["frames"]
    z_from_m = 10.0 / float((METH / "depth_scale.txt").read_text().strip())
    mask = cv2.imread(str(METH / "data/cir1_fused/mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
    for cid, src in JOBS: run(cid, src, frames, intr, z_from_m, mask)
