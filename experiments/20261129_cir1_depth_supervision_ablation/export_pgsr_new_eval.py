#!/usr/bin/env python3
"""
export_pgsr_new_eval.py

Runs in `gsprior` conda env (`--data_device cpu`) to export:
  1. Held-out 64 novel-view RGB PNGs + float32 metric `plane_depth / 10` (m)
  2. Full 1,016-frame V0 and V4 weld seam detections (plus FastPaperSeamDetector 2D overlays)
for:
  - `pgsr_official_no_depth` (`results/pgsr_official_no_depth`, source `cir1_fused_x10`)
  - `pgsr_official_lidar_l5` (`results/pgsr_official_lidar_l5`, source `cir1_lidar_x10`)
"""

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
TAXONOMY_EXP = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"
VIEWER_OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"

sys.path.insert(0, PGSR_ROOT)
from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.app_model import AppModel  # noqa: E402

sys.path.append(str(TAXONOMY_EXP))
sys.path.append(str(METHODS_EXP))
from analyze_failures import ConfigurableSeamDetector  # noqa: E402
from export_method_seams import FastPaperSeamDetector  # noqa: E402


def apply_v4_temporal_gate(outs, timestamps):
    filtered = []
    for idx_f, item in enumerate(outs):
        if item is None:
            filtered.append(None)
            continue
        nbrs = [
            outs[j]["err_mm"]
            for j in range(max(0, idx_f - 3), min(len(outs), idx_f + 4))
            if j != idx_f and outs[j] is not None and abs(timestamps[j] - timestamps[idx_f]) < 0.65
        ]
        if len(nbrs) >= 2 and abs(item["err_mm"] - float(np.median(nbrs))) > 12.0 and item["n"] < 65:
            filtered.append(None)
        else:
            filtered.append(item)
    return filtered


@torch.no_grad()
def eval_one(cid: str, src_dir: Path, model_dir: Path, frames: list, intr: dict, z_from_m: float, robot_mask: np.ndarray):
    PGSR_SCALE = 10.0
    iteration = 15000

    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([
        "-s", str(src_dir),
        "-m", str(model_dir),
        "--data_device", "cpu",
        "--multi_view_min_dis", str(0.001 * PGSR_SCALE),
    ])
    dataset = lp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    n_pts = int(len(gaussians.get_xyz))

    app_model = AppModel()
    app_w = model_dir / "app_model" / f"iteration_{iteration}" / "app.pth"
    if app_w.exists():
        app_model.load_state_dict(torch.load(str(app_w)))
    app_model.eval().cuda()

    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    all_cams = list(scene.getTrainCameras()) + list(scene.getTestCameras())
    cam_by_stem = {Path(c.image_name).stem: c for c in all_cams}

    eval_dir = model_dir / f"eval_iter_{iteration}"
    renders_dir = eval_dir / "renders"
    depths_npy_dir = eval_dir / "val_depths_mm"
    full_rgb_dir = HERE / "results/full_renders" / cid
    for d in (renders_dir, depths_npy_dir, full_rgb_dir):
        d.mkdir(parents=True, exist_ok=True)

    det_v0 = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480)
    det_v4 = ConfigurableSeamDetector(
        intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480,
        z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20,
    )
    det_paper = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480)

    v0_outs, v4_outs, paper_outs = [], [], []
    for idx, f in enumerate(tqdm(frames, desc=f"eval:{cid}")):
        fn = f["file_name"]
        stem = Path(fn).stem
        cam = cam_by_stem[stem]
        pkg = render(cam, gaussians, pipe, bg, app_model=app_model, return_plane=True, return_depth_normal=False)

        rgb = (pkg["render"].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(full_rgb_dir / f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])

        d_m = pkg["plane_depth"].squeeze(0).cpu().numpy() / PGSR_SCALE
        if bool(f.get("is_val", idx % 16 == 0)):
            cv2.imwrite(str(renders_dir / fn), bgr)
            np.save(str(depths_npy_dir / f"{stem}.npy"), (d_m * 1000.0).astype(np.float32))

        z_raw = np.where(d_m > 0.005, d_m * z_from_m, np.nan)
        z_v4 = np.where(robot_mask & (d_m > 0.0555) & (d_m < 0.0945), d_m * z_from_m, np.nan)
        r0, _ = det_v0.detect_with_diag(z_raw)
        r4, _ = det_v4.detect_with_diag(z_v4)
        v0_outs.append({"err_mm": r0["err_mm"], "w_mm": r0["w_mm"], "n": r0["n"]} if r0 else None)
        v4_outs.append({"err_mm": r4["err_mm"], "w_mm": r4["w_mm"], "n": r4["n"]} if r4 else None)
        paper_outs.append(det_paper.detect_from_paper_z(z_raw))

    v4_outs = apply_v4_temporal_gate(v4_outs, [f["timestamp"] for f in frames])
    del gaussians, scene, app_model
    torch.cuda.empty_cache()
    return {"num_primitives": n_pts, "v0": v0_outs, "v4": v4_outs, "paper": paper_outs}


def main():
    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = scene_json["intrinsics"], scene_json["frames"]
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text().strip())
    z_from_m = 10.0 / depth_scale
    robot_mask = cv2.imread(str(METHODS_EXP / "data/cir1_fused/mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128

    jobs = [
        ("pgsr_official_no_depth", METHODS_EXP / "data/cir1_fused_x10", HERE / "results/pgsr_official_no_depth"),
        ("pgsr_official_lidar_l5", HERE / "data/cir1_lidar_x10", HERE / "results/pgsr_official_lidar_l5"),
        ("pgsr_lidar_i1_glare", HERE / "data/cir1_lidar_x10", HERE / "results/pgsr_lidar_i1_glare"),
        ("pgsr_lidar_i2_mono", HERE / "data/cir1_lidar_x10", HERE / "results/pgsr_lidar_i2_mono"),
        ("pgsr_lidar_i3_nfps", HERE / "data/cir1_lidar_x10", HERE / "results/pgsr_lidar_i3_nfps"),
        ("pgsr_lidar_i123_all", HERE / "data/cir1_lidar_x10", HERE / "results/pgsr_lidar_i123_all"),
        ("pgsr_lidar_simple_yoso", HERE / "data/cir1_lidar_x10", HERE / "results/pgsr_lidar_simple_yoso"),
        ("pgsr_lidar_simple_stablenormal", HERE / "data/cir1_lidar_x10", HERE / "results/pgsr_lidar_simple_stablenormal"),
        ("pgsr_official_d405_l20", METHODS_EXP / "data/cir1_fused_x10", HERE / "results/pgsr_official_d405_l20"),
    ]
    out_path = HERE / "results/pgsr_official_and_lidar_eval.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for cid, sdir, mdir in jobs:
        if cid in out:
            print(f"[skip cached] {cid}")
            continue
        if (mdir / "point_cloud/iteration_15000/point_cloud.ply").exists():
            out[cid] = eval_one(cid, sdir, mdir, frames, intr, z_from_m, robot_mask)
            out_path.write_text(json.dumps(out))

    (HERE / "results/pgsr_official_and_lidar_eval.json").write_text(json.dumps(out))
    print("Saved results/pgsr_official_and_lidar_eval.json")


if __name__ == "__main__":
    main()
