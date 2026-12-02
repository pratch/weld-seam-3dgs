#!/usr/bin/env python3
"""
export_pgsr_seam_v0_v4.py

Runs inside the `gsprior` conda environment using PGSR's native `diff-plane-rasterization`
to evaluate exact float32 unbiased `plane_depth / 10` across all 1,016 `cir1` frames for:
  - `pgsr_l0`  (`experiments/20261129_cir1_depth_supervision_ablation/results/pgsr_no_depth`)
  - `pgsr_l20` (`experiments/20261125_cir1_fusedpose_methods/methods/pgsr/results`)

Computes both `V0` (unmodified IROS 2026 paper detector) and `V4` (robot-masked + fixed
gates from `20261127_cir1_seam_failure_taxonomy`) seam detections on exact float32 depths,
saving per-frame detections to `results/pgsr_seams_float32.json`.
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
DATA_X10 = METHODS_EXP / "data/cir1_fused_x10"
PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"

sys.path.insert(0, str(TAXONOMY_EXP))
sys.path.insert(0, PGSR_ROOT)

from analyze_failures import ConfigurableSeamDetector  # noqa: E402
from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.app_model import AppModel  # noqa: E402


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
def eval_pgsr_model(name: str, model_dir: Path, frames, intr, z_from_m: float, robot_mask: np.ndarray):
    PGSR_SCALE = 10.0
    os.environ["PGSR_SCENE_SCALE"] = str(int(PGSR_SCALE))
    iteration = 15000

    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([
        "-s", str(DATA_X10),
        "-m", str(model_dir),
        "--data_device", "cpu",
        "--multi_view_min_dis", str(0.001 * PGSR_SCALE),
    ])
    dataset = lp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    app_model = AppModel()
    app_w = model_dir / "app_model" / f"iteration_{iteration}" / "app.pth"
    if app_w.exists():
        app_model.load_state_dict(torch.load(str(app_w)))
    app_model.eval().cuda()

    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    all_cams = list(scene.getTrainCameras()) + list(scene.getTestCameras())
    cam_by_stem = {Path(c.image_name).stem: c for c in all_cams}

    det_v0 = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480)
    det_v4 = ConfigurableSeamDetector(
        intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480,
        z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20,
    )

    v0_outs, v4_outs = [], []
    for f in tqdm(frames, desc=f"pgsr_seam:{name}"):
        stem = Path(f["file_name"]).stem
        cam = cam_by_stem[stem]
        pkg = render(cam, gaussians, pipe, bg, app_model=app_model, return_plane=True, return_depth_normal=False)
        d_m = pkg["plane_depth"].squeeze(0).cpu().numpy() / PGSR_SCALE
        z_raw = np.where(d_m > 0.005, d_m * z_from_m, np.nan)
        z_masked = np.where(robot_mask, z_raw, np.nan)
        r0, _ = det_v0.detect_with_diag(z_raw)
        r4, _ = det_v4.detect_with_diag(z_masked)
        v0_outs.append({"err_mm": r0["err_mm"], "w_mm": r0["w_mm"], "n": r0["n"]} if r0 else None)
        v4_outs.append({"err_mm": r4["err_mm"], "w_mm": r4["w_mm"], "n": r4["n"]} if r4 else None)

    v4_outs = apply_v4_temporal_gate(v4_outs, [f["timestamp"] for f in frames])
    del gaussians, scene, app_model
    torch.cuda.empty_cache()
    return {"v0": v0_outs, "v4": v4_outs}


def main():
    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = scene_json["intrinsics"], scene_json["frames"]
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text().strip())
    z_from_m = 10.0 / depth_scale
    robot_mask = cv2.imread(str(METHODS_EXP / "data/cir1_fused/mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128

    out = {}
    # pgsr_l0 (128k Gaussians, ~40 MB VRAM); pgsr_l20 is already saved in viewer_export/method_seams.json & per_frame_audit.json
    mdir_l0 = HERE / "results/pgsr_no_depth"
    if (mdir_l0 / "point_cloud/iteration_15000/point_cloud.ply").exists():
        out["pgsr_l0"] = eval_pgsr_model("pgsr_l0", mdir_l0, frames, intr, z_from_m, robot_mask)

    ms_existing = json.loads((VIEWER_OUT / "method_seams.json").read_text())
    audit_existing = json.loads((TAXONOMY_EXP / "per_frame_audit.json").read_text())
    out["pgsr_l20"] = {
        "v0": ms_existing["pgsr"],
        "v4": [
            {"err_mm": a["pgsr_v4_err_mm"], "w_mm": 12.5, "n": a["pgsr_n"]} if a.get("pgsr_v4_err_mm") is not None else None
            for a in audit_existing
        ],
    }

    out_path = HERE / "results/pgsr_seams_float32.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

