#!/usr/bin/env python3
"""
render_pgsr_l0_sequence.py

Exports all 1,016 RGB frames + FastPaperSeamDetector (V0) seam detections for
`pgsr_l0` (`results/pgsr_no_depth`, 128k Gaussians) inside the `gsprior` conda env
using `--data_device cpu` (< 120 MB VRAM).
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
VIEWER_OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA_X10 = METHODS_EXP / "data/cir1_fused_x10"
MODEL_DIR = HERE / "results/pgsr_no_depth"
PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"

sys.path.insert(0, PGSR_ROOT)

from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.app_model import AppModel  # noqa: E402

sys.path.append(str(METHODS_EXP))
from export_method_seams import FastPaperSeamDetector  # noqa: E402


@torch.no_grad()
def main():
    PGSR_SCALE = 10.0
    os.environ["PGSR_SCENE_SCALE"] = str(int(PGSR_SCALE))
    iteration = 15000

    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = scene_json["intrinsics"], scene_json["frames"]
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text().strip())
    z_from_m = 10.0 / depth_scale

    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([
        "-s", str(DATA_X10),
        "-m", str(MODEL_DIR),
        "--data_device", "cpu",
        "--multi_view_min_dis", str(0.001 * PGSR_SCALE),
    ])
    dataset = lp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    app_model = AppModel()
    app_w = MODEL_DIR / "app_model" / f"iteration_{iteration}" / "app.pth"
    if app_w.exists():
        app_model.load_state_dict(torch.load(str(app_w)))
    app_model.eval().cuda()

    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    all_cams = list(scene.getTrainCameras()) + list(scene.getTestCameras())
    cam_by_stem = {Path(c.image_name).stem: c for c in all_cams}

    rgb_out = HERE / "results/full_renders/pgsr_l0"
    rgb_out.mkdir(parents=True, exist_ok=True)

    det = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    seams = []

    for f in tqdm(frames, desc="pgsr_l0_rgb+seam"):
        stem = Path(f["file_name"]).stem
        cam = cam_by_stem[stem]
        pkg = render(cam, gaussians, pipe, bg, app_model=app_model, return_plane=True, return_depth_normal=False)
        rgb = (pkg["render"].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        cv2.imwrite(str(rgb_out / f"{stem}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

        d_m = pkg["plane_depth"].squeeze(0).cpu().numpy() / PGSR_SCALE
        z_paper = np.where(d_m > 0.005, d_m * z_from_m, np.nan)
        seams.append(det.detect_from_paper_z(z_paper))

    (HERE / "results/pgsr_l0_full_seams.json").write_text(json.dumps(seams))
    n_det = sum(x is not None for x in seams)
    print(f"Done! Saved {len(frames)} RGB frames to {rgb_out} | detected={n_det}/{len(frames)}")


if __name__ == "__main__":
    main()
