#!/usr/bin/env python3
"""
export_pgsr_seam.py

Runs in `gsprior` conda env to run the exact IROS 2026 paper 1D seam detector
on PGSR's native unbiased ray-plane intersection depth (`pkg["plane_depth"]`)
and merges the result into `viewer_export/method_seams.json` under key `"pgsr"`.
"""

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA_X10 = HERE / "data/cir1_fused_x10"
MODEL_DIR = HERE / "methods/pgsr/results"
PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"

sys.path.insert(0, str(HERE))
sys.path.insert(0, PGSR_ROOT)
from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from export_method_seams import FastPaperSeamDetector  # noqa: E402

PGSR_SCALE = 10.0


@torch.no_grad()
def main():
    os.environ["PGSR_SCENE_SCALE"] = str(int(PGSR_SCALE))
    scene_json = json.loads((OUT / "scene_data.json").read_text())
    intr = scene_json["intrinsics"]
    frames = scene_json["frames"]
    depth_scale = float((HERE / "depth_scale.txt").read_text())
    # plane_depth is already at x10 scale (10 * d_m); divide by depth_scale -> paper z (0.7..1.0)
    z_from_plane = 1.0 / depth_scale

    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([
        "-s", str(DATA_X10), "-m", str(MODEL_DIR),
        "--multi_view_min_dis", str(0.001 * PGSR_SCALE),
    ])
    dataset = lp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=15000, shuffle=False)
    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    cam_by_stem = {Path(c.image_name).stem: c for c in (list(scene.getTrainCameras()) + list(scene.getTestCameras()))}
    det = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])

    out = []
    for f in tqdm(frames, desc="seam:pgsr_plane"):
        cam = cam_by_stem[Path(f["file_name"]).stem]
        pkg = render(cam, gaussians, pipe, bg, return_plane=True, return_depth_normal=False)
        plane_z = pkg["plane_depth"].squeeze(0).cpu().numpy() * z_from_plane
        out.append(det.detect_from_paper_z(plane_z))

    json_path = OUT / "method_seams.json"
    data = json.loads(json_path.read_text()) if json_path.exists() else {}
    data["pgsr"] = out
    json_path.write_text(json.dumps(data, separators=(",", ":")))
    ok = [x for x in out if x is not None]
    ws = [x["w_mm"] for x in ok if x["w_mm"] > 0]
    print(f"  pgsr (ray-plane)  : {len(ok):4d}/{len(out)} ({100*len(ok)/len(out):5.1f}%) | median width={np.median(ws):.1f} mm")
    print(f"Updated {json_path} ({json_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
