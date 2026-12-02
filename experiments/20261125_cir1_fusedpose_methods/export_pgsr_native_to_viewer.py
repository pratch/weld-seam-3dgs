#!/usr/bin/env python3
"""
export_pgsr_native_to_viewer.py

Runs inside the `gsprior` conda env using PGSR's native `diff-plane-rasterization`
to export all 1,016 cir1 frames into viewer_export/ (symlinked as visualizer/cir1):
  - renders_pgsr/  (RGB with trained AppModel)
  - depth_pgsr/    (unbiased ray-plane intersection depth `pkg["plane_depth"] / 10`,
                    colorized with Turbo colormap on fixed 55–95 mm metric range)
"""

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
OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA_X10 = HERE / "data/cir1_fused_x10"
MODEL_DIR = HERE / "methods/pgsr/results"
PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"

sys.path.insert(0, PGSR_ROOT)
from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.app_model import AppModel  # noqa: E402

PGSR_SCALE = 10.0
D_MIN_MM = 55.0
D_MAX_MM = 95.0
INVALID_BGR = np.array([24, 16, 12], dtype=np.uint8)


def colorize_depth_mm(d_mm: np.ndarray) -> np.ndarray:
    valid = np.isfinite(d_mm) & (d_mm > 5.0)
    norm = np.clip((np.nan_to_num(d_mm, nan=0.0) - D_MIN_MM) / (D_MAX_MM - D_MIN_MM), 0.0, 1.0)
    bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~valid] = INVALID_BGR
    return bgr


@torch.no_grad()
def main():
    os.environ["PGSR_SCENE_SCALE"] = str(int(PGSR_SCALE))
    iteration = 15000

    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([
        "-s", str(DATA_X10),
        "-m", str(MODEL_DIR),
        "--multi_view_min_dis", str(0.001 * PGSR_SCALE),
    ])
    dataset = lp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    app_model = AppModel()
    app_weights = MODEL_DIR / "app_model" / f"iteration_{iteration}" / "app.pth"
    if app_weights.exists():
        app_model.load_state_dict(torch.load(str(app_weights)))
        print(f"Loaded PGSR AppModel from {app_weights}")
    app_model.eval().cuda()

    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    all_cams = list(scene.getTrainCameras()) + list(scene.getTestCameras())
    print(f"Exporting {len(all_cams)} PGSR views (native diff-plane-rasterization plane_depth + AppModel)...")

    rgb_out = OUT / "renders_pgsr"
    dep_out = OUT / "depth_pgsr"
    rgb_out.mkdir(parents=True, exist_ok=True)
    dep_out.mkdir(parents=True, exist_ok=True)

    med_depths = []
    for cam in tqdm(all_cams, desc="pgsr_native"):
        pkg = render(cam, gaussians, pipe, bg, app_model=app_model, return_plane=True, return_depth_normal=True)
        rgb = (pkg["render"].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        plane_depth_mm = pkg["plane_depth"].squeeze(0).cpu().numpy() * (1000.0 / PGSR_SCALE)
        med_depths.append(float(np.median(plane_depth_mm[plane_depth_mm > 5.0])) if np.any(plane_depth_mm > 5.0) else 0.0)

        stem = Path(cam.image_name).stem
        fname = f"{stem}.jpg"
        cv2.imwrite(str(rgb_out / fname), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(dep_out / fname), colorize_depth_mm(plane_depth_mm), [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"Done! Median PGSR ray-plane depth across frames: {np.median(med_depths):.2f} mm")


if __name__ == "__main__":
    main()
