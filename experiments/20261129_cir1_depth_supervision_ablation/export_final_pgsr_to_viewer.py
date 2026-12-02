#!/usr/bin/env python3
"""
export_final_pgsr_to_viewer.py

Exports the final RGB-D-free method (official PGSR + Livox LiDAR depth + YOSO normal prior,
`results/pgsr_lidar_simple_yoso`) to the web visualizer (visualizer/cir1 -> viewer_export):
  - pgsr_lidar_yoso.splat      (top 350k surfels, ÷10 to metric)
  - renders_pgsr_lidar_yoso/   (RGB w/ AppModel, all 1,016 frames)
  - depth_pgsr_lidar_yoso/     (ray-plane depth, Turbo 55-95 mm)
Run in the `gsprior` conda env, e.g. CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 python3 export_final_pgsr_to_viewer.py
"""
import os, sys
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import torch
from plyfile import PlyData
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA_X10 = HERE / "data/cir1_lidar_x10"
MODEL_DIR = HERE / "results/pgsr_lidar_simple_yoso"
PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"
TAG = "pgsr_lidar_yoso"
PGSR_SCALE = 10.0
D_MIN_MM, D_MAX_MM = 55.0, 95.0
SH_C0 = 0.28209479177387814
MAX_SPLATS = 350000

sys.path.insert(0, PGSR_ROOT)
from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.app_model import AppModel  # noqa: E402


def write_splat():
    ply = PlyData.read(str(MODEL_DIR / "point_cloud/iteration_15000/point_cloud.ply"))["vertex"]
    mu = np.stack([ply["x"], ply["y"], ply["z"]], -1).astype(np.float32) / PGSR_SCALE
    scales = np.exp(np.stack([ply[f"scale_{i}"] for i in range(3)], -1).astype(np.float32)) / PGSR_SCALE
    q = np.stack([ply[f"rot_{i}"] for i in range(4)], -1).astype(np.float32)
    alpha = 1.0 / (1.0 + np.exp(-np.asarray(ply["opacity"], dtype=np.float32)))
    rgb = 0.5 + SH_C0 * np.stack([ply[f"f_dc_{i}"] for i in range(3)], -1).astype(np.float32)
    s = np.sort(scales, 1)
    order = np.argsort(-(s[:, 1] * s[:, 2] * alpha))[:MAX_SPLATS]
    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-8, None)
    out = np.zeros(len(order), dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    out["pos"], out["scale"] = mu[order], scales[order]
    out["rgba"] = np.clip(np.concatenate([rgb, alpha[:, None]], 1)[order] * 255, 0, 255).astype(np.uint8)
    out["rot"] = np.clip(q[order] * 128 + 128, 0, 255).astype(np.uint8)
    out.tofile(OUT / f"{TAG}.splat")
    print(f"Wrote {TAG}.splat: {len(out)} splats of {len(mu)}")


def colorize(d_mm):
    valid = np.isfinite(d_mm) & (d_mm > 5.0)
    norm = np.clip((np.nan_to_num(d_mm) - D_MIN_MM) / (D_MAX_MM - D_MIN_MM), 0, 1)
    bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~valid] = (24, 16, 12)
    return bgr


@torch.no_grad()
def main():
    os.environ["PGSR_SCENE_SCALE"] = str(int(PGSR_SCALE))
    write_splat()
    parser = ArgumentParser()
    lp, pp = ModelParams(parser), PipelineParams(parser)
    args = parser.parse_args(["-s", str(DATA_X10), "-m", str(MODEL_DIR),
                              "--multi_view_min_dis", str(0.001 * PGSR_SCALE), "--data_device", "cpu"])
    dataset, pipe = lp.extract(args), pp.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=15000, shuffle=False)
    app = AppModel()
    app.load_state_dict(torch.load(str(MODEL_DIR / "app_model/iteration_15000/app.pth")))
    app.eval().cuda()
    bg = torch.zeros(3, device="cuda")
    cams = list(scene.getTrainCameras()) + list(scene.getTestCameras())
    rgb_out, dep_out = OUT / f"renders_{TAG}", OUT / f"depth_{TAG}"
    rgb_out.mkdir(exist_ok=True); dep_out.mkdir(exist_ok=True)
    for cam in tqdm(cams, desc=TAG):
        pkg = render(cam, gaussians, pipe, bg, app_model=app, return_plane=True, return_depth_normal=True)
        rgb = (pkg["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        d = pkg["plane_depth"].squeeze(0).cpu().numpy() * (1000.0 / PGSR_SCALE)
        fn = f"{Path(cam.image_name).stem}.jpg"
        cv2.imwrite(str(rgb_out / fn), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(dep_out / fn), colorize(d), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Exported {len(cams)} frames")


if __name__ == "__main__":
    main()
