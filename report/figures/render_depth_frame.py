"""Render the float 2DGS-MCMC expected depth (mm) for one cir1 frame -> rendered_depth_<idx>.npy.

Mirrors experiments/20261125_cir1_fusedpose_methods/export_method_seams.py::run_2dgs_method
(same checkpoint, RGB+ED channel 3, metric meters) so the map matches the one the seam was detected on.
Usage: CUDA_VISIBLE_DEVICES=1 python render_depth_frame.py 208
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
sys.path.insert(0, GSPLAT_ROOT)

import numpy as np
import torch
from gsplat.rendering import rasterization_2dgs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"

idx = int(sys.argv[1])
device = "cuda:0"
scene = json.loads((OUT / "scene_data.json").read_text())
intr = scene["intrinsics"]
f = scene["frames"][idx]
K = torch.tensor([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=torch.float32, device=device)[None]

s = torch.load(EXP / "methods/2dgs_mcmc/results/ckpts/chkpnt15000.pt", map_location=device)["splats"]
colors = torch.cat([s["sh0"], s["shN"]], 1)
sh = int(np.sqrt(colors.shape[1]) - 1)
means, quats, scales, opac = s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
c2w = torch.tensor(f["c2w"], dtype=torch.float32, device=device)[None]
with torch.no_grad():
    res = rasterization_2dgs(means, quats, scales, opac, colors, torch.linalg.inv(c2w), K, 640, 480,
                             sh_degree=sh, render_mode="RGB+ED", near_plane=0.01, far_plane=10.0)
d_mm = res[0][0, ..., 3].cpu().numpy() * 1000.0
np.save(HERE / f"rendered_depth_{idx}.npy", d_mm.astype(np.float32))
print(idx, f["file_name"], "depth mm  min/med/max", float(d_mm.min()), float(np.median(d_mm)), float(d_mm.max()))
