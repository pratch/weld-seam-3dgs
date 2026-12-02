#!/usr/bin/env python3
"""Export trained SunFaded checkpoint into a .splat file for the Three.js 3D Visualizer.

Converts Gaussians from gsplat normalized training frame back to metric FAST-LIO2 world frame.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
if f"{GSPLAT_ROOT}/examples" not in sys.path:
    sys.path.insert(0, f"{GSPLAT_ROOT}/examples")

from datasets.colmap import Parser

SH_C0 = 0.28209479177387814

def rotmat2qvec(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])

def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw
    ], -1)

def export_checkpoint_to_splat(ckpt_path: str, data_dir: str, out_splat_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    splats = ckpt["splats"]
    print(f"Loaded checkpoint from {ckpt_path} (step {ckpt.get('step', 'unknown')})")

    # Get un-normalization transform from dataset parser
    parser = Parser(data_dir=data_dir, factor=1, normalize=True)
    T = parser.transform
    T_inv = np.linalg.inv(T)
    s = np.cbrt(np.linalg.det(T_inv[:3, :3]))
    R = T_inv[:3, :3] / s
    q_R = rotmat2qvec(R)

    means = splats["means"].numpy()
    scales = np.exp(splats["scales"].numpy()) * s
    quats = splats["quats"].numpy()
    quats = quats / np.linalg.norm(quats, axis=-1, keepdims=True)
    # Apply rotation
    quats = quat_mul(q_R[None], quats)

    means = means @ T_inv[:3, :3].T + T_inv[:3, 3]

    opacities = 1.0 / (1.0 + np.exp(-splats["opacities"].numpy()))
    sh0 = splats["sh0"].squeeze(1).numpy()
    rgb = np.clip(0.5 + SH_C0 * sh0, 0.0, 1.0)

    # Sort splats by projected importance (largest first)
    order = np.argsort(-scales.prod(axis=-1) * opacities)
    
    out = np.zeros(len(order), dtype=[
        ('pos', '<f4', 3),
        ('scale', '<f4', 3),
        ('rgba', 'u1', 4),
        ('rot', 'u1', 4)
    ])
    out['pos'] = means[order]
    out['scale'] = scales[order]
    out['rgba'] = np.clip(np.concatenate([rgb, opacities[:, None]], axis=-1)[order] * 255, 0, 255)
    out['rot'] = np.clip(quats[order] * 128 + 128, 0, 255)

    Path(out_splat_path).parent.mkdir(parents=True, exist_ok=True)
    out.tofile(out_splat_path)
    print(f"Exported {len(out)} splats to {out_splat_path} (metric scale s={s:.4f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to ckpt_14999_rank0.pt")
    parser.add_argument("--data_dir", type=str, default="experiments/20261122_sunfaded_activelight/data_forward")
    parser.add_argument("--out", type=str, default="visualizer/sunfaded.splat")
    args = parser.parse_args()

    export_checkpoint_to_splat(args.ckpt, args.data_dir, args.out)
