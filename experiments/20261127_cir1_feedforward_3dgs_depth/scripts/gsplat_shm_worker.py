#!/usr/bin/env python3
"""
gsplat_shm_worker.py — Persistent GPU rasterization worker running in `/ist-nas/users/pratchp/conda_envs/gsplat/bin/python`.
Avoids CUDA 12.8 vs 11.8 JIT extension conflicts by using the pre-compiled `gsplat` kernels over `/dev/shm` IPC.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gsplat.rendering import rasterization, rasterization_2dgs


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(min=0.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * torch.pow(x.clamp(min=1e-8), 1.0 / 2.4) - 0.055).clamp(0.0, 1.0)


@torch.no_grad()
def main():
    device = torch.device("cuda")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        req = json.loads(line)
        shm_in = Path(req["shm_in"])
        shm_out = Path(req["shm_out"])
        mode = req["mode"]
        W, H = int(req["W"]), int(req["H"])

        data = np.load(str(shm_in))
        means = torch.from_numpy(data["means"]).to(device)
        quats = torch.from_numpy(data["quats"]).to(device)
        scales = torch.from_numpy(data["scales"]).to(device)
        opacs = torch.from_numpy(data["opacs"]).to(device)
        colors = torch.from_numpy(data["colors"]).to(device)
        c2w_tgt = torch.from_numpy(data["c2w_tgt"]).to(device)
        K_t = torch.from_numpy(data["K"]).to(device)
        viewmat = torch.linalg.inv(c2w_tgt)[None]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if mode == "3dgs_linear":
            rc, ra, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opacs, colors=colors,
                viewmats=viewmat, Ks=K_t[None], width=W, height=H,
                render_mode="RGB+D", near_plane=0.005, far_plane=20.0, packed=False,
            )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            rgb_srgb = linear_to_srgb(rc[0, ..., :3])
            alpha = ra[0, ..., 0]
            depth = rc[0, ..., 3] / alpha.clamp(min=1e-8)
            rgb_np = (rgb_srgb.cpu().numpy() * 255.0).astype(np.uint8)
            depth_np = depth.cpu().numpy()
            depth_np[alpha.cpu().numpy() < 0.1] = 0.0
        elif mode == "2dgs_sh0":
            res = rasterization_2dgs(
                means=means, quats=quats, scales=scales, opacities=opacs, colors=colors,
                viewmats=viewmat, Ks=K_t[None], width=W, height=H,
                sh_degree=0, render_mode="RGB+ED", distloss=False,
                near_plane=0.005, far_plane=5.0,
            )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            rc = res[0][0]
            ra = res[1][0, ..., 0]
            rgb_np = (rc[..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            depth_np = rc[..., 3].cpu().numpy()
            depth_np[ra.cpu().numpy() < 0.2] = 0.0
        else:
            raise ValueError(f"Unknown mode {mode}")

        np.savez(str(shm_out), rgb=rgb_np, depth=depth_np.astype(np.float32))
        sys.stdout.write(json.dumps({"render_time_s": dt}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
