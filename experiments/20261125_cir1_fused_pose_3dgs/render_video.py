#!/usr/bin/env python3
"""
render_video.py — continuous cir1 inspection videos over all 1,016 frames (trajectory order).

  videos/cir1_gt_vs_D_fused.mp4            [GT (undistorted) | D: fused poses + undistorted]
  videos/cir1_gt_vs_orig_vs_fused.mp4      [GT | A: original poses | D: fused poses + undistorted]

Each checkpoint is rendered with its own gsplat Parser (normalize=True, as in training).
Frames held out from training (index % 16 == 0) carry a red HELD-OUT badge.
Usage: python render_video.py [--fps 15] [--device cuda:0]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import tqdm

HERE = Path(__file__).resolve().parent
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser  # noqa: E402
from gsplat.rendering import rasterization  # noqa: E402

TEST_EVERY = 16


class Model:
    def __init__(self, cond, device):
        self.parser = Parser(data_dir=str(HERE / "data" / cond), factor=1, normalize=True, test_every=TEST_EVERY)
        ck = torch.load(HERE / "results" / cond / "ckpts" / "ckpt_14999_rank0.pt", map_location=device)
        s = {k: v.to(device) for k, v in ck["splats"].items()}
        self.means, self.quats = s["means"], s["quats"]
        self.scales, self.opac = torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
        self.colors = torch.cat([s["sh0"], s["shN"]], 1)
        self.sh = int(np.sqrt(self.colors.shape[1]) - 1)
        self.index = {n: i for i, n in enumerate(self.parser.image_names)}
        self.device = device

    @torch.no_grad()
    def render(self, name, W=640, H=480):
        i = self.index[name]
        c2w = torch.from_numpy(self.parser.camtoworlds[i]).float().to(self.device)[None]
        K = torch.from_numpy(self.parser.Ks_dict[self.parser.camera_ids[i]]).float().to(self.device)[None]
        out, _, _ = rasterization(self.means, self.quats, self.scales, self.opac, self.colors,
                                  torch.linalg.inv(c2w), K, W, H, sh_degree=self.sh,
                                  near_plane=0.01, far_plane=10.0)
        rgb = (out[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(img, text, color=(0, 255, 255)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return img


def badge(img, k, n, held):
    cv2.putText(img, f"frame {k + 1}/{n}", (8, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA)
    if held:
        cv2.rectangle(img, (img.shape[1] - 130, img.shape[0] - 34), (img.shape[1] - 6, img.shape[0] - 6), (0, 0, 220), -1)
        cv2.putText(img, "HELD-OUT", (img.shape[1] - 122, img.shape[0] - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return img


def writer(path, w, h, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    D = Model("D_fused_und", args.device)
    A = Model("A_orig", args.device)
    names = D.parser.image_names  # sorted == trajectory order; identical frame set in A
    assert set(names) == set(A.parser.image_names)
    n = len(names)
    (HERE / "videos").mkdir(exist_ok=True)
    v2 = writer(HERE / "videos" / "cir1_gt_vs_D_fused.mp4", 1280, 480, args.fps)
    v3 = writer(HERE / "videos" / "cir1_gt_vs_orig_vs_fused.mp4", 1920, 480, args.fps)
    for k, name in enumerate(tqdm.tqdm(names, desc="render")):
        held = k % TEST_EVERY == 0
        gt = cv2.cvtColor(imageio.imread(D.parser.image_paths[D.index[name]])[..., :3], cv2.COLOR_RGB2BGR)
        rd, ra = D.render(name), A.render(name)
        gt_l = badge(label(gt.copy(), "Ground truth (D405, undistorted)", (255, 255, 255)), k, n, held)
        d_l = badge(label(rd, "3DGS - fused poses + undistorted (new)", (0, 255, 0)), k, n, held)
        a_l = badge(label(ra, "3DGS - original poses (identity X)", (0, 140, 255)), k, n, held)
        v2.stdin.write(np.hstack([gt_l, d_l]).tobytes())
        v3.stdin.write(np.hstack([gt_l, a_l, d_l]).tobytes())
    for v in (v2, v3):
        v.stdin.close()
        v.wait()
    print("wrote", HERE / "videos")


if __name__ == "__main__":
    main()
