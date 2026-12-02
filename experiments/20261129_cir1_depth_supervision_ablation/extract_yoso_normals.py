#!/usr/bin/env python3
"""
extract_yoso_normals.py

Runs inside `/ist-nas/users/pratchp/conda_envs/stablenormal/bin/python` (offline from
cached `/ist-nas/users/pratchp/.cache/huggingface` `Stable-X/yoso-normal-v0-3` fp16 weights)
to extract monocular shape-from-shading surface normal priors for the 952 training views
of `cir1` (ZERO D405 RGB-D used anywhere!).

Coordinate convention verified against `StableNormal` & `PGSR`:
  - `YOSO-Normal` outputs `n_yoso = (-X_opencv, -Y_opencv, -Z_opencv)` in `[-1, 1]`
    (left = +R, up = +G, toward-camera = +B).
  - `PGSR` `rendered_normal` uses `(+X_opencv, +Y_opencv, -Z_opencv)` (`local_normal[2] < 0`,
    left slope = `-X`, up slope = `-Y`).
  - Therefore `n_pgsr = (-n_yoso[0], -n_yoso[1], -n_yoso[2]) = -n_yoso`!
  - Saved as uint8 PNGs `(n_pgsr * 0.5 + 0.5) * 255` in `data/cir1_lidar_x10/normals_yoso/`.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

os.environ.setdefault("HF_HOME", "/ist-nas/users/pratchp/.cache/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
IMG_DIR = METHODS_EXP / "data/cir1_fused/images"
SPLIT_JSON = METHODS_EXP / "data/cir1_fused/split.json"
OUT_DIR = HERE / "data/cir1_lidar_x10/normals_yoso"

sys.path.insert(0, "/ist-nas/users/pratchp/projects/splat_merge/baselines/StableNormal")
from hubconf import StableNormal_turbo  # noqa: E402


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_JSON.read_text())
    train_stems = split["train"]

    todo = [s for s in train_stems if not (OUT_DIR / f"{s}.png").exists()]
    if not todo:
        print(f"[YOSO-Normal] All {len(train_stems)} training normal maps already cached in {OUT_DIR}")
        return

    print(f"[YOSO-Normal] Extracting {len(todo)} / {len(train_stems)} monocular normal priors -> {OUT_DIR}")
    predictor = StableNormal_turbo(device="cuda:0", yoso_version="yoso-normal-v0-3")

    for stem in tqdm(todo, desc="yoso_normals"):
        im = Image.open(IMG_DIR / f"{stem}.png").convert("RGB")
        # Run at native 640 resolution (fast 1-step YOSO in fp16)
        nmap_pil = predictor(im, data_type="indoor", resolution=640, match_input_resolution=True)
        n_yoso = np.asarray(nmap_pil).astype(np.float32) / 255.0 * 2.0 - 1.0
        norm = np.linalg.norm(n_yoso, axis=-1, keepdims=True)
        n_yoso = n_yoso / np.maximum(norm, 1e-6)

        # Convert YOSO (-X_cv, -Y_cv, -Z_cv) -> PGSR (+X_cv, +Y_cv, -Z_cv)
        # Wait: check Z! YOSO has B > 0 (+1) toward camera, while PGSR has local_normal[2] < 0 (-1) toward camera!
        # Wait: earlier we checked left rim of wheel:
        #   - Left-facing rim (-X_cv) had R > 0 in YOSO -> nx_pgsr = -nx_yoso
        #   - Up-facing top (-Y_cv) had G > 0 in YOSO -> ny_pgsr = -ny_yoso
        #   - Camera-facing wall (-Z_cv) had B > 0 in YOSO -> nz_pgsr = -nz_yoso
        n_pgsr = -n_yoso
        u8 = np.clip(np.round((n_pgsr * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8).save(OUT_DIR / f"{stem}.png")

    print(f"[YOSO-Normal] Saved {len(train_stems)} normal maps to {OUT_DIR}")


if __name__ == "__main__":
    main()
