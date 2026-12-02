#!/usr/bin/env python3
"""add_depth_j.py — attach D405 depth at the frame-j end of every match (z_j, metres, 0 = invalid).
Match coords are stored undistorted; depth lives on the raw (distorted) pixel grid, so re-distort first."""
import sys
from pathlib import Path

import cv2
import numpy as np

from build_matches import K, DIST, depth_at, ROOT

HERE = Path(__file__).parent


def main():
    src = HERE / (sys.argv[1] if len(sys.argv) > 1 else "matches_cir1_long.npz")
    m = dict(np.load(src))
    names = m["names"]
    uvj = m["uv_j"]
    rays = np.c_[(uvj - K[:2, 2]) / np.diag(K)[:2], np.ones(len(uvj))]
    dist_uv = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, DIST)[0].reshape(-1, 2)
    zj = np.zeros(len(uvj))
    ddir = ROOT / "preprocess/output/depth/cir1"
    for j in np.unique(m["pair_j"]):
        s = np.flatnonzero(m["pair_j"] == j)
        d = cv2.imread(str(ddir / names[j]), cv2.IMREAD_UNCHANGED)
        zj[s] = depth_at(d, dist_uv[s])
    m["z_j"] = zj
    out = src.with_name(src.stem + "_zj.npz")
    np.savez_compressed(out, **m)
    print(f"valid z_j: {(zj > 0).mean():.3f} -> {out}")


if __name__ == "__main__":
    main()
