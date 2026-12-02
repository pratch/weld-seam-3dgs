#!/usr/bin/env python3
"""wall_curvature.py — sign and radius of wall curvature seen by the D405.

Fits h = a + b*s + c*t + d*s^2 + e*t^2 + f*s*t to each depth frame in a tilt-removed
local frame (h = distance along the plane normal, positive = AWAY from the camera;
t ~ image-y direction = robot travel direction, s ~ image-x = across the seam).
e > 0  -> surface recedes at the top/bottom of the image -> CONVEX wall (robot outside vessel)
e < 0  -> surface approaches                             -> CONCAVE wall (robot inside)
"""
from pathlib import Path

import cv2
import numpy as np

from calibrate_handeye import KINV, ROOT

HERE = Path(__file__).parent


def main():
    names = np.load(HERE / "matches_cir1.npz")["names"]
    vv, uu = np.mgrid[20:460:3, 100:620:3]
    rays = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], -1) @ KINV.T
    E, C = [], []
    for k in range(0, len(names), 10):
        d = cv2.imread(str(ROOT / "preprocess/output/depth/cir1" / names[k]), cv2.IMREAD_UNCHANGED)
        z = d[vv.ravel(), uu.ravel()] * 1e-4
        ok = (z > 0.04) & (z < 0.15)
        if ok.sum() < 3000:
            continue
        P = rays[ok] * z[ok, None]
        c = P.mean(0)
        w, V = np.linalg.eigh(np.cov((P - c).T))  # 3x3 — never SVD the N x 3 matrix with full U
        n = V[:, 0] if V[2, 0] > 0 else -V[:, 0]
        e1 = np.array([1.0, 0, 0]) - n[0] * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        Q = P - c
        s, t, h = Q @ e1, Q @ e2, Q @ n
        A = np.c_[np.ones_like(s), s, t, s * s, t * t, s * t]
        co = np.linalg.lstsq(A, h, rcond=None)[0]
        for _ in range(2):
            r = np.abs(h - A @ co)
            m = r < 3 * np.median(r) + 1e-4
            co = np.linalg.lstsq(A[m], h[m], rcond=None)[0]
        E.append(co[4])
        C.append(co[3])
    E, C = np.array(E), np.array(C)
    print(f"frames: {len(E)}")
    print(f"along-track e: median {np.median(E):+.3f} 1/m, frac>0 {np.mean(E > 0):.2f}, "
          f"implied radius {1 / (2 * abs(np.median(E))):.2f} m")
    print(f"cross-track d: median {np.median(C):+.3f} 1/m (polluted by weld bead)")
    print("verdict:", "CONVEX (robot outside vessel)" if np.median(E) > 0 else "CONCAVE (robot inside)")


if __name__ == "__main__":
    main()
