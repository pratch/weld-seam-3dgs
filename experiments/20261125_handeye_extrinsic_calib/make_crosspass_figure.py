#!/usr/bin/env python3
"""
make_crosspass_figure.py — visual held-out check. For held-out forward/return pairs (a, b),
warp return-pass frame b into forward frame a using D405 depth of a and each pose source,
then show a 4x4 checkerboard of (a | warped b). Aligned weld/texture across checker edges =
consistent poses; broken edges = the ghosting 3DGS sees.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from build_matches import K, DIST, ROOT
from calibrate_handeye import Odom, R_ZROT

HERE = Path(__file__).parent


def warp(img_b, depth_a, Rwc_a, c_a, Rwc_b, c_b, s):
    h, w = depth_a.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_a.astype(np.float64) * 1e-4 * s
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(z)], -1)
    P = rays * z[..., None]
    Pw = P @ Rwc_a.T + c_a
    Pb = (Pw - c_b) @ Rwc_b
    with np.errstate(all="ignore"):
        mx = (Pb[..., 0] / Pb[..., 2] * K[0, 0] + K[0, 2]).astype(np.float32)
        my = (Pb[..., 1] / Pb[..., 2] * K[1, 1] + K[1, 2]).astype(np.float32)
    bad = (z <= 0) | ~np.isfinite(mx)
    mx[bad], my[bad] = -1, -1
    return cv2.remap(img_b, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0)), ~bad


def checker(a, b, valid, n=4):
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((yy * n // h + xx * n // w) % 2 == 1) & valid
    out = a.copy()
    out[m] = b[m]
    return out


def main(n_pairs=3):
    ft = np.load(HERE / "frame_times_cir1.npz")
    names, tau, stamps = ft["names"], ft["tau"], ft["stamps"]
    cross = np.load(HERE / "matches_crosspass_cir1.npz")
    ho = cross["heldout"]
    pairs = sorted({(int(a), int(b)) for a, b in zip(cross["pair_i"][ho], cross["pair_j"][ho])})
    lc = np.load(HERE / "fused_poses_lc_cir1.npz")
    s = float(lc["depth_scale"])
    odom = Odom(ROOT / "preprocess/output/odometry/cir1/odometry.csv", 0)

    def lio(t, RX):
        Rwb, pwb = odom(t)
        return Rwb @ RX, pwb

    sources = [("original: identity X, header stamps", lio(stamps, np.eye(3)), 1.0),
               ("previous agent: Rz matrix", lio(stamps, R_ZROT), 1.0),
               ("this work: fused BA + loop closures", (lc["c2w"][:, :3, :3], lc["c2w"][:, :3, 3]), s)]
    idx = np.linspace(0, len(pairs) - 1, n_pairs).astype(int)
    rows = []
    for q in idx:
        a, b = pairs[q]
        und = lambda p: cv2.undistort(cv2.imread(str(p)), K, DIST)
        ia = und(ROOT / "preprocess/output/images/cir1" / names[a])
        ib = und(ROOT / "preprocess/output/images/cir1" / names[b])
        da = cv2.imread(str(ROOT / "preprocess/output/depth/cir1" / names[a]), cv2.IMREAD_UNCHANGED)
        da = cv2.undistort(da.astype(np.float32), K, DIST, None, K)  # approx. resample to pinhole grid
        tiles = [cv2.putText(ia.copy(), f"fwd frame {a} (t={tau[a] - odom.t[0]:.0f}s)", (8, 24),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)]
        for label, (Rw, cw), sc in sources:
            wb, valid = warp(ib, da, Rw[a], cw[a], Rw[b], cw[b], sc)
            t = checker(ia, wb, valid)
            cv2.putText(t, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    out = np.vstack(rows)
    out = cv2.resize(out, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    path = HERE / "figures" / "crosspass_checkerboard.jpg"
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", path, [pairs[q] for q in idx])


if __name__ == "__main__":
    main()
