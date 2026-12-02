#!/usr/bin/env python3
"""
build_crosspass.py — forward-pass <-> return-pass matches (loop closures).

Pairs: every forward frame a (t in 5-88 s) with the nearest return frame b (t in 93-170 s)
whose calibrated-LIO camera centre is within --radius (FOV ~128 x 96 mm at 77 mm).
Matches use the same pose-independent SIFT + homography pipeline as build_matches.py.
Pairs are split alternately into 'train' (used as BA loop closures) and 'heldout'
(validation only), stored in the field `heldout`.

Output: matches_crosspass_cir1.npz (same fields as matches_*_zj.npz + heldout)
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import build_matches as bm
from calibrate_handeye import Odom, ROOT

HERE = Path(__file__).parent


def zj_lookup(names, pair_j, uv_j):
    rays = np.c_[(uv_j - bm.K[:2, 2]) / np.diag(bm.K)[:2], np.ones(len(uv_j))]
    duv = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), bm.K, bm.DIST)[0].reshape(-1, 2)
    zj = np.zeros(len(uv_j))
    for j in np.unique(pair_j):
        s = np.flatnonzero(pair_j == j)
        d = cv2.imread(str(ROOT / "preprocess/output/depth/cir1" / names[j]), cv2.IMREAD_UNCHANGED)
        zj[s] = bm.depth_at(d, duv[s])
    return zj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=0.035)
    ap.add_argument("--extrinsic", default=str(HERE / "extrinsic_fused_cir1.json"))
    ap.add_argument("--out", default=str(HERE / "matches_crosspass_cir1.npz"))
    args = ap.parse_args()

    ft = np.load(HERE / "frame_times_cir1.npz")
    names, tau = ft["names"], ft["tau"]
    ext = json.loads(Path(args.extrinsic).read_text())
    RX, tX, dt = np.array(ext["R_body_cam"]), np.array(ext["t_body_cam_m"]), ext["time_offset_s"]
    odom = Odom(ROOT / "preprocess/output/odometry/cir1/odometry.csv", 9)
    inside = (tau + dt > odom.t[0] + 0.3) & (tau + dt < odom.t[-1] - 0.3)
    Rwb, pwb = odom(tau + dt)
    c = np.einsum("nij,j->ni", Rwb, tX) + pwb
    t_rel = tau - odom.t[0]
    fwd = np.flatnonzero(inside & (t_rel > 5) & (t_rel < 88))
    ret = np.flatnonzero(inside & (t_rel > 93) & (t_rel < 170))
    pairs = []
    for a in fwd:
        d = np.linalg.norm(c[ret] - c[a], axis=1)
        k = np.argmin(d)
        if d[k] < args.radius:
            pairs.append((a, ret[k]))
    print(f"{len(pairs)} candidate pairs")

    imgs = [str(ROOT / "preprocess/output/images/cir1" / n) for n in names]
    deps = [str(ROOT / "preprocess/output/depth/cir1" / n) for n in names]
    need = sorted({x for p in pairs for x in p})
    with ProcessPoolExecutor(16, initializer=bm._init, initargs=(bm.CHASSIS_MASK,)) as ex:
        feats = dict(zip(need, ex.map(bm.detect, [imgs[k] for k in need], chunksize=4)))
        jobs = [(a, b, imgs[a], imgs[b], deps[a], feats[a], feats[b]) for a, b in pairs]
        res = [r for r in ex.map(bm.process_pair, jobs, chunksize=4) if r is not None]
    print(f"{len(res)} pairs matched")

    out = {k: [] for k in ("pair_i", "pair_j", "uv_i", "uv_j", "z_i", "flow", "heldout")}
    for q, (a, b, ua, ub, z, f) in enumerate(res):
        n = len(ua)
        out["pair_i"].append(np.full(n, a)); out["pair_j"].append(np.full(n, b))
        out["uv_i"].append(ua); out["uv_j"].append(ub); out["z_i"].append(z)
        out["flow"].append(np.full(n, f)); out["heldout"].append(np.full(n, q % 2 == 1))
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["z_j"] = zj_lookup(names, out["pair_j"], out["uv_j"])
    out["stamps"], out["names"] = ft["stamps"], names
    np.savez_compressed(args.out, **out)
    print(f"saved {len(out['pair_i'])} matches ({out['heldout'].mean():.2f} held out) -> {args.out}")


if __name__ == "__main__":
    main()
