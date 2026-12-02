#!/usr/bin/env python3
"""frame_quality.py — per-frame confidence of the fused poses.
Flag = fewer than 20 sequential matches within 3 px, or median sequential residual > 2 px.
Also reports, for the segments where fused poses depart from FAST-LIO, the sequential and
HELD-OUT cross-pass residuals (to tell whether the BA or FAST-LIO is the outlier).
Output: frame_quality_final_cir1.npz"""
import json
from pathlib import Path

import numpy as np

from calibrate_handeye import Odom, ROOT
from fuse_poses_lc import load_matches, err

HERE = Path(__file__).parent


def main():
    f = np.load(HERE / "fused_poses_final_cir1.npz")
    e = json.loads((HERE / "extrinsic_final_cir1.json").read_text())
    s = float(f["depth_scale"])
    v = f["valid"]
    fidx = np.flatnonzero(v)
    N = len(fidx)
    remap = -np.ones(len(v), int)
    remap[fidx] = np.arange(N)
    Rwc, cw = f["c2w"][fidx, :3, :3], f["c2w"][fidx, :3, 3]
    rng = np.random.default_rng(0)
    seq = load_matches(HERE / "matches_cir1_long_zj.npz", v, remap, 10 ** 6, max_gap=11, rng=rng)
    ho = load_matches(HERE / "matches_crosspass_cir1.npz", v, remap, 10 ** 6, keep=lambda m: m["heldout"], rng=rng)
    es, eh = err(Rwc, cw, seq, s), err(Rwc, cw, ho, s)
    od = Odom(ROOT / "preprocess/output/odometry/cir1/odometry.csv", 9)
    t = f["tau"][fidx] - od.t[0]
    Rwb, pwb = od(f["tau"][fidx] + e["time_offset_s"])
    dev = np.linalg.norm(cw - (np.einsum("nij,j->ni", Rwb, np.array(e["t_body_cam_m"])) + pwb), axis=1) * 1000

    res, nin = np.full(N, np.nan), np.zeros(N, int)
    for k in range(N):
        m = (seq["a"] == k) | (seq["b"] == k)
        nin[k] = (es[m] < 3).sum()
        if m.any():
            res[k] = np.median(es[m])
    for lo, hi in [(100, 115), (130, 145), (155, 163), (50, 70)]:
        sel = (t >= lo) & (t < hi)
        fr = set(np.flatnonzero(sel))
        mh = np.array([a in fr or b in fr for a, b in zip(ho["a"], ho["b"])])
        print(f"{lo}-{hi}s: seq-res median {np.nanmedian(res[sel]):.2f}px | held-out cross-pass median "
              f"{np.median(eh[mh]):.2f}px (n={mh.sum()}) | |dev from LIO| median {np.median(dev[sel]):.1f}mm")
    flagged = (nin < 20) | ~(res <= 2.0)
    print(f"flagged {flagged.sum()} / {N}")
    np.savez(HERE / "frame_quality_final_cir1.npz", frame_index=fidx, seq_median_px=res, n_inliers_3px=nin,
             dev_from_lio_mm=dev, flagged=flagged)


if __name__ == "__main__":
    main()
