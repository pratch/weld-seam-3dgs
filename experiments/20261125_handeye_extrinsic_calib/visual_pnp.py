#!/usr/bin/env python3
"""visual_pnp.py — per-pair metric camera motion from D405 depth + SIFT (no LiDAR).
Writes pnp_cir1.npz: pair_i, pair_j, rvec (cam_i->cam_j rotation, R_ji), tvec (P_cj = R_ji P_ci + t_ji),
n_inliers, reproj_rmse_px."""
import numpy as np, cv2
from pathlib import Path
from calibrate_handeye import K, KINV

import sys
src = sys.argv[1] if len(sys.argv) > 1 else "matches_cir1.npz"
dst = sys.argv[2] if len(sys.argv) > 2 else "pnp_cir1.npz"
m = np.load(Path(__file__).parent / src)
i_all, j_all = m["pair_i"], m["pair_j"]
keys = i_all * 10000 + j_all
order = np.argsort(keys, kind="stable"); sk = keys[order]
b = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
out = dict(pair_i=[], pair_j=[], rvec=[], tvec=[], n=[], rmse=[])
for a, c in zip(b[:-1], b[1:]):
    idx = order[a:c]
    if len(idx) < 25:
        continue
    P = m["z_i"][idx, None] * (np.c_[m["uv_i"][idx], np.ones(len(idx))] @ KINV.T)
    uv = m["uv_j"][idx].astype(np.float64)
    ok, rv, tv, inl = cv2.solvePnPRansac(P, uv, K, None, reprojectionError=2.0, iterationsCount=500,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 20:
        continue
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(P[inl], uv[inl], K, None, rv, tv)
    pr, _ = cv2.projectPoints(P[inl], rv, tv, K, None)
    e = np.linalg.norm(pr.reshape(-1, 2) - uv[inl], axis=1)
    out["pair_i"].append(i_all[idx[0]]); out["pair_j"].append(j_all[idx[0]])
    out["rvec"].append(rv.ravel()); out["tvec"].append(tv.ravel()); out["n"].append(len(inl))
    out["rmse"].append(np.sqrt(np.mean(e ** 2)))
out = {k: np.array(v) for k, v in out.items()}
np.savez(Path(__file__).parent / dst, **out)
gap = out["pair_j"] - out["pair_i"]
for k in np.unique(gap):
    s = gap == k
    print(f"gap {k}: {s.sum()} pairs, median rmse {np.median(out['rmse'][s]):.2f}px, "
          f"median |t| {np.median(np.linalg.norm(out['tvec'][s], axis=1)) * 1000:.1f}mm, inliers {np.median(out['n'][s])}")
print(len(out["n"]), "pairs; median inliers", np.median(out["n"]), "median reproj rmse px", np.median(out["rmse"]))
g = (out["pair_j"] - out["pair_i"]) == 1
t = out["tvec"][g] * 1000
print("k=1 t_ji mm median", np.median(t, 0), " |t| median", np.median(np.linalg.norm(t, axis=1)))
print("k=1 rot deg median", np.degrees(np.median(np.linalg.norm(out['rvec'][g], axis=1))))
