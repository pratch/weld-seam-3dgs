#!/usr/bin/env python3
"""
crosspass_validate.py — held-out test: forward-pass vs return-pass reprojection.

The robot drives out (~0-90 s) and back (~92-170 s) over the same wall. Frames from the
two passes that see the same patch are never used in any fit (all fitted pairs are
<= 11 frames apart), and cross-pass inconsistency is exactly what produces ghosting in 3DGS.

Pairs: forward frame a, return frame b with camera centres (FAST-LIO + nominal X) within
--radius. Matching uses the same pose-independent SIFT + homography pipeline as build_matches.py.
Each pose source is scored on identical matches:
  identity         : header stamps, X = I                        (original align_poses_to_3dgs.py)
  prev_agent_Rz    : header stamps, X = prepare_calibrated_cir1.py matrix
  calib_LIO_retimed: re-timed exposures + calibrated X, raw FAST-LIO poses
  fused            : LiDAR-anchored visual BA poses (fuse_poses.py)
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

import build_matches as bm
from calibrate_handeye import Odom, R_NOMINAL, R_ZROT, KINV, FXY, CXY, ROOT

HERE = Path(__file__).parent


def poses_from_lio(odom, times, RX, tX):
    Rwb, pwb = odom(times)
    return Rwb @ RX, np.einsum("nij,j->ni", Rwb, tX) + pwb


def reproj(Rwc, cw, a, b, P, uv):
    Pw = np.einsum("nij,nj->ni", Rwc[a], P) + cw[a]
    Pc = np.einsum("nji,nj->ni", Rwc[b], Pw - cw[b])
    return np.linalg.norm(Pc[:, :2] / Pc[:, 2:3] * FXY + CXY - uv, axis=1)


def main(radius=0.012, max_pairs=400):
    fz = np.load(HERE / "fused_poses_cir1.npz")
    names, tau, valid = fz["names"], fz["tau"], fz["valid"]
    ext = json.loads((HERE / "extrinsic_fused_cir1.json").read_text())
    RX, tX, dt = np.array(ext["R_body_cam"]), np.array(ext["t_body_cam_m"]), ext["time_offset_s"]
    odom = Odom(ROOT / "preprocess/output/odometry/cir1/odometry.csv", 0)
    stamps = np.load(HERE / "matches_cir1.npz")["stamps"]

    # candidate pairs from calibrated LIO poses
    Rwc0, c0 = poses_from_lio(odom, tau + dt, RX, tX)
    t_rel = tau - odom.t[0]
    fwd = np.flatnonzero(valid & (t_rel > 5) & (t_rel < 88))
    ret = np.flatnonzero(valid & (t_rel > 93) & (t_rel < 170))
    pairs = []
    for a in fwd[::2]:
        d = np.linalg.norm(c0[ret] - c0[a], axis=1)
        k = np.argmin(d)
        if d[k] < radius:
            pairs.append((a, ret[k]))
    rng = np.random.default_rng(0)
    if len(pairs) > max_pairs:
        pairs = [pairs[q] for q in sorted(rng.choice(len(pairs), max_pairs, replace=False))]
    print(f"{len(pairs)} cross-pass candidate pairs (radius {radius * 1000:.0f} mm)")

    imgs = [str(ROOT / "preprocess/output/images/cir1" / n) for n in names]
    deps = [str(ROOT / "preprocess/output/depth/cir1" / n) for n in names]
    need = sorted({x for p in pairs for x in p})
    with ProcessPoolExecutor(16, initializer=bm._init, initargs=(bm.CHASSIS_MASK,)) as ex:
        feats = dict(zip(need, ex.map(bm.detect, [imgs[k] for k in need], chunksize=4)))
        jobs = [(a, b, imgs[a], imgs[b], deps[a], feats[a], feats[b]) for a, b in pairs]
        res = [r for r in ex.map(bm.process_pair, jobs, chunksize=4) if r is not None]
    A, B, P, UV = [], [], [], []
    for a, b, ua, ub, z, _ in res:
        A.append(np.full(len(ua), a)); B.append(np.full(len(ua), b))
        P.append(z[:, None] * (np.c_[ua, np.ones(len(ua))] @ KINV.T)); UV.append(ub)
    A, B, P, UV = map(np.concatenate, (A, B, P, UV))
    print(f"{len(res)} pairs matched, {len(A)} matches")

    sources = {
        "identity_headerstamps": poses_from_lio(odom, stamps, np.eye(3), np.zeros(3)),
        "prev_agent_Rz_headerstamps": poses_from_lio(odom, stamps, R_ZROT, np.zeros(3)),
        "nominal_concave_headerstamps": poses_from_lio(odom, stamps, R_NOMINAL, np.zeros(3)),
        "calibX_retimed_rawLIO": poses_from_lio(odom, tau + dt, RX, tX),
        "fused_BA": (fz["c2w"][:, :3, :3], fz["c2w"][:, :3, 3]),
    }
    report = {"n_pairs": len(res), "n_matches": int(len(A))}
    for nm, (Rwc, cw) in sources.items():
        e = reproj(Rwc, cw, A, B, P, UV)
        pair_med = [np.median(e[(A == a) & (B == b)]) for a, b, *_ in res]
        report[nm] = dict(median_px=float(np.median(e)), p90_px=float(np.percentile(e, 90)),
                          frac_lt_2px=float((e < 2).mean()), frac_lt_5px=float((e < 5).mean()),
                          pair_median_of_medians_px=float(np.median(pair_med)))
        print(f"{nm:32s} median {report[nm]['median_px']:8.2f}px  p90 {report[nm]['p90_px']:8.2f}  "
              f"<2px {report[nm]['frac_lt_2px']:.3f}  <5px {report[nm]['frac_lt_5px']:.3f}")
    # Error decomposition: visual PnP relative pose (truth) vs each source, in camera-a axes
    import cv2
    from calibrate_handeye import K
    truth = {}
    for a, b, ua, ub, z, _ in res:
        Pa = z[:, None] * (np.c_[ua, np.ones(len(ua))] @ KINV.T)
        ok, rv, tv, inl = cv2.solvePnPRansac(Pa, ub.astype(np.float64), K, None, reprojectionError=2.0,
                                             iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
        if ok and inl is not None and len(inl) >= 20:
            rv, tv = cv2.solvePnPRefineLM(Pa[inl.ravel()], ub[inl.ravel()].astype(np.float64), K, None, rv, tv)
            Rba = R.from_rotvec(rv.ravel()).as_matrix()
            truth[(a, b)] = (-Rba.T @ tv.ravel(), Rba)        # centre of b in cam-a coords, R_ba
    report["n_pnp_truth"] = len(truth)
    for nm, (Rwc, cw) in sources.items():
        d, dr = [], []
        for (a, b), (cb_true, Rba) in truth.items():
            cb_pred = Rwc[a].T @ (cw[b] - cw[a])
            d.append(cb_pred - cb_true)
            dr.append(R.from_matrix((Rwc[b].T @ Rwc[a]) @ Rba.T).as_rotvec())
        d, dr = np.array(d) * 1000, np.degrees(np.array(dr))
        report[nm]["centre_err_mm_cam_axes_median"] = np.median(d, 0).tolist()
        report[nm]["centre_err_mm_cam_axes_mad"] = np.median(np.abs(d - np.median(d, 0)), 0).tolist()
        report[nm]["rot_err_deg_median"] = np.median(dr, 0).tolist()
        print(f"{nm:32s} centre err (x=cross-track, y=along-track, z=normal) median {np.round(np.median(d,0),2)} mm "
              f"MAD {np.round(np.median(np.abs(d-np.median(d,0)),0),2)}  rot {np.round(np.median(dr,0),2)} deg")
    (HERE / "crosspass_validation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
