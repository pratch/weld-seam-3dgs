#!/usr/bin/env python3
"""
calibrate_handeye.py — Stage 2: jointly solve the camera->body extrinsic, the
camera/LiDAR clock offset, and per-frame exposure-time corrections by minimising
the reprojection error of D405-depth-lifted SIFT matches under FAST-LIO2 motion.

Why per-frame times: the D405 /camera/color/image_raw header.stamp is host
publish time (receive - ~2 ms), artificially regular (76 +/- 1 ms), while real
exposures sit on a 15/30 Hz grid with drops. At 46 mm/s this mis-times frames by
1-2 mm (5-10 px at 77 mm standoff), which previously masqueraded as extrinsic error.

Model for a match (u_i in frame i, D405 depth z_i; u_j in frame j):
    tau_k = stamp_k + dt + d_k                        (d_k ~ N(0, sigma_d))
    P_ci  = z_i * K^-1 [u_i, 1]
    P_cj  = X^-1 T_wb(tau_j)^-1 T_wb(tau_i) X P_ci
    r     = pi(K P_cj) - u_j                          (px, undistorted)
X = T_body_cam (OpenCV camera -> FAST-LIO body/IMU frame).

Usage:
  python calibrate_handeye.py [--matches matches_cir1.npz] [--odom .../odometry.csv]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as R, Slerp

ROOT = Path(__file__).resolve().parents[2]
K = np.array([[386.7073974609375, 0.0, 313.58709716796875],
              [0.0, 386.51055908203125, 241.17819213867188],
              [0.0, 0.0, 1.0]])
KINV = np.linalg.inv(K)
FXY = np.array([K[0, 0], K[1, 1]])
CXY = np.array([K[0, 2], K[1, 2]])

R_IDENTITY = np.eye(3)
# Data-verified nominal (wall is CONCAVE, see wall_curvature.py):
#   X_cam = -Y_body, Y_cam = -X_body, Z_cam = -Z_body  (camera looks along -Z_body)
R_NOMINAL = np.array([[0.0, -1.0, 0.0],
                      [-1.0, 0.0, 0.0],
                      [0.0, 0.0, -1.0]])
# Previous agent's matrix (prepare_calibrated_cir1.py) — WRONG: 180 deg flip about travel axis.
# Derived from trajectory curvature (wall on +Z_body) + image flow (forward motion = -y_cam):
#   X_cam = +Y_body, Y_cam = -X_body, Z_cam = +Z_body
R_ZROT = np.array([[0.0, -1.0, 0.0],
                   [1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0]])
NG = 7  # global params: rotvec(3), t(3), dt(1)


class Odom:
    """FAST-LIO2 trajectory with optional Savitzky-Golay smoothing (10 Hz samples)."""

    def __init__(self, csv, smooth_win=0):
        d = np.loadtxt(csv, delimiter=",", skiprows=1)
        self.t, p, q = d[:, 0], d[:, 1:4].copy(), d[:, 4:8].copy()
        for k in range(1, len(q)):  # quaternion sign continuity
            if np.dot(q[k], q[k - 1]) < 0:
                q[k] = -q[k]
        if smooth_win > 2:
            p = savgol_filter(p, smooth_win, 2, axis=0)
            q = savgol_filter(q, smooth_win, 2, axis=0)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
        self.p, self.q = p, q
        self.slerp = Slerp(self.t, R.from_quat(q))

    def __call__(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        Rw = self.slerp(t).as_matrix()
        p = np.stack([np.interp(t, self.t, self.p[:, k]) for k in range(3)], -1)
        return Rw, p


def predict(x, data, odom, R0, nf):
    Rx = R0 @ R.from_rotvec(x[0:3]).as_matrix()
    tx = x[3:6]
    tau = data["stamps"] + x[6] + (x[NG:NG + nf] if nf else 0.0)
    Rw, pw = odom(tau)
    i, j = data["i"], data["j"]
    P = data["z"][:, None] * data["ray"]
    Pb = P @ Rx.T + tx
    Pw = np.einsum("nab,nb->na", Rw[i], Pb) + pw[i]
    Pbj = np.einsum("nba,nb->na", Rw[j], Pw - pw[j])
    Pcj = (Pbj - tx) @ Rx
    return Pcj[:, :2] / Pcj[:, 2:3] * FXY + CXY


def residuals(x, data, odom, R0, nf, sigma_d, lever_prior, w):
    r = ((predict(x, data, odom, R0, nf) - data["uv_j"]) * w[:, None]).ravel()
    parts = [r]
    if nf:
        parts.append(x[NG:NG + nf] / sigma_d)  # per-frame time prior (in units of sigma)
    if lever_prior > 0:
        parts.append(lever_prior * x[3:6] * 1000.0)  # weak prior per mm
    return np.concatenate(parts)


def sparsity(data, nf, n_extra):
    n = len(data["i"])
    S = lil_matrix((2 * n + n_extra, NG + nf), dtype=np.int8)
    rows = np.arange(2 * n)
    S[rows, 0:NG] = 1
    if nf:
        ii = np.repeat(data["i"], 2)
        jj = np.repeat(data["j"], 2)
        S[rows, NG + ii] = 1
        S[rows, NG + jj] = 1
        for k in range(nf):
            S[2 * n + k, NG + k] = 1
    for k in range(n_extra - nf):
        S[2 * n + nf + k, 3 + k] = 1
    return S


def err_px(x, data, odom, R0, nf):
    return np.linalg.norm(predict(x, data, odom, R0, nf) - data["uv_j"], axis=1)


def stats(e):
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), median=float(np.median(e)),
                p90=float(np.percentile(e, 90)), frac_lt_2px=float((e < 2).mean()))


def subset(data, m):
    return {k: (v[m] if k in ("i", "j", "z", "uv_j", "ray") else v) for k, v in data.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default=str(Path(__file__).parent / "matches_cir1.npz"))
    ap.add_argument("--odom", default=str(ROOT / "preprocess/output/odometry/cir1/odometry.csv"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "extrinsic_cir1.json"))
    ap.add_argument("--max-gap", type=int, default=99)
    ap.add_argument("--frame-times", default=None, help="retime_frames.py output; replaces header stamps")
    ap.add_argument("--per-pair", type=int, default=30)
    ap.add_argument("--smooth", type=int, default=9, help="SG window on 10 Hz LIO poses (0 = off)")
    ap.add_argument("--sigma-d", type=float, default=0.040, help="per-frame time prior (s)")
    ap.add_argument("--lever-prior", type=float, default=0.002)
    ap.add_argument("--no-frame-times", action="store_true")
    args = ap.parse_args()

    m = np.load(args.matches)
    odom = Odom(args.odom, args.smooth)
    odom_raw = Odom(args.odom, 0)
    stamps = m["stamps"]
    if args.frame_times:
        ft = np.load(args.frame_times)
        assert (ft["names"] == m["names"]).all()
        stamps = ft["tau"]
        print("using re-timed exposure times from", args.frame_times)
    nfr = len(stamps)
    i_all, j_all = m["pair_i"], m["pair_j"]
    valid = ((j_all - i_all) <= args.max_gap) & (stamps[i_all] > odom.t[0] + 0.2) & (stamps[j_all] < odom.t[-1] - 0.2)

    rng = np.random.default_rng(0)
    keys = i_all * 10000 + j_all
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    bounds = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
    sel = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        idx = idx[valid[idx]]
        if len(idx):
            sel.append(idx if len(idx) <= args.per_pair else rng.choice(idx, args.per_pair, replace=False))
    sel = np.sort(np.concatenate(sel))
    data = dict(i=i_all[sel], j=j_all[sel], z=m["z_i"][sel], uv_j=m["uv_j"][sel], stamps=stamps,
                ray=np.c_[m["uv_i"][sel], np.ones(len(sel))] @ KINV.T)
    print(f"{len(sel)} matches, {len(np.unique(keys[sel]))} pairs, {nfr} frames")

    nf = 0 if args.no_frame_times else nfr
    x0 = np.zeros(NG + nf)
    report = {}
    for name, R0_, od in [("identity_rawLIO", R_IDENTITY, odom_raw), ("Rz_rawLIO", R_ZROT, odom_raw),
                          ("Rz_smoothLIO", R_ZROT, odom),
                          ("nominal_rawLIO", R_NOMINAL, odom_raw), ("nominal_smoothLIO", R_NOMINAL, odom)]:
        report[name] = stats(err_px(x0, data, od, R0_, nf))
        print(f"[{name}] {report[name]}")

    R0 = R_NOMINAL
    n_extra = nf + 3
    w = np.ones(len(sel))
    S = sparsity(data, nf, n_extra)
    x = x0.copy()
    for it, (fscale, gate) in enumerate([(3.0, None), (1.5, 8.0), (1.0, 4.0)]):
        if gate is not None:
            e = err_px(x, data, odom, R0, nf)
            w = (e < gate).astype(float)
        sol = least_squares(residuals, x, jac_sparsity=S, args=(data, odom, R0, nf, args.sigma_d, args.lever_prior, w),
                            loss="soft_l1", f_scale=fscale, x_scale="jac", verbose=1, max_nfev=60, method="trf")
        x = sol.x
        e = err_px(x, data, odom, R0, nf)
        print(f"  pass {it}: inliers(<gate) {w.mean():.3f}  median {np.median(e):.2f}px  "
              f"rot_corr {np.degrees(np.linalg.norm(x[:3])):.2f}deg  t {np.round(x[3:6] * 1000, 1)}mm  dt {x[6] * 1000:.1f}ms")

    Rx = R0 @ R.from_rotvec(x[:3]).as_matrix()
    e = err_px(x, data, odom, R0, nf)
    inl = w > 0
    report["optimized_all"] = stats(e)
    report["optimized_inliers"] = stats(e[inl])
    report["inlier_fraction"] = float(inl.mean())

    # Ablation: same extrinsic but raw header stamps (d_k = 0), and raw (unsmoothed) LIO
    xs = x.copy()
    xs[NG:] = 0
    report["optimized_X_no_frame_times"] = stats(err_px(xs, data, odom, R0, nf)[inl])
    report["optimized_X_no_frame_times_rawLIO"] = stats(err_px(xs, data, odom_raw, R0, nf)[inl])

    # Uncertainty of global params from inlier Jacobian block
    J = sol.jac[: 2 * len(sel)].tocsc()[:, :NG].toarray()[np.repeat(inl, 2)]
    rr = residuals(x, data, odom, R0, nf, args.sigma_d, 0, w)[: 2 * len(sel)][np.repeat(inl, 2)]
    sigma2 = np.sum(rr ** 2) / max(1, len(rr) - NG)
    try:
        std = np.sqrt(np.diag(np.linalg.inv(J.T @ J) * sigma2))
    except np.linalg.LinAlgError:
        std = np.full(NG, np.nan)

    d = x[NG:NG + nf] if nf else np.zeros(nfr)
    out = dict(
        description="T_body_cam: OpenCV camera (x right, y down, z forward) -> FAST-LIO2 body/IMU frame",
        R_body_cam=Rx.tolist(),
        t_body_cam_m=x[3:6].tolist(),
        q_body_cam_xyzw=R.from_matrix(Rx).as_quat().tolist(),
        correction_from_nominal_deg=float(np.degrees(np.linalg.norm(x[:3]))),
        camera_axes_in_body=dict(x_cam=Rx[:, 0].round(4).tolist(), y_cam=Rx[:, 1].round(4).tolist(),
                                 z_cam=Rx[:, 2].round(4).tolist()),
        time_offset_s=float(x[6]),
        time_offset_note="exposure time = header.stamp + time_offset_s + frame_time_corrections[k]",
        frame_time_corr_ms=dict(std=float(d.std() * 1000), p95_abs=float(np.percentile(np.abs(d), 95) * 1000)),
        lio_smoothing_window=args.smooth,
        std_global=dict(rot_deg=np.degrees(std[0:3]).tolist(), t_mm=(std[3:6] * 1000).tolist(), dt_ms=float(std[6] * 1000)),
        report=report,
    )
    Path(args.out).write_text(json.dumps(out, indent=2))
    np.savez(Path(args.out).with_suffix(".frames.npz"), names=m["names"], stamps=stamps,
             frame_time_corr=d, time_offset=x[6])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
