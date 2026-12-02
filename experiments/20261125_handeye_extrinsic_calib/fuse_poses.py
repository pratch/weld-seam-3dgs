#!/usr/bin/env python3
"""
fuse_poses.py — LiDAR-anchored visual bundle adjustment: jointly estimates
  * per-frame camera poses T_w_ck (1 per extracted frame inside the odometry window)
  * the camera->body extrinsic X = T_body_cam (6-DoF)
  * the camera->LiDAR clock offset dt
from
  (1) tight  : reprojection of D405-depth-lifted SIFT matches between frames i,j
               r = pi(T_cj_w T_w_ci (z_i K^-1 u_i)) - u_j                      [px]
  (2) loose  : FAST-LIO2 prior on every frame through the extrinsic
               T_w_ck  ~  T_wb(tau_k + dt) X                                   [sigma_t, sigma_R]
Exposure times tau_k come from retime_frames.py (15 Hz grid), not header stamps.

FAST-LIO keeps the 7.35 m trajectory drift-free; vision provides the sub-mm local
consistency FAST-LIO lacks (its 10 Hz positions jitter by ~0.5-2 mm).

Output: fused_poses_cir1.npz (names, tau, c2w[N,4,4] OpenCV convention, valid mask)
        extrinsic_fused_cir1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as R

from calibrate_handeye import Odom, R_NOMINAL, K, KINV, FXY, CXY, ROOT

HERE = Path(__file__).parent


def build(args):
    m = np.load(args.matches)
    ft = np.load(args.frame_times)
    assert (ft["names"] == m["names"]).all()
    tau = ft["tau"]
    odom = Odom(args.odom, args.smooth)
    # frames inside odometry window (allow for |dt| <= 0.2 s)
    inside = (tau > odom.t[0] + 0.25) & (tau < odom.t[-1] - 0.25)
    fidx = np.flatnonzero(inside)
    remap = -np.ones(len(tau), dtype=int)
    remap[fidx] = np.arange(len(fidx))

    i, j = m["pair_i"], m["pair_j"]
    ok = inside[i] & inside[j] & ((j - i) <= args.max_gap)
    rng = np.random.default_rng(0)
    keys = i * 10000 + j
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    b = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
    sel = []
    for a, c in zip(b[:-1], b[1:]):
        idx = order[a:c]
        idx = idx[ok[idx]]
        if len(idx) >= 15:
            sel.append(idx if len(idx) <= args.per_pair else rng.choice(idx, args.per_pair, replace=False))
    sel = np.sort(np.concatenate(sel))
    data = dict(
        a=remap[i[sel]], b=remap[j[sel]],
        P=m["z_i"][sel, None] * (np.c_[m["uv_i"][sel], np.ones(len(sel))] @ KINV.T),
        uv=m["uv_j"][sel], gap=(j - i)[sel],
        zj=m["z_j"][sel] if "z_j" in m.files else np.zeros(len(sel)))
    return data, odom, tau, fidx, m["names"]


def pose_mats(xp):
    """xp: (N,6) [rotvec, centre] of camera-to-world."""
    return R.from_rotvec(xp[:, :3]).as_matrix(), xp[:, 3:6]


def residual_fn(x, data, odom, tau_f, N, args, w):
    xp = x[: 6 * N].reshape(N, 6)
    xg = x[6 * N:]
    Rwc, cw = pose_mats(xp)
    a, b = data["a"], data["b"]
    Pw = np.einsum("nij,nj->ni", Rwc[a], data["P"]) + cw[a]
    Pc = np.einsum("nji,nj->ni", Rwc[b], Pw - cw[b])
    uv = Pc[:, :2] / Pc[:, 2:3] * FXY + CXY
    r_ba = ((uv - data["uv"]) * w[:, None]).ravel()
    # depth at frame j (D405): pins the wall tilt -> removes the planar "orbit" ambiguity
    zj = data["zj"]
    r_z = np.where(zj > 0, (Pc[:, 2] - zj) / (args.sigma_z_mm * 1e-3), 0.0) * w

    # LIO priors through extrinsic
    RX = R_NOMINAL @ R.from_rotvec(xg[0:3]).as_matrix()
    tX = xg[3:6]
    dt = xg[6]
    Rwb, pwb = odom(tau_f + dt)
    R_prior = Rwb @ RX
    c_prior = np.einsum("nij,j->ni", Rwb, tX) + pwb
    r_rot = R.from_matrix(np.einsum("nji,njk->nik", R_prior, Rwc)).as_rotvec() / np.radians(args.sigma_r_deg)
    r_pos = (cw - c_prior) / (args.sigma_t_mm * 1e-3)
    return np.concatenate([r_ba, r_z, r_rot.ravel(), r_pos.ravel()])


def sparsity(data, N):
    nb = len(data["a"])
    S = lil_matrix((3 * nb + 6 * N, 6 * N + 7), dtype=np.int8)
    rows = np.arange(2 * nb)
    zrows = 2 * nb + np.arange(nb)
    for blk in (data["a"], data["b"]):
        cols = np.repeat(blk, 2) * 6
        for d in range(6):
            S[rows, cols + d] = 1
            S[zrows, blk * 6 + d] = 1
    o = 3 * nb
    for k in range(N):
        S[o + 3 * k: o + 3 * k + 3, 6 * k: 6 * k + 3] = 1                      # rot prior <- rot
        S[o + 3 * N + 3 * k: o + 3 * N + 3 * k + 3, 6 * k + 3: 6 * k + 6] = 1  # pos prior <- centre
    S[o:, 6 * N:] = 1  # all priors <- extrinsic + dt
    return S


def ba_err(x, data, N):
    xp = x[: 6 * N].reshape(N, 6)
    Rwc, cw = pose_mats(xp)
    a, b = data["a"], data["b"]
    Pw = np.einsum("nij,nj->ni", Rwc[a], data["P"]) + cw[a]
    Pc = np.einsum("nji,nj->ni", Rwc[b], Pw - cw[b])
    uv = Pc[:, :2] / Pc[:, 2:3] * FXY + CXY
    return np.linalg.norm(uv - data["uv"], axis=1)


def init_x(xg, odom, tau_f):
    RX = R_NOMINAL @ R.from_rotvec(xg[0:3]).as_matrix()
    Rwb, pwb = odom(tau_f + xg[6])
    Rwc = Rwb @ RX
    cw = np.einsum("nij,j->ni", Rwb, xg[3:6]) + pwb
    return np.concatenate([np.c_[R.from_matrix(Rwc).as_rotvec(), cw].ravel(), xg])


def fit_extrinsic(x, odom, tau_f, N):
    """Fix fused camera poses; solve X (6) + dt so that T_w_ck = T_wb(tau_k+dt) X best (robust)."""
    xp = x[: 6 * N].reshape(N, 6)
    Rwc, cw = pose_mats(xp)

    def res(g):
        RX = R_NOMINAL @ R.from_rotvec(g[0:3]).as_matrix()
        Rwb, pwb = odom(tau_f + g[6])
        rr = R.from_matrix(np.einsum("nji,njk->nik", Rwb @ RX, Rwc)).as_rotvec() / np.radians(0.15)
        rp = (cw - (np.einsum("nij,j->ni", Rwb, g[3:6]) + pwb)) / 3e-3
        return np.concatenate([rr.ravel(), rp.ravel()])

    sol = least_squares(res, x[6 * N:], loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=200)
    J = sol.jac
    std = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)) * np.mean(sol.fun ** 2))
    return sol.x, std


def st(e):
    return dict(median=float(np.median(e)), rmse=float(np.sqrt(np.mean(e ** 2))),
                p90=float(np.percentile(e, 90)), frac_lt_1px=float((e < 1).mean()), frac_lt_2px=float((e < 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default=str(HERE / "matches_cir1_long_zj.npz"))
    ap.add_argument("--frame-times", default=str(HERE / "frame_times_cir1.npz"))
    ap.add_argument("--odom", default=str(ROOT / "preprocess/output/odometry/cir1/odometry.csv"))
    ap.add_argument("--init-extrinsic", default=str(HERE / "extrinsic_cir1_retimed.json"))
    ap.add_argument("--out", default=str(HERE / "fused_poses_cir1.npz"))
    ap.add_argument("--per-pair", type=int, default=25)
    ap.add_argument("--max-gap", type=int, default=11)
    ap.add_argument("--smooth", type=int, default=9)
    ap.add_argument("--sigma-t-mm", type=float, default=3.0)
    ap.add_argument("--sigma-r-deg", type=float, default=0.15)
    ap.add_argument("--sigma-z-mm", type=float, default=0.5)
    ap.add_argument("--alternate", type=int, default=2, help="BA <-> extrinsic-fit rounds")
    ap.add_argument("--max-nfev", type=int, default=40)
    args = ap.parse_args()

    data, odom, tau, fidx, names = build(args)
    N = len(fidx)
    tau_f = tau[fidx]
    print(f"{N} frames, {len(data['a'])} matches")

    ie = json.loads(Path(args.init_extrinsic).read_text())
    RX0 = np.array(ie["R_body_cam"])
    xg0 = np.r_[R.from_matrix(R_NOMINAL.T @ RX0).as_rotvec(), ie["t_body_cam_m"], ie["time_offset_s"]]
    x = init_x(xg0, odom, tau_f)
    report = dict(init_LIO_only=st(ba_err(x, data, N)))
    print("init (LIO + calibrated X):", report["init_LIO_only"])

    S = sparsity(data, N)
    w = np.ones(len(data["a"]))
    schedule = [(2.0, None), (1.0, 6.0), (0.7, 3.0)] + [(0.7, 3.0)] * (2 * args.alternate)
    std_g = np.full(7, np.nan)
    for it, (fs, gate) in enumerate(schedule):
        if it >= 3 and it % 2 == 1:  # alternation: dedicated extrinsic + dt fit on the fused poses
            g_new, std_g = fit_extrinsic(x, odom, tau_f, N)
            x[6 * N:] = g_new
            print(f"  extrinsic fit: corr {np.degrees(np.linalg.norm(g_new[:3])):.2f}deg t {np.round(g_new[3:6]*1000,1)}mm "
                  f"dt {g_new[6]*1000:.1f}ms  (std rot {np.round(np.degrees(std_g[:3]),3)}deg t {np.round(std_g[3:6]*1000,2)}mm dt {std_g[6]*1000:.2f}ms)")
        if gate is not None:
            w = (ba_err(x, data, N) < gate).astype(float)
        sol = least_squares(residual_fn, x, jac_sparsity=S, args=(data, odom, tau_f, N, args, w),
                            loss="soft_l1", f_scale=fs, x_scale="jac", max_nfev=args.max_nfev, verbose=1)
        x = sol.x
        e = ba_err(x, data, N)
        g = x[6 * N:]
        print(f"pass {it}: inl {w.mean():.3f} median {np.median(e[w > 0]):.3f}px  X corr {np.degrees(np.linalg.norm(g[:3])):.2f}deg "
              f"t {np.round(g[3:6] * 1000, 1)}mm dt {g[6] * 1000:.1f}ms")

    e = ba_err(x, data, N)
    inl = w > 0
    report["fused_inliers"] = st(e[inl])
    report["fused_all"] = st(e)
    report["inlier_fraction"] = float(inl.mean())
    report["per_gap_median_px"] = {int(k): float(np.median(e[inl & (data["gap"] == k)])) for k in np.unique(data["gap"])}

    g = x[6 * N:]
    RX = R_NOMINAL @ R.from_rotvec(g[:3]).as_matrix()
    xp = x[: 6 * N].reshape(N, 6)
    Rwc, cw = pose_mats(xp)
    # deviation of fused poses from the LIO prior
    Rwb, pwb = odom(tau_f + g[6])
    c_prior = np.einsum("nij,j->ni", Rwb, g[3:6]) + pwb
    dev = np.linalg.norm(cw - c_prior, axis=1) * 1000
    rdev = np.degrees(np.linalg.norm(R.from_matrix(np.einsum("nji,njk->nik", Rwb @ RX, Rwc)).as_rotvec(), axis=1))
    report["fused_vs_LIO_dev_mm"] = dict(median=float(np.median(dev)), p95=float(np.percentile(dev, 95)), max=float(dev.max()))
    report["fused_vs_LIO_dev_deg"] = dict(median=float(np.median(rdev)), p95=float(np.percentile(rdev, 95)))

    c2w = np.tile(np.eye(4), (len(tau), 1, 1))
    valid = np.zeros(len(tau), dtype=bool)
    c2w[fidx, :3, :3] = Rwc
    c2w[fidx, :3, 3] = cw
    valid[fidx] = True
    np.savez(args.out, names=names, tau=tau, c2w=c2w, valid=valid)
    out = dict(
        description="T_body_cam from LiDAR-anchored visual BA (OpenCV camera -> FAST-LIO2 body/IMU)",
        R_body_cam=RX.tolist(), t_body_cam_m=g[3:6].tolist(), q_body_cam_xyzw=R.from_matrix(RX).as_quat().tolist(),
        camera_axes_in_body=dict(x_cam=RX[:, 0].round(4).tolist(), y_cam=RX[:, 1].round(4).tolist(), z_cam=RX[:, 2].round(4).tolist()),
        correction_from_nominal_deg=float(np.degrees(np.linalg.norm(g[:3]))),
        std_from_extrinsic_fit=dict(rot_deg=np.degrees(std_g[:3]).tolist(), t_mm=(std_g[3:6] * 1000).tolist(), dt_ms=float(std_g[6] * 1000)),
        time_offset_s=float(g[6]),
        time_offset_note="LIO time = retimed exposure tau (frame_times_cir1.npz) + time_offset_s",
        settings=vars(args), report=report)
    Path(HERE / "extrinsic_fused_cir1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    main()
