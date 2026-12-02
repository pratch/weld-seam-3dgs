#!/usr/bin/env python3
"""
fuse_poses_lc.py — LiDAR-anchored visual BA **with forward/return loop closures** and a free
D405 depth scale.  Extends fuse_poses.py (v1), which was locally sub-pixel but left a
~4-10 mm forward-vs-return inconsistency (VO/LIO scale tug-of-war, clock offset).

Unknowns : per-frame camera poses, X = T_body_cam (6), dt, log depth-scale s.
Terms    : sequential matches (gaps 1-11)          reprojection + frame-j depth
           cross-pass matches, TRAIN half          reprojection + frame-j depth   (loop closures)
           FAST-LIO prior per frame through X      sigma_t, sigma_R
Held out : cross-pass matches, HELDOUT half -> reported for every pose source.

Warm-started from fused_poses_cir1.npz / extrinsic_fused_cir1.json (v1).
Outputs  : fused_poses_lc_cir1.npz, extrinsic_lc_cir1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as R

from calibrate_handeye import Odom, R_NOMINAL, R_ZROT, KINV, FXY, CXY, ROOT

HERE = Path(__file__).parent
NG = 8  # rotvec(3) t(3) dt(1) log_s(1)


def load_matches(path, inside, remap, per_pair, max_gap=None, keep=None, rng=None):
    m = np.load(path)
    i, j = m["pair_i"], m["pair_j"]
    ok = inside[i] & inside[j]
    if max_gap is not None:
        ok &= (j - i) <= max_gap
    if keep is not None:
        ok &= keep(m)
    keys = i * 10000 + j
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    b = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
    sel = []
    for a, c in zip(b[:-1], b[1:]):
        idx = order[a:c]
        idx = idx[ok[idx]]
        if len(idx) >= 15:
            sel.append(idx if len(idx) <= per_pair else rng.choice(idx, per_pair, replace=False))
    sel = np.sort(np.concatenate(sel))
    return dict(a=remap[i[sel]], b=remap[j[sel]], fi=i[sel], fj=j[sel],
                ray=np.c_[m["uv_i"][sel], np.ones(len(sel))] @ KINV.T, zi=m["z_i"][sel],
                uv=m["uv_j"][sel], zj=m["z_j"][sel])


def cat(*ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def project(Rwc, cw, d, s):
    P = (s * d["zi"])[:, None] * d["ray"]
    Pw = np.einsum("nij,nj->ni", Rwc[d["a"]], P) + cw[d["a"]]
    Pc = np.einsum("nji,nj->ni", Rwc[d["b"]], Pw - cw[d["b"]])
    return Pc[:, :2] / Pc[:, 2:3] * FXY + CXY, Pc[:, 2]


def unpack(x, N):
    xp = x[: 6 * N].reshape(N, 6)
    return R.from_rotvec(xp[:, :3]).as_matrix(), xp[:, 3:6], x[6 * N:]


def residual_fn(x, d, odom, tau_f, N, args, w):
    Rwc, cw, g = unpack(x, N)
    s = np.exp(g[7])
    uv, zc = project(Rwc, cw, d, s)
    r_ba = ((uv - d["uv"]) * w[:, None]).ravel()
    r_z = np.where(d["zj"] > 0, (zc - s * d["zj"]) / (args.sigma_z_mm * 1e-3), 0.0) * w
    RX = R_NOMINAL @ R.from_rotvec(g[0:3]).as_matrix()
    Rwb, pwb = odom(tau_f + g[6])
    r_rot = R.from_matrix(np.einsum("nji,njk->nik", Rwb @ RX, Rwc)).as_rotvec() / np.radians(args.sigma_r_deg)
    r_pos = (cw - (np.einsum("nij,j->ni", Rwb, g[3:6]) + pwb)) / (args.sigma_t_mm * 1e-3)
    r_s = np.array([g[7] / args.sigma_logscale])  # weak prior: D405 scale ~ 1
    return np.concatenate([r_ba, r_z, r_rot.ravel(), r_pos.ravel(), r_s])


def sparsity(d, N):
    nb = len(d["a"])
    S = lil_matrix((3 * nb + 6 * N + 1, 6 * N + NG), dtype=np.int8)
    rows = np.arange(2 * nb)
    zrows = 2 * nb + np.arange(nb)
    for blk in (d["a"], d["b"]):
        cols = np.repeat(blk, 2) * 6
        for k in range(6):
            S[rows, cols + k] = 1
            S[zrows, blk * 6 + k] = 1
    S[: 3 * nb, 6 * N + 7] = 1  # depth scale touches all match residuals
    o = 3 * nb
    for k in range(N):
        S[o + 3 * k: o + 3 * k + 3, 6 * k: 6 * k + 3] = 1
        S[o + 3 * N + 3 * k: o + 3 * N + 3 * k + 3, 6 * k + 3: 6 * k + 6] = 1
    S[o: o + 6 * N, 6 * N: 6 * N + 7] = 1
    S[o + 6 * N, 6 * N + 7] = 1
    return S


def err(Rwc, cw, d, s):
    uv, _ = project(Rwc, cw, d, s)
    return np.linalg.norm(uv - d["uv"], axis=1)


def st(e):
    return dict(median=float(np.median(e)), p90=float(np.percentile(e, 90)),
                frac_lt_1px=float((e < 1).mean()), frac_lt_2px=float((e < 2).mean()), frac_lt_5px=float((e < 5).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=str(HERE / "matches_cir1_long_zj.npz"))
    ap.add_argument("--cross", default=str(HERE / "matches_crosspass_cir1.npz"))
    ap.add_argument("--frame-times", default=str(HERE / "frame_times_cir1.npz"))
    ap.add_argument("--odom", default=str(ROOT / "preprocess/output/odometry/cir1/odometry.csv"))
    ap.add_argument("--init-poses", default=str(HERE / "fused_poses_cir1.npz"))
    ap.add_argument("--init-extrinsic", default=str(HERE / "extrinsic_fused_cir1.json"))
    ap.add_argument("--out", default=str(HERE / "fused_poses_lc_cir1.npz"))
    ap.add_argument("--out-extrinsic", default=str(HERE / "extrinsic_lc_cir1.json"))
    ap.add_argument("--per-pair", type=int, default=25)
    ap.add_argument("--per-pair-cross", type=int, default=60)
    ap.add_argument("--smooth", type=int, default=9)
    ap.add_argument("--sigma-t-mm", type=float, default=3.0)
    ap.add_argument("--sigma-r-deg", type=float, default=0.15)
    ap.add_argument("--sigma-z-mm", type=float, default=0.5)
    ap.add_argument("--sigma-logscale", type=float, default=0.05)
    ap.add_argument("--max-nfev", type=int, default=40)
    ap.add_argument("--refine", action="store_true", help="warm-start continuation: skip the coarse passes")
    args = ap.parse_args()

    ft = np.load(args.frame_times)
    tau, names = ft["tau"], ft["names"]
    odom = Odom(args.odom, args.smooth)
    odom_raw = Odom(args.odom, 0)
    v1 = np.load(args.init_poses)
    inside = v1["valid"]
    fidx = np.flatnonzero(inside)
    N = len(fidx)
    remap = -np.ones(len(tau), dtype=int)
    remap[fidx] = np.arange(N)
    rng = np.random.default_rng(0)

    seq = load_matches(args.seq, inside, remap, args.per_pair, max_gap=11, rng=rng)
    lc = load_matches(args.cross, inside, remap, args.per_pair_cross, keep=lambda m: ~m["heldout"], rng=rng)
    ho = load_matches(args.cross, inside, remap, 10 ** 6, keep=lambda m: m["heldout"], rng=rng)
    d = cat(seq, lc)
    is_lc = np.r_[np.zeros(len(seq["a"]), bool), np.ones(len(lc["a"]), bool)]
    print(f"{N} frames | sequential {len(seq['a'])} | loop-closure train {len(lc['a'])} | held-out {len(ho['a'])} "
          f"({len(np.unique(ho['fi'] * 10000 + ho['fj']))} pairs)")

    ie = json.loads(Path(args.init_extrinsic).read_text())
    log_s0 = float(np.log(v1["depth_scale"])) if "depth_scale" in v1.files else 0.0
    g0 = np.r_[R.from_matrix(R_NOMINAL.T @ np.array(ie["R_body_cam"])).as_rotvec(), ie["t_body_cam_m"],
               ie["time_offset_s"], log_s0]
    xp0 = np.c_[R.from_matrix(v1["c2w"][fidx, :3, :3]).as_rotvec(), v1["c2w"][fidx, :3, 3]]
    x = np.r_[xp0.ravel(), g0]

    S = sparsity(d, N)
    w = np.ones(len(d["a"]))
    ap_sched = [(5.0, None), (2.0, 10.0), (1.0, 5.0), (0.7, 3.0)] if not args.refine else [(1.0, 5.0), (0.7, 3.0), (0.7, 3.0)]
    for it, (fs, gate) in enumerate(ap_sched):
        if gate is not None:
            Rwc, cw, g = unpack(x, N)
            w = (err(Rwc, cw, d, np.exp(g[7])) < gate).astype(float)
        sol = least_squares(residual_fn, x, jac_sparsity=S, args=(d, odom, tau[fidx], N, args, w),
                            loss="soft_l1", f_scale=fs, x_scale="jac", max_nfev=args.max_nfev, verbose=0)
        x = sol.x
        Rwc, cw, g = unpack(x, N)
        s = np.exp(g[7])
        e = err(Rwc, cw, d, s)
        eh = err(Rwc, cw, ho, s)
        print(f"pass {it}: seq median {np.median(e[~is_lc & (w > 0)]):.3f}px | LC-train median {np.median(e[is_lc]):.2f}px "
              f"(inl {w[is_lc].mean():.2f}) | HELD-OUT median {np.median(eh):.2f}px | X corr {np.degrees(np.linalg.norm(g[:3])):.2f}deg "
              f"t {np.round(g[3:6] * 1000, 1)}mm dt {g[6] * 1000:.1f}ms s {s:.4f}", flush=True)

    Rwc, cw, g = unpack(x, N)
    s = np.exp(g[7])
    RX = R_NOMINAL @ R.from_rotvec(g[:3]).as_matrix()
    report = dict(seq_inliers=st(err(Rwc, cw, seq, s)[w[~is_lc] > 0]),
                  loopclosure_train=st(err(Rwc, cw, lc, s)), inlier_fraction=float(w.mean()))

    # Held-out cross-pass: every pose source on identical matches (D405 scale 1 except fused_lc)
    stamps = ft["stamps"]

    def lio(times, RXs, tXs, od):
        Rwb, pwb = od(times)
        Rw, c = Rwb @ RXs, np.einsum("nij,j->ni", Rwb, tXs) + pwb
        return Rw[fidx], c[fidx]

    RX1, tX1, dt1 = np.array(ie["R_body_cam"]), np.array(ie["t_body_cam_m"]), ie["time_offset_s"]
    sources = {
        "identity_headerstamps (original pipeline)": (*lio(stamps, np.eye(3), np.zeros(3), odom_raw), 1.0),
        "prev_agent_Rz_headerstamps": (*lio(stamps, R_ZROT, np.zeros(3), odom_raw), 1.0),
        "nominal_concave_headerstamps": (*lio(stamps, R_NOMINAL, np.zeros(3), odom_raw), 1.0),
        "calibX_v1_retimed_rawLIO": (*lio(tau + dt1, RX1, tX1, odom_raw), 1.0),
        "calibX_lc_retimed_rawLIO": (*lio(tau + g[6], RX, g[3:6], odom_raw), 1.0),
        "fused_v1": (v1["c2w"][fidx, :3, :3], v1["c2w"][fidx, :3, 3], 1.0),
        "fused_lc": (Rwc, cw, s),
    }
    report["heldout_crosspass"] = {}
    for nm, (Rw_, c_, s_) in sources.items():
        report["heldout_crosspass"][nm] = st(err(Rw_, c_, ho, s_))
        print(f"  held-out {nm:44s} {report['heldout_crosspass'][nm]}")

    Rwb, pwb = odom(tau[fidx] + g[6])
    dev = np.linalg.norm(cw - (np.einsum("nij,j->ni", Rwb, g[3:6]) + pwb), axis=1) * 1000
    report["fused_vs_LIO_dev_mm"] = dict(median=float(np.median(dev)), p95=float(np.percentile(dev, 95)), max=float(dev.max()))

    c2w = np.tile(np.eye(4), (len(tau), 1, 1))
    c2w[fidx, :3, :3], c2w[fidx, :3, 3] = Rwc, cw
    np.savez(args.out, names=names, tau=tau, c2w=c2w, valid=inside, depth_scale=s)
    out = dict(
        description="T_body_cam from LiDAR-anchored visual BA with forward/return loop closures "
                    "(OpenCV camera -> FAST-LIO2 body/IMU)",
        R_body_cam=RX.tolist(), t_body_cam_m=g[3:6].tolist(), q_body_cam_xyzw=R.from_matrix(RX).as_quat().tolist(),
        camera_axes_in_body=dict(x_cam=RX[:, 0].round(4).tolist(), y_cam=RX[:, 1].round(4).tolist(),
                                 z_cam=RX[:, 2].round(4).tolist()),
        correction_from_nominal_deg=float(np.degrees(np.linalg.norm(g[:3]))),
        time_offset_s=float(g[6]),
        time_offset_note="LIO time = retimed exposure tau (frame_times_cir1.npz) + time_offset_s",
        d405_depth_scale=float(s),
        settings=vars(args), report=report)
    Path(args.out_extrinsic).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("settings", "report")}, indent=2))


if __name__ == "__main__":
    main()
