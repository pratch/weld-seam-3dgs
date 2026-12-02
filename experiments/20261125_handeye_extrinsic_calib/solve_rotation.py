#!/usr/bin/env python3
"""
solve_rotation.py — timing-independent estimate of the camera->body rotation R_X.

Cues (all invariant to per-frame time errors, which only scale along-track magnitudes):
  (a) travel direction : VO camera displacement direction  <->  FAST-LIO body displacement direction
  (b) rotation axis    : VO relative rotation vector        <->  FAST-LIO relative rotation vector
  (c) wall normal      : D405 depth-plane normal (camera)   <->  FAST-LIO centripetal direction (omega x v)

Wahba/Kabsch: find R_X minimising sum_k w_k || a_k - R_X^T b_k ||^2   (a in camera, b in body).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from calibrate_handeye import Odom, R_ZROT, R_NOMINAL, KINV, ROOT

HERE = Path(__file__).parent
DT_GLOBAL = -0.06  # rough camera->LIO offset (direction cues are insensitive to it)


def kabsch_cam_from_body(A, B, w):
    """Return R_X (body<-cam) minimising sum w ||A - R_X^T B||^2, A,B (N,3)."""
    H = (B * w[:, None]).T @ A  # sum w b a^T
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt  # R_X such that b ~ R_X a


def ang(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1, 1)))


def depth_normals(names, step=5):
    """Per-frame plane fit to D405 depth (central region) -> unit normal pointing into the wall (+z-ish)."""
    ddir = ROOT / "preprocess/output/depth/cir1"
    out = {}
    vv, uu = np.mgrid[40:440:4, 120:600:4]
    rays = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], -1) @ KINV.T
    for k in range(0, len(names), step):
        d = cv2.imread(str(ddir / names[k]), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        z = d[vv.ravel(), uu.ravel()].astype(np.float64) * 1e-4
        ok = (z > 0.04) & (z < 0.15)
        if ok.sum() < 2000:
            continue
        P = rays[ok] * z[ok, None]
        c = P.mean(0)
        for _ in range(3):  # robust refit
            _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
            n = Vt[2]
            r = np.abs((P - c) @ n)
            keep = r < max(3 * np.median(r), 5e-4)
            c = P[keep].mean(0)
            P = P[keep]
        out[k] = n if n[2] > 0 else -n
    return out


def main():
    pnp = np.load(HERE / (sys.argv[1] if len(sys.argv) > 1 else "pnp_cir1_long.npz"))
    m = np.load(HERE / "matches_cir1.npz")
    stamps, names = m["stamps"], m["names"]
    odom = Odom(ROOT / "preprocess/output/odometry/cir1/odometry.csv", smooth_win=9)

    i, j = pnp["pair_i"], pnp["pair_j"]
    ok = (stamps[i] + DT_GLOBAL > odom.t[0]) & (stamps[j] + DT_GLOBAL < odom.t[-1]) & (pnp["rmse"] < 1.5)
    i, j, rv, tv = i[ok], j[ok], pnp["rvec"][ok], pnp["tvec"][ok]
    Rw_i, p_i = odom(stamps[i] + DT_GLOBAL)
    Rw_j, p_j = odom(stamps[j] + DT_GLOBAL)

    # camera: pose of cam j expressed in cam i
    Rji = R.from_rotvec(rv).as_matrix()
    c_cam = -np.einsum("nba,nb->na", Rji, tv)                     # -R_ji^T t_ji
    rv_cam = R.from_matrix(np.transpose(Rji, (0, 2, 1))).as_rotvec()  # R_ij = R_ji^T
    # body: pose of body j expressed in body i
    c_body = np.einsum("nba,nb->na", Rw_i, p_j - p_i)
    Rrel_b = np.einsum("nba,nbc->nac", Rw_i, Rw_j)
    rv_body = R.from_matrix(Rrel_b).as_rotvec()

    report = {}
    # (a) translation directions
    mv = (np.linalg.norm(c_cam, axis=1) > 4e-3) & (np.linalg.norm(c_body, axis=1) > 4e-3)
    A_t = c_cam[mv] / np.linalg.norm(c_cam[mv], axis=1, keepdims=True)
    B_t = c_body[mv] / np.linalg.norm(c_body[mv], axis=1, keepdims=True)
    # (b) rotation axes: use pairs with meaningful LIO rotation; weight by angle
    ang_b = np.linalg.norm(rv_body, axis=1)
    mr = ang_b > np.radians(0.5)
    A_r, B_r = rv_cam[mr], rv_body[mr]
    # (c) wall normals
    normals = depth_normals(names)
    ks = np.array(sorted(normals))
    tk = stamps[ks] + DT_GLOBAL
    okn = (tk > odom.t[0] + 1) & (tk < odom.t[-1] - 1)
    ks, tk = ks[okn], tk[okn]
    Rw_k, _ = odom(tk)
    Rw_a, p_a = odom(tk - 0.5)
    Rw_b, p_b = odom(tk + 0.5)
    v_w = (p_b - p_a)
    om_w = R.from_matrix(np.einsum("nab,ncb->nac", Rw_b, Rw_a)).as_rotvec()  # world-frame rotation increment
    n_w = np.cross(om_w, v_w)
    good = (np.linalg.norm(v_w, axis=1) > 0.02) & (np.linalg.norm(om_w, axis=1) > np.radians(0.8))
    n_body = np.einsum("nba,nb->na", Rw_k[good], n_w[good])
    n_body /= np.linalg.norm(n_body, axis=1, keepdims=True)
    # Concave wall (wall_curvature.py): the wall lies AWAY from the centre of curvature,
    # so the camera's into-wall normal corresponds to -(omega x v).
    n_body = -n_body
    A_n = np.array([normals[k] for k in ks[good]])
    B_n = n_body
    print(f"cues: {len(A_t)} translation dirs, {len(A_r)} rotation vecs, {len(A_n)} wall normals")

    # agreement of the trajectory-derived candidate with each cue
    for nm, RX in [("prev_agent_Rz_matrix", R_ZROT), ("nominal_concave", R_NOMINAL)]:
        report[nm] = dict(
            trans_dir_err_deg_median=float(np.median(ang(A_t, B_t @ RX))),
            rot_axis_err_deg_median=float(np.median(ang(A_r, B_r @ RX))),
            normal_err_deg_median=float(np.median(ang(A_n, B_n @ RX))),
        )

    # Solve with each cue combination
    sols = {}
    combos = {
        "trans+rot": (np.r_[A_t, A_r / np.linalg.norm(A_r, axis=1, keepdims=True)],
                      np.r_[B_t, B_r / np.linalg.norm(B_r, axis=1, keepdims=True)],
                      np.r_[np.ones(len(A_t)), np.clip(np.degrees(ang_b[mr]), 0, 3) / 3]),
        "trans+normal": (np.r_[A_t, A_n], np.r_[B_t, B_n], np.r_[np.ones(len(A_t)), np.full(len(A_n), len(A_t) / len(A_n))]),
        "all": (np.r_[A_t, A_r / np.linalg.norm(A_r, axis=1, keepdims=True), A_n],
                np.r_[B_t, B_r / np.linalg.norm(B_r, axis=1, keepdims=True), B_n],
                np.r_[np.ones(len(A_t)), np.clip(np.degrees(ang_b[mr]), 0, 3) / 3, np.full(len(A_n), len(A_t) / len(A_n))]),
    }
    for nm, (A, B, w) in combos.items():
        # robust: iteratively reweight by residual angle
        RX = kabsch_cam_from_body(A, B, w)
        for _ in range(5):
            e = ang(A, B @ RX)
            ww = w * (e < max(3 * np.median(e), 2.0))
            RX = kabsch_cam_from_body(A, B, ww)
        sols[nm] = RX
        report[nm] = dict(
            R_body_cam=RX.round(5).tolist(),
            delta_from_nominal_deg=float(np.degrees(np.linalg.norm(R.from_matrix(R_NOMINAL.T @ RX).as_rotvec()))),
            trans_dir_err_deg_median=float(np.median(ang(A_t, B_t @ RX))),
            rot_axis_err_deg_median=float(np.median(ang(A_r, B_r @ RX))),
            normal_err_deg_median=float(np.median(ang(A_n, B_n @ RX))),
        )
    # spread between solutions = honest uncertainty
    names_s = list(sols)
    report["pairwise_solution_spread_deg"] = {
        f"{a}|{b}": float(np.degrees(np.linalg.norm(R.from_matrix(sols[a].T @ sols[b]).as_rotvec())))
        for ai, a in enumerate(names_s) for b in names_s[ai + 1:]}
    # bootstrap uncertainty for "all"
    A, B, w = combos["all"]
    rng = np.random.default_rng(0)
    RXa = sols["all"]
    bs = []
    for _ in range(200):
        idx = rng.integers(0, len(A), len(A))
        RXb = kabsch_cam_from_body(A[idx], B[idx], w[idx] * (ang(A[idx], B[idx] @ RXa) < 5))
        bs.append(R.from_matrix(RXa.T @ RXb).as_rotvec())
    report["all_bootstrap_std_deg"] = np.degrees(np.std(bs, axis=0)).tolist()
    (HERE / "rotation_solution.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
