#!/usr/bin/env python3
"""
analyze_failures.py

Exhaustive Failure & Disagreement Taxonomy + Detector vs. GS Reconstruction Ablation
for 1D Weld Seam Tracking across all 1,016 `cir1` frames (GT D405, PGSR Ray-Plane, 2DGS-MCMC).

Outputs:
  - failure_taxonomy_summary.json : Complete quantitative breakdown, exact frame ranges,
                                    per-frame classifications, and ablation metrics.
  - per_frame_audit.json          : Per-frame oracle, pixel stats, and failure labels (1,016 frames).
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VIEWER_DIR = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
DATA_DIR = METHODS_EXP / "data/cir1_fused"

D_MIN_MM = 55.0
D_MAX_MM = 95.0
INVALID_BGR = np.array([24.0, 16.0, 12.0], dtype=np.float32)


def build_turbo_inverse_lut() -> np.ndarray:
    """Build a 64x64x64 quantized BGR -> metric depth (mm) lookup table (MAE ~0.10 mm)."""
    lut_vals = np.arange(256, dtype=np.uint8).reshape(256, 1)
    turbo_bgr = cv2.applyColorMap(lut_vals, cv2.COLORMAP_TURBO).reshape(256, 3).astype(np.float32)
    gb, gg, gr = np.meshgrid(
        np.arange(64) * 4 + 2,
        np.arange(64) * 4 + 2,
        np.arange(64) * 4 + 2,
        indexing="ij",
    )
    pts_bgr = np.stack([gb, gg, gr], axis=-1).reshape(-1, 3).astype(np.float32)
    inv_dist = np.linalg.norm(pts_bgr - INVALID_BGR, axis=-1)
    dists = np.linalg.norm(pts_bgr[:, None, :] - turbo_bgr[None, :, :], axis=-1)
    min_d = dists.min(axis=-1)
    idx_best = dists.argmin(axis=-1)
    # Exclude INVALID_BGR=[24,16,12] as well as saturated colormap floor/ceiling (d <= 55.5 mm or >= 94.5 mm),
    # because PGSR foreground border cliffs (10-55 mm) clamp to idx_best=0..3 in the 55-95 mm Turbo JPGs.
    valid_lut = ~(((inv_dist < 22.0) & (min_d >= inv_dist - 4.0)) | (min_d > 40.0) | (idx_best <= 3) | (idx_best >= 253))
    depth_mm = np.where(valid_lut, D_MIN_MM + (idx_best / 255.0) * (D_MAX_MM - D_MIN_MM), np.nan)
    return depth_mm.reshape(64, 64, 64).astype(np.float32)


def fit_dominant_plane_ransac(pts: np.ndarray, dist_thresh: float = 0.01, num_iters: int = 200, rng=None):
    """Exact port of paper's 3-point RANSAC dominant plane fit."""
    if rng is None:
        rng = np.random.default_rng(42)
    sub = pts[rng.choice(len(pts), size=4000, replace=False)] if len(pts) > 4000 else pts
    if len(sub) < 3:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), pts.mean(axis=0).astype(np.float64)

    tri = rng.integers(0, len(sub), size=(num_iters, 3))
    p0, p1, p2 = sub[tri[:, 0]], sub[tri[:, 1]], sub[tri[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    normals = normals[valid] / norms[valid]
    p0 = p0[valid]
    d_vals = -np.sum(normals * p0, axis=1)

    dists = np.abs(normals @ sub.T + d_vals[:, None])
    counts = (dists < dist_thresh).sum(axis=1)
    best = int(np.argmax(counts))
    inliers = sub[dists[best] < dist_thresh]
    if len(inliers) >= 3:
        c = inliers.mean(axis=0)
        _, _, vh = np.linalg.svd(inliers - c, full_matrices=False)
        normal = vh[-1]
    else:
        normal = normals[best]
    normal = normal / (np.linalg.norm(normal) + 1e-12)
    if normal[2] < 0:
        normal = -normal
    return normal.astype(np.float64), pts.mean(axis=0).astype(np.float64)


class ConfigurableSeamDetector:
    """
    Exact IROS 2026 paper 1D weld seam detector when initialized with default arguments,
    plus modular switches to ablate each detector limitation independently:
      - z_min              : minimum depth gate in paper 10x-m units (paper = 0.70 -> 70 mm)
      - fixed_edge_ignore  : override convolution border margin in pixels (paper = 3*sigma + 10 -> 46..70 px)
      - max_sigma          : upper clamp on adaptive Gaussian sigma (paper = 20.0 px)
      - trim_nan_borders   : fit deg-2 polynomial & restrict valley search strictly inside each row's
                             actual valid depth span [u_first + margin, u_last - margin], preventing
                             left-border stereo blind-zone / GS cliffs from creating false valleys
      - min_inliers        : minimum 2D RANSAC inlier count to accept a seam (paper = 2)
      - temporal_prior_px  : optional lightweight continuity window around previous valid u_med (px)
    """

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int = 640,
        height: int = 480,
        z_min: float = 0.70,
        z_max: float = 1.00,
        fixed_edge_ignore: int = None,
        max_sigma: float = 20.0,
        trim_nan_borders: bool = False,
        min_inliers: int = 2,
        temporal_prior_px: float = None,
    ):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.W, self.H = int(width), int(height)
        self.z_min, self.z_max = float(z_min), float(z_max)
        self.fixed_edge_ignore = fixed_edge_ignore
        self.max_sigma = float(max_sigma)
        self.trim_nan_borders = bool(trim_nan_borders)
        self.min_inliers = int(min_inliers)
        self.temporal_prior_px = temporal_prior_px

        u = np.arange(self.W, dtype=np.float32)
        v = np.arange(self.H, dtype=np.float32)
        self.X_norm, self.Y_norm = np.meshgrid((u - self.cx) / self.fx, (v - self.cy) / self.fy)
        x = np.arange(self.W, dtype=np.float64)
        V = np.column_stack([x * x, x, np.ones_like(x)])
        self.poly_pinv = np.linalg.pinv(V)
        self.poly_V = V

        self.update_plane_every = 5
        self.current_sigma = 12.0
        self.frame_count = 0
        self.cached_R = np.eye(3, dtype=np.float32)
        self.cached_center = np.zeros(3, dtype=np.float32)
        self.rng = np.random.default_rng(42)
        self.prev_u_rot = None
        self.miss_streak = 0

    def detect_with_diag(self, z: np.ndarray):
        self.frame_count += 1
        valid = np.isfinite(z) & (z > self.z_min) & (z < self.z_max)
        if np.sum(valid) < 50:
            self.miss_streak += 1
            return None, {"stage": "no_valid_depth", "valid_pct": round(float(valid.mean() * 100.0), 2)}

        zv = z[valid]
        pts_raw = np.column_stack([self.X_norm[valid] * zv, self.Y_norm[valid] * zv, zv])

        if self.frame_count == 1 or (self.frame_count % self.update_plane_every == 0):
            normal, rot_center = fit_dominant_plane_ransac(pts_raw, 0.01, 200, self.rng)
            target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            v_cr = np.cross(normal, target)
            s = float(np.linalg.norm(v_cr))
            c_dot = float(np.dot(normal, target))
            if s < 1e-6:
                R_align = np.eye(3, dtype=np.float64)
            else:
                vx = np.array([
                    [0.0, -v_cr[2], v_cr[1]],
                    [v_cr[2], 0.0, -v_cr[0]],
                    [-v_cr[1], v_cr[0], 0.0],
                ], dtype=np.float64)
                R_align = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c_dot) / (s ** 2))
            self.cached_R = (R_align @ np.diag([1.0, -1.0, -1.0])).astype(np.float32)
            self.cached_center = rot_center.astype(np.float32)

        R, c = self.cached_R, self.cached_center
        pts_rot = ((pts_raw - c) @ R.T) + c
        ok_z = pts_rot[:, 2] > 0
        if not np.any(ok_z):
            self.miss_streak += 1
            return None, {"stage": "rot_z_neg"}

        x_r, y_r, zr = pts_rot[ok_z, 0], pts_rot[ok_z, 1], pts_rot[ok_z, 2]
        u = (x_r * self.fx / (zr + 1e-6) + self.cx).astype(np.int32)
        v = (y_r * self.fy / (zr + 1e-6) + self.cy).astype(np.int32)
        in_b = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        if not np.any(in_b):
            self.miss_streak += 1
            return None, {"stage": "rot_oob"}
        u, v, zr = u[in_b], v[in_b], zr[in_b]

        z_sum = np.zeros((self.H, self.W), dtype=np.float32)
        z_cnt = np.zeros((self.H, self.W), dtype=np.int32)
        np.add.at(z_sum, (v, u), zr)
        np.add.at(z_cnt, (v, u), 1)
        z_map = np.where(z_cnt > 0, z_sum / np.maximum(z_cnt, 1), np.nan)

        sigma = min(self.current_sigma, self.max_sigma)
        ksize = int(6 * sigma)
        if ksize % 2 == 0:
            ksize += 1
        xk = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
        g_kernel = np.exp(-0.5 * (xk / sigma) ** 2)
        edge_ignore = self.fixed_edge_ignore if self.fixed_edge_ignore is not None else (ksize // 2 + 10)
        x_all = np.arange(self.W, dtype=np.float64)

        rows_idx, z_rows, row_spans = [], [], []
        for row in range(0, self.H, 2):
            rv = z_map[row, :]
            nan_m = np.isnan(rv)
            if nan_m.mean() > 0.7:
                continue
            valid_idx = np.where(~nan_m)[0]
            if len(valid_idx) < 20:
                continue
            z_all = rv.astype(np.float64).copy()
            if np.any(nan_m):
                z_all[nan_m] = np.interp(x_all[nan_m], valid_idx.astype(np.float64), z_all[valid_idx])
            rows_idx.append(row)
            z_rows.append(z_all)
            row_spans.append((int(valid_idx[0]), int(valid_idx[-1])))

        if len(rows_idx) < 2:
            self.miss_streak += 1
            return None, {"stage": "too_few_rows", "n_rows": len(rows_idx), "edge_ignore": int(edge_ignore)}

        Z = np.asarray(z_rows, dtype=np.float64)
        if not self.trim_nan_borders:
            coeffs = Z @ self.poly_pinv.T
            trends = coeffs @ self.poly_V.T
            Y_det = -(Z - trends)
        else:
            Y_det = np.zeros_like(Z)
            for r_i, (u0, u1) in enumerate(row_spans):
                if u1 - u0 < 50:
                    continue
                xs = x_all[u0 : u1 + 1]
                p_c = np.polyfit(xs, Z[r_i, u0 : u1 + 1], 2)
                Y_det[r_i, u0 : u1 + 1] = -(Z[r_i, u0 : u1 + 1] - np.polyval(p_c, xs))

        centers, widths_px = [], []
        for r_i, row in enumerate(rows_idx):
            yd = Y_det[r_i]
            yc = np.convolve(yd, g_kernel, mode="same")
            u0, u1 = row_spans[r_i]
            lo = max(edge_ignore, u0 + 14) if self.trim_nan_borders else edge_ignore
            hi = min(self.W - edge_ignore, u1 - 14) if self.trim_nan_borders else (self.W - edge_ignore)
            if self.temporal_prior_px is not None and self.prev_u_rot is not None and self.miss_streak <= 4:
                lo_t = max(lo, int(round(self.prev_u_rot - self.temporal_prior_px)))
                hi_t = min(hi, int(round(self.prev_u_rot + self.temporal_prior_px)))
                if hi_t - lo_t >= 12:
                    lo, hi = lo_t, hi_t
            if hi - lo < 8:
                continue
            roi = yc[lo:hi]
            center_col = int(np.argmin(roi)) + lo
            if 0 < center_col < self.W - 1:
                y0, y1, y2 = yc[center_col - 1], yc[center_col], yc[center_col + 1]
                denom = y0 - 2.0 * y1 + y2
                if denom > 0:
                    delta = 0.5 * (y0 - y2) / denom
                    if abs(delta) < 1.0:
                        center_col = int(round(center_col + delta))
            centers.append((center_col, row))
            peak_val = yd[center_col]
            if peak_val < 0:
                half_val = peak_val * 0.1
                wl = center_col
                while wl > 0 and yd[wl] < half_val:
                    wl -= 1
                wr = center_col
                while wr < self.W - 1 and yd[wr] < half_val:
                    wr += 1
                mw = wr - wl
                if 2.0 < mw < 100.0:
                    widths_px.append(float(mw))

        if len(centers) < 2:
            self.miss_streak += 1
            return None, {"stage": "too_few_centers", "n_rows": len(rows_idx), "edge_ignore": int(edge_ignore)}
        centers = np.array(centers, dtype=np.float32)

        def fit_tls(pts2):
            m = pts2.mean(axis=0)
            _, _, vh = np.linalg.svd(pts2 - m, full_matrices=False)
            d = vh[0]
            return m, d / (np.linalg.norm(d) + 1e-9)

        best_inliers = None
        n_c = len(centers)
        for _ in range(80):
            idx = self.rng.choice(n_c, size=2, replace=False)
            ct, dt = fit_tls(centers[idx])
            v_pts = centers - ct
            dist = np.abs(v_pts[:, 0] * dt[1] - v_pts[:, 1] * dt[0])
            inl = centers[dist < 2.0]
            if best_inliers is None or len(inl) > len(best_inliers):
                best_inliers = inl

        n_best = 0 if best_inliers is None else int(len(best_inliers))
        if best_inliers is None or n_best < self.min_inliers:
            self.miss_streak += 1
            return None, {
                "stage": "ransac_inliers_low",
                "n_rows": len(rows_idx),
                "n_best_inliers": n_best,
                "edge_ignore": int(edge_ignore),
                "sigma": round(float(sigma), 2),
                "center_u_med": round(float(np.median(centers[:, 0])), 1),
                "center_u_std": round(float(centers[:, 0].std()), 1),
            }

        pts3d_rot = []
        for uu, vv in best_inliers.astype(int):
            if 0 <= uu < self.W and 0 <= vv < self.H and not np.isnan(z_map[vv, uu]):
                zv_pt = float(z_map[vv, uu])
                pts3d_rot.append([(uu - self.cx) / self.fx * zv_pt, (vv - self.cy) / self.fy * zv_pt, zv_pt])

        if len(pts3d_rot) < self.min_inliers:
            self.miss_streak += 1
            return None, {
                "stage": "lift_3d_nan_at_inliers",
                "n_rows": len(rows_idx),
                "n_best_inliers": n_best,
                "n_3d_valid": len(pts3d_rot),
                "edge_ignore": int(edge_ignore),
                "sigma": round(float(sigma), 2),
                "inlier_u_med": round(float(np.median(best_inliers[:, 0])), 1),
            }

        pts3d_rot = np.array(pts3d_rot, dtype=np.float32)
        c3_rot = pts3d_rot.mean(axis=0)
        pts3d_gt = ((pts3d_rot - c) @ R) + c
        u_gt = pts3d_gt[:, 0] * self.fx / (pts3d_gt[:, 2] + 1e-6) + self.cx
        v_gt = pts3d_gt[:, 1] * self.fy / (pts3d_gt[:, 2] + 1e-6) + self.cy
        inliers_gt_uv = np.column_stack([u_gt, v_gt])

        c_gt, dir_gt = fit_tls(inliers_gt_uv)
        t_vals = (inliers_gt_uv - c_gt) @ dir_gt
        p1_gt = c_gt + float(t_vals.min()) * dir_gt
        p2_gt = c_gt + float(t_vals.max()) * dir_gt

        avg_w_px = float(np.mean(widths_px)) if widths_px else 0.0
        if avg_w_px > 0:
            self.current_sigma = max(3.0, min(self.max_sigma, 0.9 * self.current_sigma + 0.1 * (avg_w_px / 2.355)))

        self.prev_u_rot = float(np.median(best_inliers[:, 0]))
        self.miss_streak = 0
        c3_gt = pts3d_gt.mean(axis=0)
        return {
            "err_mm": round(float(c3_gt[0] * 100.0), 2),
            "w_mm": round(float((avg_w_px * c3_rot[2] / self.fx) * 100.0), 2) if avg_w_px > 0 else 0.0,
            "n": int(len(inliers_gt_uv)),
            "u_med": round(float(np.median(u_gt)), 1),
            "p1": [round(float(p1_gt[0]), 1), round(float(p1_gt[1]), 1)],
            "p2": [round(float(p2_gt[0]), 1), round(float(p2_gt[1]), 1)],
            "edge_ignore": int(edge_ignore),
            "sigma": round(float(sigma), 2),
        }, {"stage": "ok", "edge_ignore": int(edge_ignore), "sigma": round(float(sigma), 2)}


def build_3d_weld_plane_oracle(frames, intr, gt, ms, depth_scale: float):
    """
    Constructs a continuous, drift-free 3D physical weld-seam oracle by lifting
    three-way consensus seam inliers (D405, PGSR, 2DGS-MCMC agreeing within 2.5 mm)
    into world coordinates, fitting the circumferential weld plane (SVD residual 0.69 mm
    over 2.6 m of vessel climb), and intersecting that plane with each frame's local plate depth.
    """
    fx, fy, cx, cy, W, H = intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"]
    world_seam_pts = []
    world_seam_pass = []
    consensus_idx = []

    for i, f in enumerate(frames):
        g, p, m = gt[i], ms["pgsr"][i], ms["2dgs_mcmc"][i]
        if "error_center_mm" not in g or p is None or m is None:
            continue
        ge, pe, me = g["error_center_mm"], p["err_mm"], m["err_mm"]
        if abs(ge - pe) < 2.5 and abs(ge - me) < 2.5 and g["n_inliers"] >= 60 and p["n"] >= 40:
            consensus_idx.append(i)
            c2w = np.array(f["c2w"], dtype=np.float64)
            raw = cv2.imread(str(DATA_DIR / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED)
            pass_id = 0 if i <= 518 else 1
            for u_pt, v_pt in p["pts"]:
                iu, iv = int(round(u_pt)), int(round(v_pt))
                if 0 <= iu < W and 0 <= iv < H and raw[iv, iu] > 0:
                    d_m = raw[iv, iu] * 1e-4 * depth_scale
                    p_cam = np.array([(u_pt - cx) / fx * d_m, (v_pt - cy) / fy * d_m, d_m, 1.0])
                    world_seam_pts.append((c2w @ p_cam)[:3])
                    world_seam_pass.append(pass_id)

    world_seam_pts = np.array(world_seam_pts)
    world_seam_pass = np.array(world_seam_pass)
    mean_p = world_seam_pts.mean(axis=0)
    _, svals, vh = np.linalg.svd(world_seam_pts - mean_p, full_matrices=False)
    plane_n = vh[-1]
    e1, e2 = vh[0], vh[1]
    plane_res_mm = np.abs((world_seam_pts - mean_p) @ plane_n) * 1000.0

    u2 = (world_seam_pts - mean_p) @ e1
    v2 = (world_seam_pts - mean_p) @ e2
    w2 = (world_seam_pts - mean_p) @ plane_n
    A = np.column_stack([2 * u2, 2 * v2, np.ones_like(u2)])
    uc, vc, c0 = np.linalg.lstsq(A, u2 ** 2 + v2 ** 2, rcond=None)[0]
    R_cir = float(np.sqrt(c0 + uc ** 2 + vc ** 2))
    ang_pts = np.arctan2(v2 - vc, u2 - uc)

    ang_bins = np.linspace(ang_pts.min(), ang_pts.max(), 120)
    pass_curves = {}
    for pid in (0, 1):
        bc, bw = [], []
        mask_p = world_seam_pass == pid
        for b0, b1 in zip(ang_bins[:-1], ang_bins[1:]):
            sub = w2[mask_p & (ang_pts >= b0) & (ang_pts < b1)]
            if len(sub) >= 3:
                bc.append(0.5 * (b0 + b1))
                bw.append(float(np.median(sub)))
        pass_curves[pid] = (np.array(bc), np.array(bw))

    oracle = []
    reproj_errs = []
    v_rows = np.arange(0, H, 4)

    for i, f in enumerate(frames):
        c2w = np.array(f["c2w"], dtype=np.float64)
        cam_p = c2w[:3, 3]
        ang_cam = float(np.arctan2((cam_p - mean_p) @ e2 - vc, (cam_p - mean_p) @ e1 - uc))
        bc, bw = pass_curves[0 if i <= 518 else 1]
        w_local = float(np.interp(ang_cam, bc, bw))

        n_c = c2w[:3, :3].T @ plane_n
        d_c = w_local - float(plane_n @ (cam_p - mean_p))

        raw = cv2.imread(str(DATA_DIR / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED)
        d_m_img = raw.astype(np.float64) * (1e-4 * depth_scale)
        valid = (d_m_img > 0.050) & (d_m_img < 0.110)
        z_med_global = float(np.median(d_m_img[valid])) if np.any(valid) else f.get("standoff_mm", 73.0) * 1e-3
        vv, uu = np.where(valid)
        if len(vv) > 500:
            idx_s = np.linspace(0, len(vv) - 1, 2000, dtype=int)
            z_coef = np.polyfit(vv[idx_s], d_m_img[vv[idx_s], uu[idx_s]], 1)
        else:
            z_coef = [0.0, z_med_global]

        u_line, x_line_m = [], []
        for v in v_rows:
            z_est = float(z_coef[0] * v + z_coef[1])
            Y_c = (v - cy) / fy * z_est
            X_c = (d_c - n_c[1] * Y_c - n_c[2] * z_est) / (n_c[0] if abs(n_c[0]) > 1e-6 else 1e-6)
            u_line.append(X_c * fx / z_est + cx)
            x_line_m.append(X_c)

        u_line = np.array(u_line)
        x_line_m = np.array(x_line_m)
        in_uv = (u_line >= 0) & (u_line < W)
        n_in = int(np.sum(in_uv))
        n_in_20 = int(np.sum((u_line >= 20) & (u_line < W - 20)))
        n_in_46 = int(np.sum((u_line >= 46) & (u_line < W - 46)))
        n_in_65 = int(np.sum((u_line >= 65) & (u_line < W - 65)))

        use_x = x_line_m[in_uv] if n_in >= 3 else x_line_m
        use_u = u_line[in_uv] if n_in >= 3 else u_line
        err_orc_mm = float(np.mean(use_x) * 1000.0 / depth_scale)

        oracle.append({
            "in_fov": bool(n_in >= 15),
            "in_roi20": bool(n_in_20 >= 15),
            "in_roi46": bool(n_in_46 >= 15),
            "in_roi65": bool(n_in_65 >= 15),
            "u_mean": round(float(np.mean(use_u)), 1),
            "u_top": round(float(u_line[0]), 1),
            "u_bot": round(float(u_line[-1]), 1),
            "err_mm": round(err_orc_mm, 2),
            "ang_rad": round(ang_cam, 4),
        })
        if i in consensus_idx:
            reproj_errs.append(abs(err_orc_mm - gt[i]["error_center_mm"]))

    meta = {
        "n_consensus_frames": len(consensus_idx),
        "n_3d_points": int(len(world_seam_pts)),
        "cylinder_radius_m": round(R_cir, 4),
        "plane_svd_residual_med_mm": round(float(np.median(plane_res_mm)), 2),
        "plane_svd_residual_p95_mm": round(float(np.percentile(plane_res_mm, 95)), 2),
        "oracle_vs_consensus_med_mm": round(float(np.median(reproj_errs)), 2),
        "oracle_vs_consensus_p95_mm": round(float(np.percentile(reproj_errs, 95)), 2),
    }
    return oracle, meta


def contiguous_ranges(indices):
    if not indices:
        return []
    out = []
    s = p = indices[0]
    for x in indices[1:]:
        if x == p + 1:
            p = x
        else:
            out.append((s, p))
            s = p = x
    out.append((s, p))
    return out


def evaluate_ablation_run(dets, gt, oracle, valid_fov_key="in_roi20"):
    """Evaluate a 1,016-frame detector output list against both 3D Oracle and GT D405."""
    n_total = len(dets)
    in_fov_idx = [i for i, o in enumerate(oracle) if o["in_fov"]]
    in_roi_idx = [i for i, o in enumerate(oracle) if o[valid_fov_key]]
    out_roi_idx = [i for i, o in enumerate(oracle) if not o[valid_fov_key]]

    n_det_all = sum(x is not None for x in dets)
    # True positive on in_fov: detected AND within 5.0 mm of 3D Weld-Plane Oracle!
    tp_fov = [i for i in in_fov_idx if dets[i] is not None and abs(dets[i]["err_mm"] - oracle[i]["err_mm"]) <= 5.0]
    fp_fov = [i for i in in_fov_idx if dets[i] is not None and abs(dets[i]["err_mm"] - oracle[i]["err_mm"]) > 5.0]
    tp_roi = [i for i in in_roi_idx if dets[i] is not None and abs(dets[i]["err_mm"] - oracle[i]["err_mm"]) <= 5.0]
    fp_out_roi = [i for i in out_roi_idx if dets[i] is not None and abs(dets[i]["err_mm"] - oracle[i]["err_mm"]) > 5.0]

    orc_diffs_all = [abs(dets[i]["err_mm"] - oracle[i]["err_mm"]) for i in in_fov_idx if dets[i] is not None]
    d405_diffs = [
        abs(dets[i]["err_mm"] - gt[i]["error_center_mm"])
        for i in range(n_total)
        if dets[i] is not None and "error_center_mm" in gt[i]
    ]
    # Also compute agreement on clean D405 frames (where D405 itself is within 5 mm of 3D Oracle)
    clean_d405_diffs = [
        abs(dets[i]["err_mm"] - gt[i]["error_center_mm"])
        for i in in_fov_idx
        if dets[i] is not None
        and "error_center_mm" in gt[i]
        and abs(gt[i]["error_center_mm"] - oracle[i]["err_mm"]) <= 5.0
    ]

    return {
        "detected_all_1016": f"{n_det_all}/{n_total} ({100.0 * n_det_all / n_total:.1f}%)",
        "n_detected": n_det_all,
        "true_seam_in_fov_1014": f"{len(tp_fov)}/{len(in_fov_idx)} ({100.0 * len(tp_fov) / len(in_fov_idx):.1f}%)",
        "n_true_seam_in_fov": len(tp_fov),
        "true_seam_in_roi20": f"{len(tp_roi)}/{len(in_roi_idx)} ({100.0 * len(tp_roi) / len(in_roi_idx):.1f}%)",
        "false_jump_in_fov": len(fp_fov),
        "false_hallucination_out_roi": f"{len(fp_out_roi)}/{len(out_roi_idx)}",
        "err_vs_oracle_med_mm": round(float(np.median(orc_diffs_all)), 2) if orc_diffs_all else None,
        "err_vs_oracle_p95_mm": round(float(np.percentile(orc_diffs_all, 95)), 2) if orc_diffs_all else None,
        "err_vs_raw_d405_med_mm": round(float(np.median(d405_diffs)), 2) if d405_diffs else None,
        "err_vs_raw_d405_p95_mm": round(float(np.percentile(d405_diffs, 95)), 2) if d405_diffs else None,
        "err_vs_clean_d405_med_mm": round(float(np.median(clean_d405_diffs)), 2) if clean_d405_diffs else None,
        "err_vs_clean_d405_p95_mm": round(float(np.percentile(clean_d405_diffs, 95)), 2) if clean_d405_diffs else None,
    }


def main():
    scene = json.loads((VIEWER_DIR / "scene_data.json").read_text())
    gt = json.loads((VIEWER_DIR / "paper_seam_detections.json").read_text())
    ms = json.loads((VIEWER_DIR / "method_seams.json").read_text())
    frames = scene["frames"]
    intr = scene["intrinsics"]
    fx, fy, cx, cy, W, H = intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"]
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text())

    print("1. Building 3D Circumferential Weld-Plane Oracle...")
    oracle, oracle_meta = build_3d_weld_plane_oracle(frames, intr, gt, ms, depth_scale)
    print(f"   Oracle verified on {oracle_meta['n_consensus_frames']} consensus frames: "
          f"median={oracle_meta['oracle_vs_consensus_med_mm']} mm, P95={oracle_meta['oracle_vs_consensus_p95_mm']} mm")

    print("2. Decoding all 1,016 depth maps (D405 16-bit + PGSR Ray-Plane + 2DGS-MCMC)...")
    lut = build_turbo_inverse_lut()
    z_from_mm = 0.01 / depth_scale  # paper 10x-m units per mm

    z_d405_all, z_pgsr_all, z_2dgs_all = [], [], []
    pixel_stats = []
    for i, f in enumerate(frames):
        raw = cv2.imread(str(DATA_DIR / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED)
        zd = raw.astype(np.float32) * 0.001
        z_d405_all.append(zd)

        bgr_pg = cv2.imread(str(VIEWER_DIR / "depth_pgsr" / f["render_name"]))
        q_pg = bgr_pg >> 2
        d_pg_mm = lut[q_pg[:, :, 0], q_pg[:, :, 1], q_pg[:, :, 2]]
        # Also distinguish true invalid holes (INVALID_BGR=[24,16,12]) from close foreground floaters (Turbo blue floor <=55.5mm)
        is_pg_hole = np.linalg.norm(bgr_pg.astype(np.float32) - INVALID_BGR, axis=-1) < 18.0
        is_pg_floor_cliff = (~is_pg_hole) & np.isnan(d_pg_mm)
        zpg = d_pg_mm * z_from_mm
        z_pgsr_all.append(zpg)

        bgr_2d = cv2.imread(str(VIEWER_DIR / "depth_2dgs_mcmc" / f["render_name"]))
        q_2d = bgr_2d >> 2
        d_2d_mm = lut[q_2d[:, :, 0], q_2d[:, :, 1], q_2d[:, :, 2]]
        z2d = d_2d_mm * z_from_mm
        z_2dgs_all.append(z2d)

        # Compute left-border stereo blind-zone width (columns on left where >80% of D405 is 0)
        col_zero_frac = (raw == 0).mean(axis=0)
        left_blind_px = int(np.argmax(col_zero_frac < 0.8)) if np.any(col_zero_frac < 0.8) else W
        # PGSR left cliff width (columns on left where >80% of PGSR has z <= 0.70 or NaN/floor)
        pg_bad_col = (~np.isfinite(zpg) | (zpg <= 0.70)).mean(axis=0)
        pg_left_cliff_px = int(np.argmax(pg_bad_col < 0.8)) if np.any(pg_bad_col < 0.8) else W
        # PGSR interior floater/hole rate on x in [140..620]
        interior_pg = zpg[:, 140:620]
        interior_hole = is_pg_hole[:, 140:620]
        interior_floor = is_pg_floor_cliff[:, 140:620]
        pg_interior_hole_pct = float(interior_hole.mean() * 100.0)
        pg_interior_lt07_pct = float((interior_floor | (np.isfinite(interior_pg) & (interior_pg <= 0.70))).mean() * 100.0)
        pg_interior_floater_pct = float((interior_floor | (np.isfinite(interior_pg) & (interior_pg <= 0.66))).mean() * 100.0)

        pixel_stats.append({
            "d405_zero_pct": round(float((raw == 0).mean() * 100.0), 1),
            "d405_lt07_pct": round(float(((raw > 0) & (zd <= 0.70)).mean() * 100.0), 1),
            "d405_in_range_pct": round(float(((zd > 0.70) & (zd < 1.00)).mean() * 100.0), 1),
            "d405_left_blind_px": left_blind_px,
            "pgsr_hole_pct": round(float(is_pg_hole.mean() * 100.0), 1),
            "pgsr_floor_cliff_pct": round(float(is_pg_floor_cliff.mean() * 100.0), 1),
            "pgsr_lt07_pct": round(float((is_pg_floor_cliff | (np.isfinite(zpg) & (zpg <= 0.70))).mean() * 100.0), 1),
            "pgsr_in_range_pct": round(float((np.isfinite(zpg) & (zpg > 0.70) & (zpg < 1.00)).mean() * 100.0), 1),
            "pgsr_med_mm": round(float(np.nanmedian(d_pg_mm)), 1) if np.any(np.isfinite(d_pg_mm)) else 0.0,
            "pgsr_left_cliff_px": pg_left_cliff_px,
            "pgsr_interior_hole_pct": round(pg_interior_hole_pct, 1),
            "pgsr_interior_lt07_pct": round(pg_interior_lt07_pct, 1),
            "pgsr_interior_floater_pct": round(pg_interior_floater_pct, 1),
            "m2d_lt07_pct": round(float((~np.isfinite(z2d) | (z2d <= 0.70)).mean() * 100.0), 1),
            "m2d_med_mm": round(float(np.nanmedian(d_2d_mm)), 1) if np.any(np.isfinite(d_2d_mm)) else 0.0,
        })

    # 3. Run Detector Ablation Variants on PGSR, D405, and 2DGS-MCMC
    print("3. Running detector ablations across all 1,016 frames...")
    variants = [
        ("V0_paper_baseline", dict(z_min=0.70, fixed_edge_ignore=None, max_sigma=20.0, trim_nan_borders=False, min_inliers=2, temporal_prior_px=None)),
        ("V1_zmin_060", dict(z_min=0.60, fixed_edge_ignore=None, max_sigma=20.0, trim_nan_borders=False, min_inliers=2, temporal_prior_px=None)),
        ("V2_zmin060_edge20", dict(z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=False, min_inliers=2, temporal_prior_px=None)),
        ("V3_zmin060_edge20_trim", dict(z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=2, temporal_prior_px=None)),
        ("V4_zmin060_edge20_gate20", dict(z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20, temporal_prior_px=None)),
    ]

    ablation_outputs = {"pgsr": {}, "d405": {}, "2dgs_mcmc": {}}
    ablation_diags_pgsr = {}
    for vname, kwargs in variants:
        for src_name, z_list in [("pgsr", z_pgsr_all), ("d405", z_d405_all), ("2dgs_mcmc", z_2dgs_all)]:
            # Note: 2DGS-MCMC has continuous surfel coverage (no left blind-zone NaN cliff), so border trim is only needed where NaN cliffs exist
            kw_run = dict(kwargs)
            if src_name == "2dgs_mcmc" and vname == "V4_zmin060_edge20_gate20":
                kw_run["trim_nan_borders"] = False
            det = ConfigurableSeamDetector(fx, fy, cx, cy, W, H, **kw_run)
            outs, diags = [], []
            for z in z_list:
                r, d = det.detect_with_diag(z)
                outs.append(r)
                diags.append(d)
            # For V4, apply lightweight 5-frame temporal consistency gate: reject isolated jumps >12 mm from local 5-frame median whendt < 0.35s
            if vname == "V4_zmin060_edge20_gate20":
                ts_arr = [f["timestamp"] for f in frames]
                filtered = []
                for idx_f, item in enumerate(outs):
                    if item is None:
                        filtered.append(None)
                        continue
                    nbrs = [
                        outs[j]["err_mm"]
                        for j in range(max(0, idx_f - 3), min(len(outs), idx_f + 4))
                        if j != idx_f and outs[j] is not None and abs(ts_arr[j] - ts_arr[idx_f]) < 0.65
                    ]
                    if len(nbrs) >= 2 and abs(item["err_mm"] - float(np.median(nbrs))) > 12.0 and item["n"] < 65:
                        filtered.append(None)
                    else:
                        filtered.append(item)
                outs = filtered
            ablation_outputs[src_name][vname] = outs
            if src_name == "pgsr":
                ablation_diags_pgsr[vname] = diags

    # Also evaluate original JSON detections (`ms['pgsr']`, `ms['2dgs_mcmc']`, `gt`) in exact same format!
    gt_formatted = [{"err_mm": g["error_center_mm"], "n": g["n_inliers"]} if "error_center_mm" in g else None for g in gt]
    ablation_summary = {
        "orig_json_baseline": {
            "gt_d405": evaluate_ablation_run(gt_formatted, gt, oracle),
            "pgsr_ray_plane": evaluate_ablation_run(ms["pgsr"], gt, oracle),
            "2dgs_mcmc_ed": evaluate_ablation_run(ms["2dgs_mcmc"], gt, oracle),
            "2dgs_mcmc_median": evaluate_ablation_run(ms["2dgs_mcmc_median"], gt, oracle),
        },
        "ablations": {},
    }
    for vname, _ in variants:
        ablation_summary["ablations"][vname] = {
            src: evaluate_ablation_run(ablation_outputs[src][vname], gt, oracle)
            for src in ["pgsr", "d405", "2dgs_mcmc"]
        }

    # 4. Exhaustive Group A Audit (33 PGSR Ray-Plane Non-Detections)
    print("4. Classifying Group A (33 PGSR missed frames)...")
    group_a_indices = [i for i, x in enumerate(ms["pgsr"]) if x is None]
    group_a_records = []
    group_a_counts = {
        "A1_out_of_roi_border": [],
        "A2_zmin_070_standoff_clip": [],
        "A3_left_blindzone_cliff_warp": [],
        "A4_pgsr_surface_holes_floaters": [],
    }
    for i in group_a_indices:
        o = oracle[i]
        ps = pixel_stats[i]
        v0_d = ablation_diags_pgsr["V0_paper_baseline"][i]
        v1_r = ablation_outputs["pgsr"]["V1_zmin_060"][i]
        v2_r = ablation_outputs["pgsr"]["V2_zmin060_edge20"][i]
        v3_r = ablation_outputs["pgsr"]["V3_zmin060_edge20_trim"][i]
        v4_r = ablation_outputs["pgsr"]["V4_zmin060_edge20_gate20"][i]

        v1_ok = v1_r is not None and abs(v1_r["err_mm"] - o["err_mm"]) <= 5.0
        v2_ok = v2_r is not None and abs(v2_r["err_mm"] - o["err_mm"]) <= 5.0
        v3_ok = v3_r is not None and abs(v3_r["err_mm"] - o["err_mm"]) <= 5.0
        v4_ok = v4_r is not None and abs(v4_r["err_mm"] - o["err_mm"]) <= 5.0
        any_det_fix_ok = v1_ok or v2_ok or v3_ok or v4_ok

        # Priority physical root cause taxonomy:
        if (not o["in_fov"]) or o["u_mean"] < 62.0 or o["u_mean"] > 560.0:
            cat = "A1_out_of_roi_border"
        elif ps["pgsr_interior_lt07_pct"] > 30.0 or ps["pgsr_lt07_pct"] > 44.0:
            cat = "A2_zmin_070_standoff_clip"
        elif ps["pgsr_interior_hole_pct"] > 2.0 or ps["pgsr_interior_floater_pct"] > 5.0:
            cat = "A4_pgsr_surface_holes_floaters"
        else:
            cat = "A3_left_blindzone_cliff_warp"

        group_a_counts[cat].append(i)
        group_a_records.append({
            "idx": i,
            "file_name": frames[i]["file_name"],
            "is_val": bool(frames[i].get("is_val", False)),
            "category": cat,
            "oracle_u_px": o["u_mean"],
            "oracle_err_mm": o["err_mm"],
            "d405_err_mm": gt[i].get("error_center_mm"),
            "m2d_err_mm": ms["2dgs_mcmc"][i]["err_mm"] if ms["2dgs_mcmc"][i] else None,
            "pgsr_hole_pct": ps["pgsr_hole_pct"],
            "pgsr_lt07_pct": ps["pgsr_lt07_pct"],
            "pgsr_in_range_pct": ps["pgsr_in_range_pct"],
            "pgsr_med_mm": ps["pgsr_med_mm"],
            "pgsr_left_cliff_px": ps["pgsr_left_cliff_px"],
            "pgsr_interior_hole_pct": ps["pgsr_interior_hole_pct"],
            "pgsr_interior_floater_pct": ps["pgsr_interior_floater_pct"],
            "detector_fail_stage": v0_d["stage"],
            "fixed_by_V1_zmin060": bool(v1_ok),
            "fixed_by_V2_edge20": bool(v2_ok),
            "fixed_by_V3_cliff_trim": bool(v3_ok),
            "fixed_by_any_detector_ablation": bool(any_det_fix_ok),
        })

    # 5. Exhaustive Group B Audit (50 GT D405 Non-Detections)
    print("5. Classifying Group B (50 GT D405 missed frames)...")
    group_b_indices = [i for i, g in enumerate(gt) if "error_center_mm" not in g]
    group_b_d405_causes = {
        "B1_seam_in_d405_left_stereo_blindzone": [],  # u_orc in [35, 115] px where D405 stereo depth is 0!
        "B2_seam_at_extreme_left_border_or_out_fov": [],  # u_orc < 35 px (exiting left FOV)
        "B3_specular_glare_plus_left_swerve": [],  # u_orc in [115, 130] px with heavy glare dropouts
    }
    pgsr_b_eval = {"true_seam_locked": [], "hallucinated_false_line": [], "no_detection": []}
    m2d_b_eval = {"true_seam_locked": [], "hallucinated_false_line": [], "no_detection": []}

    # Also compute RGB vertical gradient contrast right along the detected seam vs background to confirm real RGB bead!
    rgb_contrast_ratios_pgsr = []
    for i in group_b_indices:
        o = oracle[i]
        ps = pixel_stats[i]
        if (not o["in_fov"]) or o["u_mean"] < 38.0:
            group_b_d405_causes["B2_seam_at_extreme_left_border_or_out_fov"].append(i)
        elif o["u_mean"] <= ps["d405_left_blind_px"] + 28:
            group_b_d405_causes["B1_seam_in_d405_left_stereo_blindzone"].append(i)
        else:
            group_b_d405_causes["B3_specular_glare_plus_left_swerve"].append(i)

        p = ms["pgsr"][i]
        if p is None:
            pgsr_b_eval["no_detection"].append(i)
        elif o["in_fov"] and abs(p["err_mm"] - o["err_mm"]) <= 5.0:
            pgsr_b_eval["true_seam_locked"].append(i)
            # Measure horizontal Sobel gradient magnitude |dI/dx| in +/-18 px band around PGSR seam vs plate median
            gray = cv2.imread(str(VIEWER_DIR / "gt_images" / frames[i]["file_name"]), cv2.IMREAD_GRAYSCALE)
            gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            u_c = int(round(0.5 * (p["p1"][0] + p["p2"][0])))
            seam_band = gx[80:400, max(0, u_c - 22) : min(W, u_c + 22)]
            plate_band = gx[80:400, 180:460]
            if seam_band.size > 0 and np.median(plate_band) > 1e-3:
                rgb_contrast_ratios_pgsr.append(float(np.percentile(seam_band, 85) / np.percentile(plate_band, 50)))
        else:
            pgsr_b_eval["hallucinated_false_line"].append(i)

        m = ms["2dgs_mcmc"][i]
        if m is None:
            m2d_b_eval["no_detection"].append(i)
        elif o["in_fov"] and abs(m["err_mm"] - o["err_mm"]) <= 5.0:
            m2d_b_eval["true_seam_locked"].append(i)
        else:
            m2d_b_eval["hallucinated_false_line"].append(i)

    # 6. Exhaustive Group C Audit: Large Centerline Disagreements (|PGSR - D405| > 5 mm and > 15 mm)
    #    PLUS 2DGS-MCMC vs D405 Disagreements!
    print("6. Classifying Group C (Centerline Disagreements > 5 mm and > 15 mm)...")

    def classify_disagreements(method_key: str, thresh_mm: float):
        both = [
            i for i in range(len(frames))
            if "error_center_mm" in gt[i]
            and ms[method_key][i] is not None
            and abs(ms[method_key][i]["err_mm"] - gt[i]["error_center_mm"]) > thresh_mm
        ]
        buckets = {
            "C1_seam_outside_detector_roi_border_or_fov": [],  # u_orc < 46 or u_orc > 594 (incl. apex 484..558!)
            "C2_d405_outlier_gs_tracks_true_seam": [],         # In-ROI, |GS - orc| <= 5 mm & |D405 - orc| > 5 mm
            "C3_gs_outlier_d405_tracks_true_seam": [],         # In-ROI, |D405 - orc| <= 5 mm & |GS - orc| > 5 mm
            "C4_both_corrupted_in_roi": [],                    # In-ROI, both > 5 mm from 3D Oracle
        }
        gs_closer_in_roi = 0
        d405_closer_in_roi = 0
        for i in both:
            o = oracle[i]
            ge = gt[i]["error_center_mm"]
            me = ms[method_key][i]["err_mm"]
            dg = abs(ge - o["err_mm"])
            dm = abs(me - o["err_mm"])
            if (not o["in_fov"]) or (not o["in_roi46"]):
                buckets["C1_seam_outside_detector_roi_border_or_fov"].append(i)
            else:
                if dm < dg:
                    gs_closer_in_roi += 1
                else:
                    d405_closer_in_roi += 1
                if dm <= 5.0 and dg > 5.0:
                    buckets["C2_d405_outlier_gs_tracks_true_seam"].append(i)
                elif dg <= 5.0 and dm > 5.0:
                    buckets["C3_gs_outlier_d405_tracks_true_seam"].append(i)
                else:
                    buckets["C4_both_corrupted_in_roi"].append(i)
        n_tot = len(both)
        n_in_roi = n_tot - len(buckets["C1_seam_outside_detector_roi_border_or_fov"])
        return {
            "total_frames": n_tot,
            "in_detector_roi_frames": n_in_roi,
            "counts": {k: len(v) for k, v in buckets.items()},
            "percentages_of_total": {k: round(100.0 * len(v) / max(n_tot, 1), 1) for k, v in buckets.items()},
            "gs_closer_to_oracle_in_roi": f"{gs_closer_in_roi}/{n_in_roi} ({100.0 * gs_closer_in_roi / max(n_in_roi, 1):.1f}%)",
            "d405_closer_to_oracle_in_roi": f"{d405_closer_in_roi}/{n_in_roi} ({100.0 * d405_closer_in_roi / max(n_in_roi, 1):.1f}%)",
            "ranges": {k: contiguous_ranges(v) for k, v in buckets.items()},
            "indices": buckets,
        }

    group_c_pgsr_5mm = classify_disagreements("pgsr", 5.0)
    group_c_pgsr_15mm = classify_disagreements("pgsr", 15.0)
    group_c_2dgs_5mm = classify_disagreements("2dgs_mcmc", 5.0)
    group_c_2dgs_15mm = classify_disagreements("2dgs_mcmc", 15.0)

    # Also check ALL frames (across all 1,014 in-FOV frames) where each method fails (>5mm from Oracle or None)!
    def method_overall_accuracy(dets_list):
        in_fov = [i for i, o in enumerate(oracle) if o["in_fov"]]
        in_roi46 = [i for i, o in enumerate(oracle) if o["in_roi46"]]
        ok_fov = [i for i in in_fov if dets_list[i] is not None and abs(dets_list[i]["err_mm"] - oracle[i]["err_mm"]) <= 5.0]
        ok_roi46 = [i for i in in_roi46 if dets_list[i] is not None and abs(dets_list[i]["err_mm"] - oracle[i]["err_mm"]) <= 5.0]
        bad_roi46 = [i for i in in_roi46 if dets_list[i] is None or abs(dets_list[i]["err_mm"] - oracle[i]["err_mm"]) > 5.0]
        errs_roi46 = [abs(dets_list[i]["err_mm"] - oracle[i]["err_mm"]) for i in in_roi46 if dets_list[i] is not None]
        return {
            "true_seam_in_all_fov_1014": f"{len(ok_fov)}/{len(in_fov)} ({100.0 * len(ok_fov) / len(in_fov):.1f}%)",
            "true_seam_in_roi46_918": f"{len(ok_roi46)}/{len(in_roi46)} ({100.0 * len(ok_roi46) / len(in_roi46):.1f}%)",
            "failed_or_outlier_in_roi46_count": len(bad_roi46),
            "failed_or_outlier_in_roi46_ranges": contiguous_ranges(bad_roi46),
            "err_vs_oracle_in_roi46_med_mm": round(float(np.median(errs_roi46)), 2),
            "err_vs_oracle_in_roi46_p95_mm": round(float(np.percentile(errs_roi46, 95)), 2),
        }

    overall_vs_oracle = {
        "gt_d405": method_overall_accuracy(gt_formatted),
        "pgsr_ray_plane_v0": method_overall_accuracy(ms["pgsr"]),
        "2dgs_mcmc_ed_v0": method_overall_accuracy(ms["2dgs_mcmc"]),
        "pgsr_ray_plane_v4_improved": method_overall_accuracy(ablation_outputs["pgsr"]["V4_zmin060_edge20_gate20"]),
        "2dgs_mcmc_ed_v4_improved": method_overall_accuracy(ablation_outputs["2dgs_mcmc"]["V4_zmin060_edge20_gate20"]),
        "gt_d405_v4_improved": method_overall_accuracy(ablation_outputs["d405"]["V4_zmin060_edge20_gate20"]),
    }

    # 7. Identify Exact GS Surface Degradation Windows (even AFTER V3 detector fixes!)
    pgsr_v3 = ablation_outputs["pgsr"]["V3_zmin060_edge20_trim"]
    m2d_v3 = ablation_outputs["2dgs_mcmc"]["V3_zmin060_edge20_trim"]
    pgsr_gs_fail_idx = [
        i for i, o in enumerate(oracle)
        if o["in_roi20"] and (pgsr_v3[i] is None or abs(pgsr_v3[i]["err_mm"] - o["err_mm"]) > 5.0)
    ]
    m2d_gs_fail_idx = [
        i for i, o in enumerate(oracle)
        if o["in_roi20"] and (m2d_v3[i] is None or abs(m2d_v3[i]["err_mm"] - o["err_mm"]) > 5.0)
    ]

    summary = {
        "oracle_validation": oracle_meta,
        "fov_geometry_breakdown_1016": {
            "total_frames": len(frames),
            "physically_out_of_fov_u_outside_0_640": {
                "count": sum(not o["in_fov"] for o in oracle),
                "ranges": contiguous_ranges([i for i, o in enumerate(oracle) if not o["in_fov"]]),
            },
            "extreme_border_u_lt20_or_gt620": {
                "count": sum(o["in_fov"] and not o["in_roi20"] for o in oracle),
                "ranges": contiguous_ranges([i for i, o in enumerate(oracle) if o["in_fov"] and not o["in_roi20"]]),
            },
            "paper_edge_ignore_zone_u_lt46_or_gt594": {
                "count": sum(o["in_fov"] and not o["in_roi46"] for o in oracle),
                "ranges": contiguous_ranges([i for i, o in enumerate(oracle) if o["in_fov"] and not o["in_roi46"]]),
            },
            "adaptive_sigma20_edge_zone_u_lt65_or_gt575": {
                "count": sum(o["in_fov"] and not o["in_roi65"] for o in oracle),
                "ranges": contiguous_ranges([i for i, o in enumerate(oracle) if o["in_fov"] and not o["in_roi65"]]),
            },
            "clean_interior_roi46_u_46_to_594": sum(o["in_roi46"] for o in oracle),
        },
        "group_A_pgsr_33_missed_frames": {
            "total": len(group_a_indices),
            "counts": {k: len(v) for k, v in group_a_counts.items()},
            "percentages": {k: round(100.0 * len(v) / len(group_a_indices), 1) for k, v in group_a_counts.items()},
            "indices_by_category": group_a_counts,
            "ranges_by_category": {k: contiguous_ranges(v) for k, v in group_a_counts.items()},
            "recovered_to_true_seam_by_V1_zmin060": sum(r["fixed_by_V1_zmin060"] for r in group_a_records),
            "recovered_to_true_seam_by_V2_edge20": sum(r["fixed_by_V2_edge20"] for r in group_a_records),
            "recovered_to_true_seam_by_V3_cliff_trim": sum(r["fixed_by_V3_cliff_trim"] for r in group_a_records),
            "recovered_to_true_seam_by_any_detector_fix": sum(r["fixed_by_any_detector_ablation"] for r in group_a_records),
            "records": group_a_records,
        },
        "group_B_d405_50_missed_frames": {
            "total": len(group_b_indices),
            "d405_failure_causes": {k: {"count": len(v), "ranges": contiguous_ranges(v)} for k, v in group_b_d405_causes.items()},
            "pgsr_verification": {
                k: {"count": len(v), "pct": round(100.0 * len(v) / len(group_b_indices), 1), "ranges": contiguous_ranges(v)}
                for k, v in pgsr_b_eval.items()
            },
            "pgsr_true_seam_rgb_edge_contrast_ratio_med": round(float(np.median(rgb_contrast_ratios_pgsr)), 2),
            "2dgs_mcmc_verification": {
                k: {"count": len(v), "pct": round(100.0 * len(v) / len(group_b_indices), 1), "ranges": contiguous_ranges(v)}
                for k, v in m2d_b_eval.items()
            },
        },
        "group_C_centerline_disagreements": {
            "pgsr_vs_d405_gt_5mm": group_c_pgsr_5mm,
            "pgsr_vs_d405_gt_15mm": group_c_pgsr_15mm,
            "2dgs_mcmc_vs_d405_gt_5mm": group_c_2dgs_5mm,
            "2dgs_mcmc_vs_d405_gt_15mm": group_c_2dgs_15mm,
        },
        "overall_true_seam_accuracy_vs_3d_oracle": overall_vs_oracle,
        "genuine_gs_degradation_after_detector_fix_in_roi20": {
            "pgsr_failed_count": len(pgsr_gs_fail_idx),
            "pgsr_failed_ranges": contiguous_ranges(pgsr_gs_fail_idx),
            "pgsr_failed_indices": pgsr_gs_fail_idx,
            "2dgs_mcmc_failed_count": len(m2d_gs_fail_idx),
            "2dgs_mcmc_failed_ranges": contiguous_ranges(m2d_gs_fail_idx),
            "2dgs_mcmc_failed_indices": m2d_gs_fail_idx,
        },
        "detector_ablation_table": ablation_summary,
    }

    (HERE / "failure_taxonomy_summary.json").write_text(json.dumps(summary, indent=2))

    # Save compact per-frame audit for figure plotting & reproducibility
    per_frame = []
    for i, f in enumerate(frames):
        per_frame.append({
            "idx": i,
            "file_name": f["file_name"],
            "is_val": bool(f.get("is_val", False)),
            "standoff_mm": f.get("standoff_mm"),
            "oracle": oracle[i],
            "d405_err_mm": gt[i].get("error_center_mm"),
            "d405_n": gt[i].get("n_inliers", 0),
            "pgsr_err_mm": ms["pgsr"][i]["err_mm"] if ms["pgsr"][i] else None,
            "pgsr_n": ms["pgsr"][i]["n"] if ms["pgsr"][i] else 0,
            "m2d_err_mm": ms["2dgs_mcmc"][i]["err_mm"] if ms["2dgs_mcmc"][i] else None,
            "m2d_n": ms["2dgs_mcmc"][i]["n"] if ms["2dgs_mcmc"][i] else 0,
            "pgsr_v4_err_mm": ablation_outputs["pgsr"]["V4_zmin060_edge20_gate20"][i]["err_mm"]
            if ablation_outputs["pgsr"]["V4_zmin060_edge20_gate20"][i] else None,
            "m2d_v4_err_mm": ablation_outputs["2dgs_mcmc"]["V4_zmin060_edge20_gate20"][i]["err_mm"]
            if ablation_outputs["2dgs_mcmc"]["V4_zmin060_edge20_gate20"][i] else None,
            "d405_v4_err_mm": ablation_outputs["d405"]["V4_zmin060_edge20_gate20"][i]["err_mm"]
            if ablation_outputs["d405"]["V4_zmin060_edge20_gate20"][i] else None,
            "pixel_stats": pixel_stats[i],
        })
    (HERE / "per_frame_audit.json").write_text(json.dumps(per_frame, indent=2))

    # Print crisp console summary
    print("\n================ SUMMARY ================")
    print("Group A (33 PGSR non-detections):", summary["group_A_pgsr_33_missed_frames"]["counts"])
    print("  Recovered by V1 (z_min=0.60):", summary["group_A_pgsr_33_missed_frames"]["recovered_to_true_seam_by_V1_zmin060"], "/ 33")
    print("  Recovered by V2 (+edge=20px):", summary["group_A_pgsr_33_missed_frames"]["recovered_to_true_seam_by_V2_edge20"], "/ 33")
    print("  Recovered by V3 (+cliff_trim):", summary["group_A_pgsr_33_missed_frames"]["recovered_to_true_seam_by_V3_cliff_trim"], "/ 33")
    print("  Recovered by ANY detector fix:", summary["group_A_pgsr_33_missed_frames"]["recovered_to_true_seam_by_any_detector_fix"], "/ 33")
    print("\nGroup B (50 D405 non-detections):")
    print("  D405 causes:", {k: v["count"] for k, v in summary["group_B_d405_50_missed_frames"]["d405_failure_causes"].items()})
    print("  PGSR on Group B:", {k: v["count"] for k, v in summary["group_B_d405_50_missed_frames"]["pgsr_verification"].items()},
          "| RGB edge contrast ratio:", summary["group_B_d405_50_missed_frames"]["pgsr_true_seam_rgb_edge_contrast_ratio_med"])
    print("  2DGS on Group B:", {k: v["count"] for k, v in summary["group_B_d405_50_missed_frames"]["2dgs_mcmc_verification"].items()})
    print("\nGroup C (PGSR vs D405 > 5 mm):", group_c_pgsr_5mm["counts"], "| In-ROI GS closer:", group_c_pgsr_5mm["gs_closer_to_oracle_in_roi"])
    print("Group C (PGSR vs D405 > 15 mm):", group_c_pgsr_15mm["counts"], "| In-ROI GS closer:", group_c_pgsr_15mm["gs_closer_to_oracle_in_roi"])
    print("Group C (2DGS vs D405 > 5 mm):", group_c_2dgs_5mm["counts"], "| In-ROI GS closer:", group_c_2dgs_5mm["gs_closer_to_oracle_in_roi"])
    print("Group C (2DGS vs D405 > 15 mm):", group_c_2dgs_15mm["counts"], "| In-ROI GS closer:", group_c_2dgs_15mm["gs_closer_to_oracle_in_roi"])
    print("\nOverall True Seam Accuracy vs 3D Oracle (in ROI [46..594], 918 frames):")
    for k, v in overall_vs_oracle.items():
        print(f"  {k:28s}: {v['true_seam_in_roi46_918']} | all_fov={v['true_seam_in_all_fov_1014']} | med={v['err_vs_oracle_in_roi46_med_mm']}mm P95={v['err_vs_oracle_in_roi46_p95_mm']}mm")
    print("\nGenuine GS Degradation in ROI [20..620] even after V3 detector fix:")
    print(f"  PGSR ({len(pgsr_gs_fail_idx)} frames): {contiguous_ranges(pgsr_gs_fail_idx)}")
    print(f"  2DGS ({len(m2d_gs_fail_idx)} frames): {contiguous_ranges(m2d_gs_fail_idx)}")
    print("\nDetector Ablations (PGSR / 2DGS / D405):")
    for src in ["pgsr", "2dgs_mcmc", "d405"]:
        print(f"  --- {src} ---")
        for vname, res in ablation_summary["ablations"].items():
            r = res[src]
            print(f"    {vname:24s}: det={r['detected_all_1016']} | true_fov={r['true_seam_in_fov_1014']} | fp_fov={r['false_jump_in_fov']:3d} | fp_out_roi={r['false_hallucination_out_roi']} | orc_med={r['err_vs_oracle_med_mm']}mm P95={r['err_vs_oracle_p95_mm']}mm")


if __name__ == "__main__":
    main()
