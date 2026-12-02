#!/usr/bin/env python3
"""
export_paper_seam_overlay.py

Runs the IROS 2026 paper's exact 1D depth-based weld seam detector
(from doc/papers/seam_tracking_system/seam_signal_processor.py):
  1. Unproject D405 depth (z = raw * 0.001, matching paper's 10x-m units: 0.7..1.0)
  2. RANSAC dominant plane fit + Rodrigues tilt compensation + 180° X flip (cached every 5 frames)
  3. Row-wise 1D depth profile (every 2 rows) -> NaN interp -> 2nd-order poly detrend
     -> adaptive Gaussian matched filter (feedback sigma, alpha=0.1, [3, 20] px)
     -> sub-pixel parabolic valley localization + FWHM width measurement
  4. 2D RANSAC (80 iters, 2 px) + TLS (SVD) centerline fit
  5. Inverse-rotate detected 3D seam + inliers back to GT camera frame and draw
     the paper's overlay (centerline, RANSAC inliers, ±width band, center ref, HUD)
     on top of the 55–95 mm Turbo GT D405 depth image -> viewer_export/gt_depth_seam/.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA = HERE / "data/cir1_fused"

D_MIN_MM = 55.0
D_MAX_MM = 95.0
INVALID_BGR = np.array([24, 16, 12], dtype=np.uint8)


def colorize_depth_mm(d_mm: np.ndarray) -> np.ndarray:
    valid = np.isfinite(d_mm) & (d_mm > 5.0)
    norm = np.clip((np.nan_to_num(d_mm, nan=0.0) - D_MIN_MM) / (D_MAX_MM - D_MIN_MM), 0.0, 1.0)
    bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~valid] = INVALID_BGR
    return bgr


def fit_dominant_plane_ransac(pts: np.ndarray, dist_thresh: float = 0.01, num_iters: int = 200, rng=None):
    """Vectorized 3-point RANSAC plane fit matching Open3D segment_plane(0.01, 3, 200)."""
    if rng is None:
        rng = np.random.default_rng(42)
    # Voxel-like subsampling to ~4000 pts for speed (paper uses voxel_size=0.03)
    if len(pts) > 4000:
        idx_sub = rng.choice(len(pts), size=4000, replace=False)
        sub = pts[idx_sub]
    else:
        sub = pts

    n_sub = len(sub)
    if n_sub < 3:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), pts.mean(axis=0).astype(np.float64)

    tri = rng.integers(0, n_sub, size=(num_iters, 3))
    p0 = sub[tri[:, 0]]
    p1 = sub[tri[:, 1]]
    p2 = sub[tri[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    normals = normals[valid] / norms[valid]
    p0 = p0[valid]
    d_vals = -np.sum(normals * p0, axis=1)  # (M,)

    # Count inliers: |n·x + d| < dist_thresh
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
    # Ensure consistent +Z orientation so x_rotation reliably turns weld bump into groove
    if normal[2] < 0:
        normal = -normal
    return normal.astype(np.float64), pts.mean(axis=0).astype(np.float64)


class PaperSeamDetector:
    """Exact port of DepthDisplayNode._rotate_dominant_plane + _detect_seam_line."""

    def __init__(self, fx, fy, cx, cy, width=640, height=480, chassis_mask=None):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.width, self.height = int(width), int(height)
        self.chassis_mask = chassis_mask
        u = np.arange(self.width, dtype=np.float32)
        v = np.arange(self.height, dtype=np.float32)
        self.X_norm, self.Y_norm = np.meshgrid((u - self.cx) / self.fx, (v - self.cy) / self.fy)

        # Exact paper parameters (seam_signal_processor.py lines 128-129)
        self.z_min = 0.7
        self.z_max = 1.0
        self.update_plane_every = 5
        self.current_sigma = 12.0
        self.frame_count = 0
        self.cached_R = np.eye(3, dtype=np.float32)
        self.cached_center = np.zeros(3, dtype=np.float32)
        self.rng = np.random.default_rng(42)

    def _compute_plane_rotation(self, pts_raw):
        normal, rot_center = fit_dominant_plane_ransac(pts_raw, dist_thresh=0.01, num_iters=200, rng=self.rng)
        target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v = np.cross(normal, target)
        s = float(np.linalg.norm(v))
        c = float(np.dot(normal, target))
        if s < 1e-6:
            R_align = np.eye(3, dtype=np.float64)
        else:
            vx = np.array([
                [0.0, -v[2], v[1]],
                [v[2], 0.0, -v[0]],
                [-v[1], v[0], 0.0],
            ], dtype=np.float64)
            R_align = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s ** 2))
        x_rot = np.diag([1.0, -1.0, -1.0])
        R = (R_align @ x_rot).astype(np.float32)
        return R, rot_center.astype(np.float32)

    def detect(self, raw_depth_u16: np.ndarray):
        self.frame_count += 1
        # Paper uses raw * 0.001 (D405 is 0.1 mm units -> z in ~0.7..0.9)
        z = raw_depth_u16.astype(np.float32) * 0.001
        valid = (z > self.z_min) & (z < self.z_max)
        if self.chassis_mask is not None:
            valid = valid & self.chassis_mask
        if not np.any(valid):
            return None

        zv = z[valid]
        pts_raw = np.column_stack([self.X_norm[valid] * zv, self.Y_norm[valid] * zv, zv])

        if self.frame_count == 1 or (self.frame_count % self.update_plane_every == 0):
            self.cached_R, self.cached_center = self._compute_plane_rotation(pts_raw)

        R = self.cached_R
        c = self.cached_center
        pts_rot = ((pts_raw - c) @ R.T) + c

        # Project rotated cloud to z_map
        x, y, zr = pts_rot[:, 0], pts_rot[:, 1], pts_rot[:, 2]
        ok_z = zr > 0
        if not np.any(ok_z):
            return None
        x, y, zr = x[ok_z], y[ok_z], zr[ok_z]
        u = (x * self.fx / (zr + 1e-6) + self.cx).astype(np.int32)
        v = (y * self.fy / (zr + 1e-6) + self.cy).astype(np.int32)
        h, w = self.height, self.width
        in_b = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not np.any(in_b):
            return None
        u, v, zr = u[in_b], v[in_b], zr[in_b]

        z_sum = np.zeros((h, w), dtype=np.float32)
        z_cnt = np.zeros((h, w), dtype=np.int32)
        np.add.at(z_sum, (v, u), zr)
        np.add.at(z_cnt, (v, u), 1)
        z_map = np.where(z_cnt > 0, z_sum / np.maximum(z_cnt, 1), np.nan)

        # Row-wise 1D signal processing (exact paper parameters)
        sigma = self.current_sigma
        ksize = int(6 * sigma)
        if ksize % 2 == 0:
            ksize += 1
        xk = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
        g_kernel = np.exp(-0.5 * (xk / sigma) ** 2)
        edge_ignore = ksize // 2 + 10
        x_all = np.arange(w, dtype=np.float64)

        centers = []
        widths_px = []
        for row in range(0, h, 2):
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

            # 2nd-order polynomial detrend
            p = np.polyfit(x_all, z_all, 2)
            trend = np.polyval(p, x_all)
            y_detrend = -(z_all - trend)

            # Gaussian matched filter
            y_corr = np.convolve(y_detrend, g_kernel, mode="same")
            if edge_ignore >= w // 2:
                continue
            roi = y_corr[edge_ignore:-edge_ignore]
            if roi.size == 0:
                continue
            center_col = int(np.argmin(roi)) + edge_ignore

            # Sub-pixel parabolic refinement
            if 0 < center_col < w - 1:
                x_sub = np.arange(center_col - 1, center_col + 2, dtype=np.float64)
                y_sub = y_corr[center_col - 1:center_col + 2]
                a_pk, b_pk, _ = np.polyfit(x_sub, y_sub, 2)
                if a_pk > 0:
                    ref = -b_pk / (2.0 * a_pk)
                    if abs(ref - center_col) < 1.0:
                        center_col = int(round(ref))

            centers.append((center_col, row))

            # Width measurement (paper line 693-709)
            peak_val = y_detrend[center_col]
            if peak_val < 0:
                half_val = peak_val * 0.1
                wl = center_col
                while wl > 0 and y_detrend[wl] < half_val:
                    wl -= 1
                wr = center_col
                while wr < w - 1 and y_detrend[wr] < half_val:
                    wr += 1
                mw = wr - wl
                if 2.0 < mw < 100.0:
                    widths_px.append(float(mw))

        if len(centers) < 2:
            return None
        centers = np.array(centers, dtype=np.float32)

        # 2D RANSAC + TLS (80 iters, 2.0 px)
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

        if best_inliers is None or len(best_inliers) < 2:
            return None

        # Lift inliers to 3D in rotated frame, then inverse-rotate back to GT camera frame!
        pts3d_rot = []
        for uu, vv in best_inliers.astype(int):
            if 0 <= uu < w and 0 <= vv < h and not np.isnan(z_map[vv, uu]):
                zv_pt = float(z_map[vv, uu])
                pts3d_rot.append([(uu - self.cx) / self.fx * zv_pt, (vv - self.cy) / self.fy * zv_pt, zv_pt])
        if len(pts3d_rot) < 2:
            return None
        pts3d_rot = np.array(pts3d_rot, dtype=np.float32)
        c3_rot = pts3d_rot.mean(axis=0)

        # Inverse-rotate back to unrotated GT camera frame
        pts3d_gt = ((pts3d_rot - c) @ R) + c
        u_gt = pts3d_gt[:, 0] * self.fx / (pts3d_gt[:, 2] + 1e-6) + self.cx
        v_gt = pts3d_gt[:, 1] * self.fy / (pts3d_gt[:, 2] + 1e-6) + self.cy
        inliers_gt_uv = np.column_stack([u_gt, v_gt])

        # Fit 2D TLS line in GT image coordinates for crisp drawing
        c_gt, dir_gt = fit_tls(inliers_gt_uv)
        t_vals = (inliers_gt_uv - c_gt) @ dir_gt
        p1_gt = c_gt + float(t_vals.min()) * dir_gt
        p2_gt = c_gt + float(t_vals.max()) * dir_gt

        # Adaptive sigma feedback update
        avg_w_px = float(np.mean(widths_px)) if widths_px else 0.0
        if avg_w_px > 0:
            target_sigma = avg_w_px / 2.355
            self.current_sigma = max(3.0, min(20.0, 0.9 * self.current_sigma + 0.1 * target_sigma))

        # Physical metrics (paper: z is 10x m, so * 10.0 -> cm, * 100.0 -> mm)
        c3_gt = pts3d_gt.mean(axis=0)
        error_center_mm = float(c3_gt[0] * 100.0)
        seam_width_mm = float((avg_w_px * c3_rot[2] / self.fx) * 100.0) if avg_w_px > 0 else 0.0

        return {
            "p1_uv": (float(p1_gt[0]), float(p1_gt[1])),
            "p2_uv": (float(p2_gt[0]), float(p2_gt[1])),
            "dir_uv": (float(dir_gt[0]), float(dir_gt[1])),
            "inliers_uv": inliers_gt_uv,
            "avg_width_px": avg_w_px,
            "error_center_mm": error_center_mm,
            "seam_width_mm": seam_width_mm,
            "sigma": float(self.current_sigma),
            "n_inliers": int(len(inliers_gt_uv)),
        }


def draw_paper_overlay(base_bgr: np.ndarray, det: dict) -> np.ndarray:
    img = base_bgr.copy()
    h, w = img.shape[:2]

    # Yellow camera center reference line (paper line 346)
    cv2.line(img, (w // 2, 0), (w // 2, h), (0, 230, 255), 1, cv2.LINE_AA)

    if det is not None:
        p1 = np.array(det["p1_uv"], dtype=np.float32)
        p2 = np.array(det["p2_uv"], dtype=np.float32)
        d = np.array(det["dir_uv"], dtype=np.float32)
        perp = np.array([-d[1], d[0]], dtype=np.float32)
        half_w = det["avg_width_px"] * 0.5

        # Translucent width band (±half_w) showing paper's Δw_seam
        if half_w > 1.5:
            poly = np.array([
                p1 - perp * half_w,
                p2 - perp * half_w,
                p2 + perp * half_w,
                p1 + perp * half_w,
            ], dtype=np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [poly], (0, 220, 120))
            cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
            # Width edge lines (green)
            cv2.line(img, tuple(poly[0]), tuple(poly[1]), (0, 255, 120), 1, cv2.LINE_AA)
            cv2.line(img, tuple(poly[3]), tuple(poly[2]), (0, 255, 120), 1, cv2.LINE_AA)

        # Yellow RANSAC inlier dots (every 2nd point, paper line 340-342)
        for pu, pv in det["inliers_uv"][::2]:
            iu, iv = int(round(pu)), int(round(pv))
            if 0 <= iu < w and 0 <= iv < h:
                cv2.circle(img, (iu, iv), 2, (0, 255, 255), -1, cv2.LINE_AA)

        # Blue fitted 1D centerline (paper line 333, with subtle white halo for contrast on Turbo)
        pt1 = (int(round(p1[0])), int(round(p1[1])))
        pt2 = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(img, pt1, pt2, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.line(img, pt1, pt2, (255, 80, 0), 3, cv2.LINE_AA)

        # HUD box (paper lines 371, 380)
        hud = img.copy()
        cv2.rectangle(hud, (8, 8), (275, 82), (10, 14, 22), -1)
        cv2.addWeighted(hud, 0.72, img, 0.28, 0, img)
        cv2.putText(img, "Paper 1D Seam (D405)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"Error center: {det['error_center_mm']:+.1f} mm", (16, 51),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 120, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"Seam width:   {det['seam_width_mm']:.1f} mm ({det['n_inliers']} pts)", (16, 73),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 255, 140), 1, cv2.LINE_AA)
    else:
        hud = img.copy()
        cv2.rectangle(hud, (8, 8), (235, 40), (10, 14, 22), -1)
        cv2.addWeighted(hud, 0.72, img, 0.28, 0, img)
        cv2.putText(img, "Paper 1D Seam: no detection", (16, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 120, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Test on 10 sample frames only")
    args = ap.parse_args()

    scene = json.loads((OUT / "scene_data.json").read_text())
    intr = scene["intrinsics"]
    frames = scene["frames"]
    scale_mm = 1e-4 * float((HERE / "depth_scale.txt").read_text()) * 1000.0
    chassis_mask = cv2.imread(str(DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
    dep_dir = DATA / "depth"

    detector = PaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"], chassis_mask=None)

    if args.test:
        for k in np.linspace(0, len(frames) - 1, 10, dtype=int):
            f = frames[k]
            raw = cv2.imread(str(dep_dir / f["file_name"]), cv2.IMREAD_UNCHANGED)
            det = detector.detect(raw)
            if det:
                print(f"frame {k:4d}: err={det['error_center_mm']:+6.1f} mm | width={det['seam_width_mm']:5.1f} mm ({det['avg_width_px']:4.1f} px) | inliers={det['n_inliers']:3d} | p1=({det['p1_uv'][0]:.0f},{det['p1_uv'][1]:.0f}) p2=({det['p2_uv'][0]:.0f},{det['p2_uv'][1]:.0f})")
            else:
                print(f"frame {k:4d}: NO DETECTION")
        return

    outdir = OUT / "gt_depth_seam"
    outdir.mkdir(parents=True, exist_ok=True)
    rgb_outdir = OUT / "gt_rgb_seam"
    rgb_outdir.mkdir(parents=True, exist_ok=True)
    rgb_dir = DATA / "images"
    records = []
    n_ok = 0
    for f in tqdm.tqdm(frames, desc="gt_depth+rgb_seam"):
        raw = cv2.imread(str(dep_dir / f["file_name"]), cv2.IMREAD_UNCHANGED)
        det = detector.detect(raw)
        base_bgr = colorize_depth_mm(raw.astype(np.float32) * scale_mm)
        vis_dep = draw_paper_overlay(base_bgr, det)
        cv2.imwrite(str(outdir / f["render_name"]), vis_dep, [cv2.IMWRITE_JPEG_QUALITY, 90])

        rgb_bgr = cv2.imread(str(rgb_dir / f["file_name"]))
        vis_rgb = draw_paper_overlay(rgb_bgr, det)
        cv2.imwrite(str(rgb_outdir / f["render_name"]), vis_rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if det is not None:
            n_ok += 1
            records.append({
                "frame": f["file_name"],
                "error_center_mm": round(det["error_center_mm"], 2),
                "seam_width_mm": round(det["seam_width_mm"], 2),
                "avg_width_px": round(det["avg_width_px"], 1),
                "n_inliers": det["n_inliers"],
                "sigma": round(det["sigma"], 2),
            })
        else:
            records.append({"frame": f["file_name"], "detected": False})

    (OUT / "paper_seam_detections.json").write_text(json.dumps(records, indent=2))
    widths = [r["seam_width_mm"] for r in records if "seam_width_mm" in r and r["seam_width_mm"] > 0]
    print(f"Done! Detected seam on {n_ok}/{len(frames)} frames ({100*n_ok/len(frames):.1f}%). Median width: {np.median(widths):.1f} mm")


if __name__ == "__main__":
    main()
