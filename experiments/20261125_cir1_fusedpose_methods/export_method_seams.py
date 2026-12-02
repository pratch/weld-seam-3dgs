#!/usr/bin/env python3
"""
export_method_seams.py

Applies the exact IROS 2026 paper 1D weld seam detector (seam_signal_processor.py:
no chassis mask, z_min=0.7, z_max=1.0, RANSAC plane every 5 frames, deg-2 poly detrend,
adaptive Gaussian matched filter, 2D RANSAC 80 iters / 2 px + SVD TLS) to the
rendered metric depth maps of each reconstruction method:
  - fused             (3DGS fused poses, Mean ED)
  - 2dgs_mcmc         (2DGS-MCMC 300k, Mean ED)
  - 2dgs_mcmc_median  (2DGS-MCMC 300k, Median render_median)
  - pgsr_mean         (PGSR unscaled ÷10, Mean ED)
  - sunfaded          (SunFaded, Mean ED)
  - orig              (3DGS orig poses, Mean ED)
(Native PGSR ray-plane `plane_depth` is exported by `export_pgsr_seam.py` in `gsprior`
and merged into the same `viewer_export/method_seams.json`.)

Uses a precomputed Vandermonde projection for deg-2 polyfit (mathematically identical
to np.polyfit(..., 2), ~50x faster).
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import tqdm
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF3DGS = ROOT / "experiments/20261125_cir1_fused_pose_3dgs"
OUT = REF3DGS / "viewer_export"
DATA = HERE / "data/cir1_fused"

GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

# gsplat and datasets.colmap are imported lazily inside run_* functions so FastPaperSeamDetector
# can be imported cleanly from other conda environments (e.g. gsprior).


def fit_dominant_plane_ransac(pts: np.ndarray, dist_thresh: float = 0.01, num_iters: int = 200, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    if len(pts) > 4000:
        sub = pts[rng.choice(len(pts), size=4000, replace=False)]
    else:
        sub = pts
    n_sub = len(sub)
    if n_sub < 3:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), pts.mean(axis=0).astype(np.float64)

    tri = rng.integers(0, n_sub, size=(num_iters, 3))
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


class FastPaperSeamDetector:
    """Exact paper algorithm (seam_signal_processor.py) with vectorized deg-2 polyfit."""

    def __init__(self, fx, fy, cx, cy, width=640, height=480):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.width, self.height = int(width), int(height)
        u = np.arange(self.width, dtype=np.float32)
        v = np.arange(self.height, dtype=np.float32)
        self.X_norm, self.Y_norm = np.meshgrid((u - self.cx) / self.fx, (v - self.cy) / self.fy)

        # Precompute exact degree-2 polynomial projection for x = 0..w-1
        x = np.arange(self.width, dtype=np.float64)
        V = np.column_stack([x * x, x, np.ones_like(x)])  # (W, 3)
        self.poly_pinv = np.linalg.pinv(V)  # (3, W)
        self.poly_V = V                     # (W, 3)

        self.z_min = 0.7
        self.z_max = 1.0
        self.update_plane_every = 5
        self.current_sigma = 12.0
        self.frame_count = 0
        self.cached_R = np.eye(3, dtype=np.float32)
        self.cached_center = np.zeros(3, dtype=np.float32)
        self.rng = np.random.default_rng(42)

    def _compute_plane_rotation(self, pts_raw):
        normal, rot_center = fit_dominant_plane_ransac(pts_raw, 0.01, 200, self.rng)
        target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v = np.cross(normal, target)
        s = float(np.linalg.norm(v))
        c = float(np.dot(normal, target))
        if s < 1e-6:
            R_align = np.eye(3, dtype=np.float64)
        else:
            vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
            R_align = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s ** 2))
        R = (R_align @ np.diag([1.0, -1.0, -1.0])).astype(np.float32)
        return R, rot_center.astype(np.float32)

    def detect_from_paper_z(self, z: np.ndarray):
        """Run on z in paper's 10x-m units (e.g. 0.7..1.0)."""
        self.frame_count += 1
        valid = np.isfinite(z) & (z > self.z_min) & (z < self.z_max)
        if not np.any(valid):
            return None

        zv = z[valid]
        pts_raw = np.column_stack([self.X_norm[valid] * zv, self.Y_norm[valid] * zv, zv])

        if self.frame_count == 1 or (self.frame_count % self.update_plane_every == 0):
            self.cached_R, self.cached_center = self._compute_plane_rotation(pts_raw)

        R, c = self.cached_R, self.cached_center
        pts_rot = ((pts_raw - c) @ R.T) + c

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

        sigma = self.current_sigma
        ksize = int(6 * sigma)
        if ksize % 2 == 0:
            ksize += 1
        xk = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
        g_kernel = np.exp(-0.5 * (xk / sigma) ** 2)
        edge_ignore = ksize // 2 + 10
        if edge_ignore >= w // 2:
            return None
        x_all = np.arange(w, dtype=np.float64)

        rows_idx = []
        z_rows = []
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
            rows_idx.append(row)
            z_rows.append(z_all)

        if len(rows_idx) < 2:
            return None

        Z = np.asarray(z_rows, dtype=np.float64)  # (R, W)
        # Vectorized deg-2 polyfit detrending: identical to np.polyfit(x, z, 2)
        coeffs = Z @ self.poly_pinv.T             # (R, 3)
        trends = coeffs @ self.poly_V.T           # (R, W)
        Y_det = -(Z - trends)                     # (R, W)

        centers = []
        widths_px = []
        for r_i, row in enumerate(rows_idx):
            yd = Y_det[r_i]
            yc = np.convolve(yd, g_kernel, mode="same")
            roi = yc[edge_ignore:-edge_ignore]
            center_col = int(np.argmin(roi)) + edge_ignore
            if 0 < center_col < w - 1:
                y0, y1, y2 = yc[center_col - 1], yc[center_col], yc[center_col + 1]
                denom = y0 - 2.0 * y1 + y2
                if denom > 0:  # concave up valley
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
                while wr < w - 1 and yd[wr] < half_val:
                    wr += 1
                mw = wr - wl
                if 2.0 < mw < 100.0:
                    widths_px.append(float(mw))

        if len(centers) < 2:
            return None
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

        if best_inliers is None or len(best_inliers) < 2:
            return None

        pts3d_rot = []
        for uu, vv in best_inliers.astype(int):
            if 0 <= uu < w and 0 <= vv < h and not np.isnan(z_map[vv, uu]):
                zv_pt = float(z_map[vv, uu])
                pts3d_rot.append([(uu - self.cx) / self.fx * zv_pt, (vv - self.cy) / self.fy * zv_pt, zv_pt])
        if len(pts3d_rot) < 2:
            return None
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
            self.current_sigma = max(3.0, min(20.0, 0.9 * self.current_sigma + 0.1 * (avg_w_px / 2.355)))

        c3_gt = pts3d_gt.mean(axis=0)
        return {
            "p1": [round(float(p1_gt[0]), 1), round(float(p1_gt[1]), 1)],
            "p2": [round(float(p2_gt[0]), 1), round(float(p2_gt[1]), 1)],
            "w_px": round(avg_w_px, 1),
            "err_mm": round(float(c3_gt[0] * 100.0), 1),
            "w_mm": round(float((avg_w_px * c3_rot[2] / self.fx) * 100.0), 1) if avg_w_px > 0 else 0.0,
            "n": int(len(inliers_gt_uv)),
            "pts": [[round(float(x), 1), round(float(y), 1)] for x, y in inliers_gt_uv[::4]],
        }


@torch.no_grad()
def run_gsplat_method(name, data_dir: Path, ckpt_path: Path, frames, intr, z_from_m, device):
    from datasets.colmap import Parser
    from gsplat.rendering import rasterization
    p = Parser(data_dir=str(data_dir), factor=1, normalize=True, test_every=16)
    metric_m = float(np.cbrt(np.linalg.det(np.linalg.inv(p.transform)[:3, :3])))
    s = torch.load(ckpt_path, map_location=device)["splats"]
    colors = torch.cat([s["sh0"], s["shN"]], 1) if "shN" in s else s["sh0"]
    sh = int(np.sqrt(colors.shape[1]) - 1)
    means, quats, scales, opac = s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
    idx_map = {n: i for i, n in enumerate(p.image_names)}

    det = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    out = []
    for f in tqdm.tqdm(frames, desc=f"seam:{name}"):
        i = idx_map[f["file_name"]]
        c2w = torch.from_numpy(p.camtoworlds[i]).float().to(device)[None]
        K = torch.from_numpy(p.Ks_dict[p.camera_ids[i]]).float().to(device)[None]
        r, _, _ = rasterization(
            means, quats, scales, opac, colors,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
            render_mode="ED", near_plane=0.01, far_plane=10.0,
        )
        d_m = r[0, ..., 0].cpu().numpy() * metric_m
        out.append(det.detect_from_paper_z(d_m * z_from_m))
    return out


@torch.no_grad()
def run_2dgs_method(frames, intr, K_metric, z_from_m, device):
    from gsplat.rendering import rasterization_2dgs
    s = torch.load(HERE / "methods/2dgs_mcmc/results/ckpts/chkpnt15000.pt", map_location=device)["splats"]
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh = int(np.sqrt(colors.shape[1]) - 1)
    means, quats, scales, opac = s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
    K = torch.from_numpy(K_metric).float().to(device)[None]

    det_mean = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    det_med = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    out_mean, out_med = [], []
    for f in tqdm.tqdm(frames, desc="seam:2dgs_mcmc"):
        c2w = torch.tensor(f["c2w"], dtype=torch.float32, device=device)[None]
        res = rasterization_2dgs(
            means, quats, scales, opac, colors,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
            render_mode="RGB+ED", near_plane=0.01, far_plane=10.0,
        )
        d_mean_m = res[0][0, ..., 3].cpu().numpy()
        d_med_m = res[5][0, ..., 0].cpu().numpy()
        out_mean.append(det_mean.detect_from_paper_z(d_mean_m * z_from_m))
        out_med.append(det_med.detect_from_paper_z(d_med_m * z_from_m))
    return out_mean, out_med


@torch.no_grad()
def run_2dgs_gsplat_method(frames, intr, z_from_m, device, ckpt_rel: str = "methods/2dgs_gsplat/results/ckpts/ckpt_29999.pt"):
    from datasets.colmap import Parser
    from gsplat.rendering import rasterization_2dgs
    p = Parser(data_dir=str(DATA), factor=1, normalize=True, test_every=16)
    metric_m = float(np.cbrt(np.linalg.det(np.linalg.inv(p.transform)[:3, :3])))
    s = torch.load(HERE / ckpt_rel, map_location=device)["splats"]
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh = int(np.sqrt(colors.shape[1]) - 1)
    means, quats, scales, opac = s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"])
    idx_map = {n: i for i, n in enumerate(p.image_names)}

    det_mean = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    det_med = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    out_mean, out_med = [], []
    for f in tqdm.tqdm(frames, desc="seam:2dgs_gsplat"):
        i = idx_map[f["file_name"]]
        c2w = torch.from_numpy(p.camtoworlds[i]).float().to(device)[None]
        K = torch.from_numpy(p.Ks_dict[p.camera_ids[i]]).float().to(device)[None]
        res = rasterization_2dgs(
            means, quats, scales, opac, colors,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
            render_mode="RGB+ED", near_plane=0.01, far_plane=10.0,
        )
        d_mean_m = res[0][0, ..., 3].cpu().numpy() * metric_m
        d_med_m = res[5][0, ..., 0].cpu().numpy() * metric_m
        out_mean.append(det_mean.detect_from_paper_z(d_mean_m * z_from_m))
        out_med.append(det_med.detect_from_paper_z(d_med_m * z_from_m))
    return out_mean, out_med


@torch.no_grad()
def run_pgsr_mean(frames, intr, K_metric, z_from_m, device):
    from gsplat.rendering import rasterization
    ply = PlyData.read(str(HERE / "methods/pgsr/results/point_cloud/iteration_15000/point_cloud.ply"))["vertex"]
    PGSR_SCALE = 10.0
    mu = torch.from_numpy(np.stack([ply["x"], ply["y"], ply["z"]], axis=-1).astype(np.float32) / PGSR_SCALE).to(device)
    scales = torch.from_numpy(np.exp(np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], axis=-1).astype(np.float32)) / PGSR_SCALE).to(device)
    quats = torch.from_numpy(np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], axis=-1).astype(np.float32)).to(device)
    opac = torch.from_numpy((1.0 / (1.0 + np.exp(-np.asarray(ply["opacity"], dtype=np.float32)))).astype(np.float32)).to(device)
    sh0 = torch.from_numpy(np.stack([ply["f_dc_0"], ply["f_dc_1"], ply["f_dc_2"]], axis=-1).astype(np.float32)[:, None, :]).to(device)
    K = torch.from_numpy(K_metric).float().to(device)[None]

    det = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    out = []
    for f in tqdm.tqdm(frames, desc="seam:pgsr_mean"):
        c2w = torch.tensor(f["c2w"], dtype=torch.float32, device=device)[None]
        r, _, _ = rasterization(
            mu, quats, scales, opac, sh0,
            torch.linalg.inv(c2w), K, 640, 480, sh_degree=0,
            render_mode="ED", near_plane=0.02, far_plane=10.0,
        )
        d_m = r[0, ..., 0].cpu().numpy()
        out.append(det.detect_from_paper_z(d_m * z_from_m))
    return out


def summarize(name, lst):
    ok = [x for x in lst if x is not None]
    ws = [x["w_mm"] for x in ok if x["w_mm"] > 0]
    med_w = float(np.median(ws)) if ws else 0.0
    print(f"  {name:18s}: {len(ok):4d}/{len(lst)} ({100*len(ok)/len(lst):5.1f}%) | median width={med_w:.1f} mm")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+",
                    choices=["fused", "2dgs_mcmc", "2dgs_gsplat", "pgsr_mean", "sunfaded", "orig"],
                    default=["fused", "2dgs_mcmc", "2dgs_gsplat", "pgsr_mean", "sunfaded", "orig"])
    ap.add_argument("--gsplat-2dgs-ckpt", default="methods/2dgs_gsplat/results/ckpts/ckpt_29999.pt")
    args = ap.parse_args()

    device = "cuda:0"
    scene = json.loads((OUT / "scene_data.json").read_text())
    intr = scene["intrinsics"]
    frames = scene["frames"]
    K_metric = np.array([[intr["fx"], 0.0, intr["cx"]],
                         [0.0, intr["fy"], intr["cy"]],
                         [0.0, 0.0, 1.0]], dtype=np.float32)
    depth_scale = float((HERE / "depth_scale.txt").read_text())
    # Convert metric meters -> paper's raw*0.001 units (where raw = d_m / (1e-4 * depth_scale))
    z_from_m = 10.0 / depth_scale

    json_path = OUT / "method_seams.json"
    data = json.loads(json_path.read_text()) if json_path.exists() else {}

    if "fused" in args.only:
        data["fused"] = run_gsplat_method(
            "fused", REF3DGS / "data/D2_fused_und_robotmask",
            REF3DGS / "results/D2_fused_und_robotmask/ckpts/ckpt_14999_rank0.pt",
            frames, intr, z_from_m, device,
        )
    if "2dgs_mcmc" in args.only:
        data["2dgs_mcmc"], data["2dgs_mcmc_median"] = run_2dgs_method(frames, intr, K_metric, z_from_m, device)
    if "2dgs_gsplat" in args.only:
        data["2dgs_gsplat"], data["2dgs_gsplat_median"] = run_2dgs_gsplat_method(
            frames, intr, z_from_m, device, ckpt_rel=args.gsplat_2dgs_ckpt
        )
    if "pgsr_mean" in args.only:
        data["pgsr_mean"] = run_pgsr_mean(frames, intr, K_metric, z_from_m, device)
    if "sunfaded" in args.only:
        data["sunfaded"] = run_gsplat_method(
            "sunfaded", DATA, HERE / "methods/sunfaded/results/ckpts/ckpt_14999_rank0.pt",
            frames, intr, z_from_m, device,
        )
    if "orig" in args.only:
        data["orig"] = run_gsplat_method(
            "orig", REF3DGS / "data/A_orig",
            REF3DGS / "results/A_orig/ckpts/ckpt_14999_rank0.pt",
            frames, intr, z_from_m, device,
        )

    json_path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"\nWrote {json_path} ({json_path.stat().st_size / 1e6:.2f} MB)")
    for k in [k for k in ["fused", "2dgs_gsplat", "2dgs_gsplat_median", "2dgs_mcmc", "2dgs_mcmc_median", "pgsr", "pgsr_mean", "sunfaded", "orig"] if k in data]:
        summarize(k, data[k])


if __name__ == "__main__":
    main()
