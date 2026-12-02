#!/usr/bin/env python3
"""
run_feedforward_models.py — Pillar 1: Pretrained Feedforward Neural 3DGS & Multi-View Geometry Models on `cir1`.

Runs neural forward passes in `/ist-nas/users/pratchp/conda_envs/sharp/bin/python` (PyTorch 2.8)
and delegates Gaussian/2DGS rasterization over `/dev/shm` IPC to a persistent worker running in
`/ist-nas/users/pratchp/conda_envs/gsplat/bin/python` (pre-compiled CUDA kernels).

Evaluated Models (ZERO D405 depth used in any feedforward variant):
  1. `sharp_1view_native`: Apple SHARP (`ml-sharp`, 2025/2026) monocular zero-shot metric 3DGS from `t-1`.
  2. `sharp_2view_flow_scaled`: Apple SHARP 2-view straddling (`t-1, t+1`) + pure RGB optical-flow & FAST-LIO2 baseline triangulation scale.
  3. `vggt_k4_naive_sim3_2dgs`: Meta VGGT-1B (CVPR'25 Best Paper) on 4 RGB views, naive `||dc_FASTLIO2||/||dc_VGGT||` Sim(3) scale -> 2DGS.
  4. `vggt_k4_calib_2dgs`: Meta VGGT-1B on 4 RGB views with projective focal-baseline calibration `s = (||dc_true||/||dc_vggt||)*(f_true/f_vggt)` -> 2DGS.
  5. `vggt_k8_calib_2dgs`: Meta VGGT-1B on 8 wider-baseline RGB views (`±6` frames, ~85 mm span) with projective calibration -> 2DGS.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
ROOT = EXP_DIR.parents[1]
FUSED_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
DATA_DIR = FUSED_EXP / "data/cir1_fused"

sys.path.insert(0, str(EXP_DIR / "third_party/vggt"))

from sharp.models import PredictorParams, create_predictor
from sharp.utils import linalg as sharp_linalg
from sharp.utils.gaussians import Gaussians3D, compose_covariance_matrices, get_unprojection_matrix
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


class ShmRendererClient:
    def __init__(self):
        env = os.environ.copy()
        env["CUDA_HOME"] = "/usr/local/cuda-11.8"
        env["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{env.get('PATH', '')}"
        self.shm_in = Path(f"/dev/shm/ff_in_{os.getpid()}.npz")
        self.shm_out = Path(f"/dev/shm/ff_out_{os.getpid()}.npz")
        self.proc = subprocess.Popen(
            ["/ist-nas/users/pratchp/conda_envs/gsplat/bin/python", str(HERE / "gsplat_shm_worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
            bufsize=1,
        )

    def render(self, mode: str, means, quats, scales, opacs, colors, c2w_tgt, K, W: int, H: int):
        np.savez(
            str(self.shm_in),
            means=means.detach().cpu().numpy().astype(np.float32),
            quats=quats.detach().cpu().numpy().astype(np.float32),
            scales=scales.detach().cpu().numpy().astype(np.float32),
            opacs=opacs.detach().cpu().numpy().astype(np.float32),
            colors=colors.detach().cpu().numpy().astype(np.float32),
            c2w_tgt=c2w_tgt.detach().cpu().numpy().astype(np.float32),
            K=K.astype(np.float32),
        )
        req = {"mode": mode, "shm_in": str(self.shm_in), "shm_out": str(self.shm_out), "W": W, "H": H}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        if not resp_line:
            raise RuntimeError("gsplat_shm_worker terminated unexpectedly")
        resp = json.loads(resp_line)
        out = np.load(str(self.shm_out))
        return out["rgb"].copy(), out["depth"].copy(), float(resp["render_time_s"])

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        for p in (self.shm_in, self.shm_out):
            if p.exists():
                p.unlink()


def rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    quats = torch.zeros((R.shape[0], 4), dtype=R.dtype, device=R.device)

    cond0 = tr > 0.0
    if cond0.any():
        S = torch.sqrt(tr[cond0] + 1.0) * 2.0
        quats[cond0, 0] = 0.25 * S
        quats[cond0, 1] = (m21[cond0] - m12[cond0]) / S
        quats[cond0, 2] = (m02[cond0] - m20[cond0]) / S
        quats[cond0, 3] = (m10[cond0] - m01[cond0]) / S

    cond1 = (~cond0) & (m00 > m11) & (m00 > m22)
    if cond1.any():
        S = torch.sqrt(1.0 + m00[cond1] - m11[cond1] - m22[cond1]) * 2.0
        quats[cond1, 0] = (m21[cond1] - m12[cond1]) / S
        quats[cond1, 1] = 0.25 * S
        quats[cond1, 2] = (m01[cond1] + m10[cond1]) / S
        quats[cond1, 3] = (m02[cond1] + m20[cond1]) / S

    cond2 = (~cond0) & (~cond1) & (m11 > m22)
    if cond2.any():
        S = torch.sqrt(1.0 + m11[cond2] - m00[cond2] - m22[cond2]) * 2.0
        quats[cond2, 0] = (m02[cond2] - m20[cond2]) / S
        quats[cond2, 1] = (m01[cond2] + m10[cond2]) / S
        quats[cond2, 2] = 0.25 * S
        quats[cond2, 3] = (m12[cond2] + m21[cond2]) / S

    cond3 = (~cond0) & (~cond1) & (~cond2)
    if cond3.any():
        S = torch.sqrt(1.0 + m22[cond3] - m00[cond3] - m11[cond3]) * 2.0
        quats[cond3, 0] = (m10[cond3] - m01[cond3]) / S
        quats[cond3, 1] = (m02[cond3] + m20[cond3]) / S
        quats[cond3, 2] = (m12[cond3] + m21[cond3]) / S
        quats[cond3, 3] = 0.25 * S

    return F.normalize(quats, dim=-1)


def triangulate_standoff_from_rgb_pair(
    gray1: np.ndarray,
    gray2: np.ndarray,
    c2w1: np.ndarray,
    c2w2: np.ndarray,
    K: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(gray1, gray2, None)
    H, W = gray1.shape
    gx = cv2.Sobel(gray1, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray1, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    good = valid_mask & (gray1 < 235) & (gray2 < 235) & (grad > np.percentile(grad[valid_mask], 50))

    sub = np.zeros_like(good)
    sub[::4, ::4] = True
    vv, uu = np.where(good & sub)
    if len(uu) < 50:
        vv, uu = np.where(valid_mask & sub)

    u2 = uu.astype(np.float64) + flow[vv, uu, 0].astype(np.float64)
    v2 = vv.astype(np.float64) + flow[vv, uu, 1].astype(np.float64)
    in_b = (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H)
    uu, vv, u2, v2 = uu[in_b], vv[in_b], u2[in_b], v2[in_b]

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    r1 = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, dtype=np.float64)], axis=-1)
    r2 = np.stack([(u2 - cx) / fx, (v2 - cy) / fy, np.ones_like(u2, dtype=np.float64)], axis=-1)

    T_2_1 = np.linalg.inv(c2w2.astype(np.float64)) @ c2w1.astype(np.float64)
    R_rel, t_rel = T_2_1[:3, :3], T_2_1[:3, 3]
    a = r1 @ R_rel.T
    b = -r2
    aa, ab, bb = np.sum(a * a, -1), np.sum(a * b, -1), np.sum(b * b, -1)
    at, bt = np.sum(a * (-t_rel[None, :]), -1), np.sum(b * (-t_rel[None, :]), -1)
    det = aa * bb - ab * ab
    ok = np.abs(det) > 1e-8
    z1 = (bb[ok] * at[ok] - ab[ok] * bt[ok]) / det[ok]
    z1_valid = z1[(z1 > 0.02) & (z1 < 0.50)]
    return float(np.median(z1_valid)) if len(z1_valid) >= 20 else 0.075


@torch.no_grad()
def predict_sharp_gpu_masked(predictor, rgb_np: np.ndarray, K: np.ndarray, mask_raw: np.ndarray, device: torch.device):
    internal_shape = (1536, 1536)
    H, W = rgb_np.shape[:2]
    f_px = float(0.5 * (K[0, 0] + K[1, 1]))

    image_pt = torch.from_numpy(rgb_np).float().to(device).permute(2, 0, 1) / 255.0
    disparity_factor = torch.tensor([f_px / W], dtype=torch.float32, device=device)
    image_resized = F.interpolate(image_pt[None], size=internal_shape, mode="bilinear", align_corners=True)

    gaussians_ndc = predictor(image_resized, disparity_factor)

    ndc_xy = gaussians_ndc.mean_vectors[0, :, :2]
    px_u = ((ndc_xy[:, 0] + 1.0) * 0.5 * W).long().clamp(0, W - 1)
    px_v = ((ndc_xy[:, 1] + 1.0) * 0.5 * H).long().clamp(0, H - 1)
    mask_t = torch.from_numpy(mask_raw).to(device)
    keep = mask_t[px_v, px_u] & (gaussians_ndc.opacities[0] > 0.01)

    g_ndc_sub = Gaussians3D(
        mean_vectors=gaussians_ndc.mean_vectors[:, keep],
        singular_values=gaussians_ndc.singular_values[:, keep],
        quaternions=gaussians_ndc.quaternions[:, keep],
        colors=gaussians_ndc.colors[:, keep],
        opacities=gaussians_ndc.opacities[:, keep],
    )

    intrinsics_4x4 = torch.tensor([
        [K[0, 0] * internal_shape[0] / W, 0.0, K[0, 2] * internal_shape[0] / W, 0.0],
        [0.0, K[1, 1] * internal_shape[1] / H, K[1, 2] * internal_shape[1] / H, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=torch.float32, device=device)

    unproj = get_unprojection_matrix(torch.eye(4, device=device), intrinsics_4x4, internal_shape)[:3]
    A, b_off = unproj[:3, :3], unproj[:3, 3]

    means_cam = g_ndc_sub.mean_vectors[0] @ A.T + b_off
    cov_ndc = compose_covariance_matrices(g_ndc_sub.quaternions[0], g_ndc_sub.singular_values[0])
    cov_cam = A.unsqueeze(0) @ cov_ndc @ A.T.unsqueeze(0)

    U, S2, _ = torch.linalg.svd(cov_cam.to(torch.float64))
    neg_det = torch.linalg.det(U) < 0
    if neg_det.any():
        U[neg_det, :, -1] *= -1.0
    quats_cam = sharp_linalg.quaternions_from_rotation_matrices(U).to(torch.float32)
    scales_cam = S2.clamp(min=1e-16).sqrt().to(torch.float32)

    return means_cam, quats_cam, scales_cam, g_ndc_sub.colors[0].float(), g_ndc_sub.opacities[0].float()


def transform_cam_gaussians_to_world(means_cam, quats_cam, scales_cam, c2w, scale_factor: float = 1.0):
    m_s = means_cam * scale_factor
    s_s = scales_cam * scale_factor
    R_c2w, t_c2w = c2w[:3, :3], c2w[:3, 3]
    means_w = m_s @ R_c2w.T + t_c2w
    R_g_cam = sharp_linalg.rotation_matrices_from_quaternions(quats_cam)
    quats_w = sharp_linalg.quaternions_from_rotation_matrices(R_c2w.unsqueeze(0) @ R_g_cam)
    return means_w, quats_w, s_s


def frame_depth_to_2dgs_surfels(rgb_t, depth_t, c2w_t, K_t, valid_t, stride=2, scale_factor=1.45, opacity_val=0.80):
    H, W = depth_t.shape
    fx, fy, cx, cy = K_t[0, 0], K_t[1, 1], K_t[0, 2], K_t[1, 2]
    vv, uu = torch.meshgrid(
        torch.arange(H, device=depth_t.device, dtype=torch.float32),
        torch.arange(W, device=depth_t.device, dtype=torch.float32),
        indexing="ij",
    )
    P_cam = torch.stack([(uu - cx) * depth_t / fx, (vv - cy) * depth_t / fy, depth_t], dim=-1)

    dP_du = torch.zeros_like(P_cam)
    dP_dv = torch.zeros_like(P_cam)
    dP_du[:, 1:-1] = 0.5 * (P_cam[:, 2:] - P_cam[:, :-2])
    dP_du[:, 0] = P_cam[:, 1] - P_cam[:, 0]
    dP_du[:, -1] = P_cam[:, -1] - P_cam[:, -2]
    dP_dv[1:-1, :] = 0.5 * (P_cam[2:, :] - P_cam[:-2, :])
    dP_dv[0, :] = P_cam[1, :] - P_cam[0, :]
    dP_dv[-1, :] = P_cam[-1, :] - P_cam[-2, :]

    n_cam = F.normalize(torch.cross(dP_dv, dP_du, dim=-1), dim=-1)
    grid = torch.zeros_like(valid_t)
    grid[::stride, ::stride] = True
    sel = valid_t & grid & (depth_t > 0.01)

    p_c, n_c, c_rgb, z_sel = P_cam[sel], n_cam[sel], rgb_t[sel], depth_t[sel]
    up_ref = torch.tensor([0.0, 1.0, 0.0], device=depth_t.device).expand_as(n_c)
    e1_c = torch.cross(up_ref, n_c, dim=-1)
    deg = e1_c.norm(dim=-1) < 1e-4
    if deg.any():
        e1_c[deg] = torch.cross(torch.tensor([1.0, 0.0, 0.0], device=depth_t.device).expand(deg.sum(), 3), n_c[deg], dim=-1)
    e1_c = F.normalize(e1_c, dim=-1)
    e2_c = F.normalize(torch.cross(n_c, e1_c, dim=-1), dim=-1)
    R_local = torch.stack([e1_c, e2_c, n_c], dim=-1)

    R_c2w, t_c2w = c2w_t[:3, :3], c2w_t[:3, 3]
    means_w = p_c @ R_c2w.T + t_c2w
    quats_w = rotmat_to_quat_wxyz(R_c2w.unsqueeze(0) @ R_local)
    rx = (stride * scale_factor) * z_sel / fx
    ry = (stride * scale_factor) * z_sel / fy
    scales = torch.stack([rx, ry, torch.full_like(rx, 1e-4)], dim=-1)
    opacs = torch.full((means_w.shape[0],), opacity_val, device=depth_t.device, dtype=torch.float32)
    C0 = 0.28209479177387814
    sh0 = ((c_rgb - 0.5) / C0).unsqueeze(1)
    return means_w, quats_w, scales, opacs, sh0


def get_window_train_indices(test_idx: int, train_indices: List[int], k: int, span_step: int = 1) -> List[int]:
    arr = np.asarray(train_indices)
    if span_step == 1:
        order = np.argsort(np.abs(arr - test_idx))
        return sorted(arr[order[:k]].tolist())
    offsets = [-6, -4, -2, -1, 1, 2, 4, 6][:k]
    chosen = []
    for off in offsets:
        nearest = int(arr[np.argmin(np.abs(arr - (test_idx + off)))])
        if nearest not in chosen:
            chosen.append(nearest)
    while len(chosen) < k:
        for cand in arr[np.argsort(np.abs(arr - test_idx))]:
            if int(cand) not in chosen:
                chosen.append(int(cand))
                if len(chosen) == k:
                    break
    return sorted(chosen)


@torch.no_grad()
def main():
    device = torch.device("cuda")
    renderer = ShmRendererClient()
    try:
        split = json.loads((DATA_DIR / "split.json").read_text())
        meta = json.loads((DATA_DIR / "transforms.json").read_text())
        frames = meta["frames"]
        H, W = int(meta["h"]), int(meta["w"])
        K = np.array([
            [float(meta["fl_x"]), 0.0, float(meta["cx"])],
            [0.0, float(meta["fl_y"]), float(meta["cy"])],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        K_t = torch.from_numpy(K).to(device)

        mask_raw = cv2.imread(str(DATA_DIR / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
        mask_t = torch.from_numpy(mask_raw).to(device)

        train_set = set(split["train"])
        test_set = set(split["test"])
        train_indices = [i for i, f in enumerate(frames) if Path(f["file_path"]).stem in train_set]
        test_indices = [i for i, f in enumerate(frames) if Path(f["file_path"]).stem in test_set]

        feedforward_meta = {}

        # =====================================================================
        # PART A: Apple SHARP (`ml-sharp`) Feedforward 3DGS
        # =====================================================================
        print("\n=== Running Apple SHARP (ml-sharp) on 64 held-out views ===")
        sharp_ckpt = torch.load("/home/pratch/.cache/torch/hub/checkpoints/sharp_2572gikvuh.pt", weights_only=True, map_location="cpu")
        sharp_pred = create_predictor(PredictorParams())
        sharp_pred.load_state_dict(sharp_ckpt)
        sharp_pred.eval().to(device)
        del sharp_ckpt

        w_name = Path(frames[train_indices[0]]["file_path"]).name
        w_rgb = cv2.cvtColor(cv2.imread(str(DATA_DIR / "images" / w_name)), cv2.COLOR_BGR2RGB)
        wm, wq, ws, wc, wo = predict_sharp_gpu_masked(sharp_pred, w_rgb, K, mask_raw, device)
        _ = renderer.render("3dgs_linear", wm, wq, ws, wo, wc, torch.eye(4, device=device), K, W, H)
        torch.cuda.synchronize()

        for mid, mode in [("sharp_1view_native", "1view"), ("sharp_2view_flow_scaled", "2view_flow")]:
            out_dir = EXP_DIR / "outputs" / mid
            (out_dir / "renders").mkdir(parents=True, exist_ok=True)
            (out_dir / "depth_m").mkdir(parents=True, exist_ok=True)

            build_times, render_times, prim_counts = [], [], []
            diag_z_native, diag_z_tri = [], []

            for t_idx in tqdm.tqdm(test_indices, desc=mid):
                c2w_tgt = torch.tensor(frames[t_idx]["transform_matrix"], dtype=torch.float32, device=device)
                nbrs = get_window_train_indices(t_idx, train_indices, k=(1 if mode == "1view" else 2))

                rgb_list, gray_list, c2w_np_list = [], [], []
                for ni in nbrs:
                    nm = Path(frames[ni]["file_path"]).name
                    bgr = cv2.imread(str(DATA_DIR / "images" / nm))
                    rgb_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    gray_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                    c2w_np_list.append(np.asarray(frames[ni]["transform_matrix"], dtype=np.float32))

                torch.cuda.synchronize()
                t0 = time.perf_counter()

                if mode == "1view":
                    mc, qc, sc, col, opa = predict_sharp_gpu_masked(sharp_pred, rgb_list[0], K, mask_raw, device)
                    diag_z_native.append(float(mc[:, 2].median().item()))
                    mw, qw, sw = transform_cam_gaussians_to_world(
                        mc, qc, sc, torch.from_numpy(c2w_np_list[0]).to(device), scale_factor=1.0
                    )
                    colors_lin, opacs = col, opa
                else:
                    z_tri = triangulate_standoff_from_rgb_pair(
                        gray_list[0], gray_list[1], c2w_np_list[0], c2w_np_list[1], K, mask_raw
                    )
                    diag_z_tri.append(z_tri)
                    m_all, q_all, s_all, c_all, o_all = [], [], [], [], []
                    for rgb_i, c2w_i in zip(rgb_list, c2w_np_list):
                        mc, qc, sc, col, opa = predict_sharp_gpu_masked(sharp_pred, rgb_i, K, mask_raw, device)
                        # Subsample by 2 when fusing 2 SHARP clouds (~650k total Gaussians)
                        mc, qc, sc, col, opa = mc[::2], qc[::2], sc[::2], col[::2], opa[::2]
                        z_med_sharp = float(mc[:, 2].median().item())
                        diag_z_native.append(z_med_sharp)
                        s_fac = z_tri / max(z_med_sharp, 1e-4)
                        mw, qw, sw = transform_cam_gaussians_to_world(
                            mc, qc, sc, torch.from_numpy(c2w_i).to(device), scale_factor=s_fac
                        )
                        m_all.append(mw)
                        q_all.append(qw)
                        s_all.append(sw * 1.35)
                        c_all.append(col)
                        o_all.append(opa * 0.70)
                    mw = torch.cat(m_all, dim=0)
                    qw = torch.cat(q_all, dim=0)
                    sw = torch.cat(s_all, dim=0)
                    colors_lin = torch.cat(c_all, dim=0)
                    opacs = torch.cat(o_all, dim=0)

                torch.cuda.synchronize()
                t1 = time.perf_counter()

                rgb_np, depth_np, dt_r = renderer.render("3dgs_linear", mw, qw, sw, opacs, colors_lin, c2w_tgt, K, W, H)

                build_times.append(t1 - t0)
                render_times.append(dt_r)
                prim_counts.append(int(mw.shape[0]))

                name = Path(frames[t_idx]["file_path"]).name
                stem = Path(name).stem
                cv2.imwrite(str(out_dir / "renders" / name), cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))
                np.save(str(out_dir / "depth_m" / f"{stem}.npy"), depth_np.astype(np.float32))

            feedforward_meta[mid] = {
                "build_time_s": float(np.mean(build_times)),
                "render_fps": 1.0 / float(np.mean(render_times)),
                "num_primitives": int(np.mean(prim_counts)),
                "median_native_sharp_z_m": float(np.median(diag_z_native)),
                "median_rgb_triangulated_z_m": float(np.median(diag_z_tri)) if diag_z_tri else None,
            }
            print(f"  {mid}: build={feedforward_meta[mid]['build_time_s']:.3f}s | fps={feedforward_meta[mid]['render_fps']:.1f} | native_z={feedforward_meta[mid]['median_native_sharp_z_m']:.3f}m")

        del sharp_pred
        torch.cuda.empty_cache()

        # =====================================================================
        # PART B: Meta VGGT-1B (CVPR 2025 Best Paper) -> 2DGS Surfels
        # =====================================================================
        print("\n=== Running Meta VGGT-1B (facebook/VGGT-1B) on 64 held-out views ===")
        vggt_model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to(device)

        w_paths = [str(DATA_DIR / "images" / Path(frames[train_indices[j]]["file_path"]).name) for j in range(4)]
        w_imgs = load_and_preprocess_images(w_paths, mode="crop").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = vggt_model(w_imgs)
        torch.cuda.synchronize()

        for k_views, span_step, run_tag in [(4, 1, "k4"), (8, 2, "k8")]:
            variants = (
                [("vggt_k4_naive_sim3_2dgs", False), ("vggt_k4_calib_2dgs", True)]
                if k_views == 4
                else [("vggt_k8_calib_2dgs", True)]
            )
            for mid, _ in variants:
                (EXP_DIR / "outputs" / mid / "renders").mkdir(parents=True, exist_ok=True)
                (EXP_DIR / "outputs" / mid / "depth_m").mkdir(parents=True, exist_ok=True)

            stats = {mid: {"build": [], "render": [], "prims": [], "f_vggt_px": [], "s_cam": [], "s_total": []} for mid, _ in variants}

            for t_idx in tqdm.tqdm(test_indices, desc=f"VGGT-{run_tag}"):
                nbrs = get_window_train_indices(t_idx, train_indices, k=k_views, span_step=span_step)
                img_paths = [str(DATA_DIR / "images" / Path(frames[ni]["file_path"]).name) for ni in nbrs]
                c2w_nbrs = [np.asarray(frames[ni]["transform_matrix"], dtype=np.float32) for ni in nbrs]
                rgb_nbrs_gpu = [
                    torch.from_numpy(
                        cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    ).to(device)
                    for p in img_paths
                ]
                c2w_tgt = torch.tensor(frames[t_idx]["transform_matrix"], dtype=torch.float32, device=device)

                imgs_in = load_and_preprocess_images(img_paths, mode="crop").to(device)
                Hv, Wv = imgs_in.shape[-2:]
                f_true_v = float(K[0, 0] * (Wv / W))

                torch.cuda.synchronize()
                t_net0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    preds = vggt_model(imgs_in)
                ext_v, intr_v = pose_encoding_to_extri_intri(preds["pose_enc"], (Hv, Wv))
                torch.cuda.synchronize()
                t_net = time.perf_counter() - t_net0

                R_v = ext_v[0, :, :3, :3].float().cpu().numpy()
                t_v = ext_v[0, :, :3, 3].float().cpu().numpy()
                centers_v = -np.einsum("sji,sj->si", R_v, t_v)
                centers_m = np.stack([c[:3, 3] for c in c2w_nbrs], axis=0)

                ratios = []
                for i in range(k_views):
                    for j in range(i + 1, k_views):
                        dv = np.linalg.norm(centers_v[i] - centers_v[j])
                        dm = np.linalg.norm(centers_m[i] - centers_m[j])
                        if dv > 1e-5:
                            ratios.append(dm / dv)
                s_cam = float(np.median(ratios)) if ratios else 0.15
                f_vggt = float(intr_v[0, :, 0, 0].median().item())

                depth_up = F.interpolate(
                    preds["depth"][0].permute(0, 3, 1, 2).float(), size=(H, W), mode="bilinear", align_corners=False
                ).squeeze(1)
                conf_up = F.interpolate(
                    preds["depth_conf"][0].unsqueeze(1).float(), size=(H, W), mode="bilinear", align_corners=False
                ).squeeze(1)
                conf_thresh = torch.quantile(conf_up.reshape(k_views, -1), 0.20, dim=-1)[:, None, None]
                valid_v = mask_t.unsqueeze(0) & (conf_up >= conf_thresh)

                for mid, use_focal_calib in variants:
                    torch.cuda.synchronize()
                    t_b0 = time.perf_counter()
                    s_tot = s_cam * (f_true_v / f_vggt) if use_focal_calib else s_cam

                    stride = 2 if k_views == 4 else 3
                    opa_val = 0.78 if k_views == 4 else 0.65
                    parts = [
                        frame_depth_to_2dgs_surfels(
                            rgb_nbrs_gpu[s_i],
                            depth_up[s_i] * s_tot,
                            torch.from_numpy(c2w_nbrs[s_i]).to(device),
                            K_t,
                            valid_v[s_i],
                            stride=stride,
                            scale_factor=1.45,
                            opacity_val=opa_val,
                        )
                        for s_i in range(k_views)
                    ]
                    means = torch.cat([p[0] for p in parts], dim=0)
                    quats = torch.cat([p[1] for p in parts], dim=0)
                    scales = torch.cat([p[2] for p in parts], dim=0)
                    opacs = torch.cat([p[3] for p in parts], dim=0)
                    colors = torch.cat([p[4] for p in parts], dim=0)
                    torch.cuda.synchronize()
                    t_build = t_net + (time.perf_counter() - t_b0)

                    rgb_np, depth_np, dt_r = renderer.render("2dgs_sh0", means, quats, scales, opacs, colors, c2w_tgt, K, W, H)

                    name = Path(frames[t_idx]["file_path"]).name
                    stem = Path(name).stem
                    out_dir = EXP_DIR / "outputs" / mid
                    cv2.imwrite(str(out_dir / "renders" / name), cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))
                    np.save(str(out_dir / "depth_m" / f"{stem}.npy"), depth_np.astype(np.float32))

                    stats[mid]["build"].append(t_build)
                    stats[mid]["render"].append(dt_r)
                    stats[mid]["prims"].append(int(means.shape[0]))
                    stats[mid]["f_vggt_px"].append(f_vggt * (W / Wv))
                    stats[mid]["s_cam"].append(s_cam)
                    stats[mid]["s_total"].append(s_tot)

            for mid, _ in variants:
                feedforward_meta[mid] = {
                    "build_time_s": float(np.mean(stats[mid]["build"])),
                    "render_fps": 1.0 / float(np.mean(stats[mid]["render"])),
                    "num_primitives": int(np.mean(stats[mid]["prims"])),
                    "median_vggt_focal_640px": float(np.median(stats[mid]["f_vggt_px"])),
                    "true_focal_640px": float(K[0, 0]),
                    "median_s_cam": float(np.median(stats[mid]["s_cam"])),
                    "median_s_total": float(np.median(stats[mid]["s_total"])),
                }
                print(
                    f"  {mid}: build={feedforward_meta[mid]['build_time_s']:.3f}s | fps={feedforward_meta[mid]['render_fps']:.1f} | "
                    f"f_vggt={feedforward_meta[mid]['median_vggt_focal_640px']:.1f}px (vs {K[0,0]:.1f}px)"
                )

        (EXP_DIR / "outputs/feedforward_runtime_meta.json").write_text(json.dumps(feedforward_meta, indent=2))
        print(f"\nSaved {EXP_DIR / 'outputs/feedforward_runtime_meta.json'}")
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
