#!/usr/bin/env python3
"""
export_viewer.py — export the cir1 fused-pose 3DGS models for the web visualizer (visualizer/).

Writes viewer_export/ (symlinked as visualizer/cir1):
  scene_data.json      frames in trajectory order: fused metric OpenCV c2w, file name, time, held-out flag,
                       D405 standoff (mm, scaled by the BA depth scale), + overview camera for the 3D view
  <model>.splat        Gaussians in METRIC FAST-LIO2 world coords (gsplat normalisation inverted with the
                       Parser's own transform), antimatter15 .splat layout (pos, scale, rgba, rot)
  renders_<model>/     a render of EVERY frame (JPG) from that model at its own training poses
  gt_images ->         preprocess/output/images/cir1_undistorted
Usage: python export_viewer.py [--device cuda:0]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"
from datasets.colmap import Parser  # noqa: E402
from gsplat.rendering import rasterization  # noqa: E402

OUT = HERE / "viewer_export"
SH_C0 = 0.28209479177387814
TEST_EVERY = 16
MODELS = {  # viewer id -> condition
    "fused": "D2_fused_und_robotmask",
    "orig": "A_orig",
}


def rotmat2quat_wxyz(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def load(cond, device):
    p = Parser(data_dir=str(HERE / "data" / cond), factor=1, normalize=True, test_every=TEST_EVERY)
    s = torch.load(HERE / "results" / cond / "ckpts" / "ckpt_14999_rank0.pt", map_location=device)["splats"]
    return p, s


def export_splat(p, s, path):
    Tinv = np.linalg.inv(p.transform)
    sc = np.cbrt(np.linalg.det(Tinv[:3, :3]))
    Rn = Tinv[:3, :3] / sc
    mu = s["means"].cpu().numpy() @ Tinv[:3, :3].T + Tinv[:3, 3]
    scales = np.exp(s["scales"].cpu().numpy()) * sc
    q = s["quats"].cpu().numpy()
    q = quat_mul(rotmat2quat_wxyz(Rn)[None], q / np.linalg.norm(q, axis=1, keepdims=True))
    rgb = 0.5 + SH_C0 * s["sh0"].cpu().numpy()[:, 0]
    alpha = torch.sigmoid(s["opacities"]).cpu().numpy()
    order = np.argsort(-scales.prod(1) * alpha)
    out = np.zeros(len(order), dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    out["pos"], out["scale"] = mu[order], scales[order]
    out["rgba"] = np.clip(np.concatenate([rgb, alpha[:, None]], 1)[order] * 255, 0, 255)
    out["rot"] = np.clip(q[order] * 128 + 128, 0, 255)
    out.tofile(path)
    return len(out), sc


@torch.no_grad()
def render_all(p, s, outdir, device):
    outdir.mkdir(parents=True, exist_ok=True)
    colors = torch.cat([s["sh0"], s["shN"]], 1)
    sh = int(np.sqrt(colors.shape[1]) - 1)
    for i, name in enumerate(tqdm.tqdm(p.image_names, desc=outdir.name)):
        c2w = torch.from_numpy(p.camtoworlds[i]).float().to(device)[None]
        K = torch.from_numpy(p.Ks_dict[p.camera_ids[i]]).float().to(device)[None]
        r, _, _ = rasterization(s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"]),
                                colors, torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh, near_plane=0.01, far_plane=10.0)
        img = (r[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / name.replace(".png", ".jpg")), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    clean = json.loads((ROOT / "preprocess/output/odometry/cir1/transforms_fused_final_clean.json").read_text())
    s_depth = float(clean.get("depth_scale_d405", 1.0))
    frames_in = sorted(clean["frames"], key=lambda f: Path(f["file_path"]).name)
    t0 = frames_in[0]["timestamp"]
    dep = ROOT / "preprocess/output/depth/cir1_undistorted"
    mask = cv2.imread(str(HERE / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128

    frames, val_idx = [], 0
    for k, f in enumerate(frames_in):
        name = Path(f["file_path"]).name
        d = cv2.imread(str(dep / name), cv2.IMREAD_UNCHANGED).astype(np.float64) * 1e-4 * s_depth
        ok = mask & (d > 0.04) & (d < 0.18)
        is_val = k % TEST_EVERY == 0
        frames.append({"id": k, "file_name": name, "render_name": name.replace(".png", ".jpg"),
                       "timestamp": round(f["timestamp"] - t0, 3), "is_val": is_val,
                       "val_idx": val_idx if is_val else -1, "c2w": f["transform_matrix"],
                       "standoff_mm": round(float(np.median(d[ok]) * 1000), 1) if ok.any() else None})
        val_idx += int(is_val)

    # Overview: look along the vessel axis (normal of the trajectory arc) at the arc centroid
    C = np.array([np.array(f["c2w"])[:3, 3] for f in frames])
    cen = C.mean(0)
    w, V = np.linalg.eigh(np.cov((C - cen).T))
    axis, major = V[:, 0], V[:, 2]
    extent = np.ptp((C - cen) @ major)
    overview = {"position": (cen + axis * 1.6 * extent).tolist(), "target": cen.tolist(),
                "up": np.cross(axis, major).tolist()}
    path_len = float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum())

    scene = {"name": "cir1 — fused poses (2026-11-25)",
             "intrinsics": {"fx": clean["fl_x"], "fy": clean["fl_y"], "cx": clean["cx"], "cy": clean["cy"],
                            "w": clean["w"], "h": clean["h"]},
             "num_frames": len(frames), "num_val_frames": val_idx, "path_length_m": round(path_len, 3),
             "overview": overview, "frames": frames}
    (OUT / "scene_data.json").write_text(json.dumps(scene))
    print(f"scene_data.json: {len(frames)} frames ({val_idx} held-out), path {path_len:.2f} m")

    gt = OUT / "gt_images"
    if not gt.exists():
        gt.symlink_to(ROOT / "preprocess/output/images/cir1_undistorted")

    names_ref = [f["file_name"] for f in frames]
    for mid, cond in MODELS.items():
        p, s = load(cond, args.device)
        assert list(p.image_names) == names_ref, "frame order mismatch"
        n, sc = export_splat(p, s, OUT / f"{mid}.splat")
        print(f"{mid}.splat: {n} splats (normalisation scale {sc:.4f} m/unit)")
        render_all(p, s, OUT / f"renders_{mid}", args.device)


if __name__ == "__main__":
    main()
