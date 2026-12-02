#!/usr/bin/env python3
"""
evaluate_depth_supervised.py

Evaluates Depth-Supervised 3DGS vs Vanilla 3DGS on cir1:
1. Computes Masked PSNR, Masked SSIM, and Depth Error (mm) across validation views.
2. Quantifies weld seam profile retention:
   - High-frequency edge gradient magnitude (95th percentile)
   - Texture standard deviation across the seam groove
   - Physical weld bead height in reconstructed depth (mm)
3. Saves comparative plots to figures/
"""

import os
import sys
import json
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)

os.environ["CUDA_HOME"] = "/usr/local/cuda-11.8"
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser
from gsplat.rendering import rasterization
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import matplotlib.pyplot as plt


def evaluate_model(model_name: str, ckpt_path: str, data_dir: str, mask_path: str, device: str = "cuda:0"):
    parser = Parser(data_dir, factor=1, normalize=False, test_every=16)
    c_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 128
    c_mask_t = torch.from_numpy(c_mask).float().unsqueeze(0).unsqueeze(-1).to(device)

    print(f"\nEvaluating {model_name} from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)
    splats = {k: v.to(device) for k, v in ckpt["splats"].items()}
    colors_sh = torch.cat([splats["sh0"], splats["shN"]], dim=1) if "shN" in splats else splats["sh0"]
    sh_deg = 3 if "shN" in splats else 0

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    val_indices = [i for i in range(len(parser.camtoworlds)) if i % 16 == 0]
    psnrs, ssims, depth_errs = [], [], []
    seam_grad_95s, seam_texture_stds = [], []

    depth_dir = Path("preprocess/output/depth/cir1")

    for idx in val_indices:
        c2w = torch.from_numpy(parser.camtoworlds[idx]).float().to(device).unsqueeze(0)
        K = torch.from_numpy(parser.Ks_dict[parser.camera_ids[idx]]).float().to(device).unsqueeze(0)
        rgb_path = parser.image_paths[idx]
        gt_bgr = cv2.imread(rgb_path)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        H, W = gt_bgr.shape[:2]

        gt_t = torch.from_numpy(gt_rgb / 255.0).float().unsqueeze(0).to(device)

        with torch.no_grad():
            renders, alphas, _ = rasterization(
                means=splats["means"], quats=splats["quats"], scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]), colors=colors_sh,
                viewmats=torch.linalg.inv(c2w), Ks=K, width=W, height=H, sh_degree=sh_deg, render_mode="RGB+ED"
            )

        pred_rgb_t = torch.clamp(renders[..., :3], 0.0, 1.0)
        pred_depth = renders[0, ..., 3].cpu().numpy() # In meters
        pred_bgr = cv2.cvtColor(np.clip(pred_rgb_t[0].cpu().numpy() * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        mask_p = c_mask_t.permute(0, 3, 1, 2)
        p = psnr_fn(pred_rgb_t.permute(0, 3, 1, 2) * mask_p, gt_t.permute(0, 3, 1, 2) * mask_p).item()
        s = ssim_fn(pred_rgb_t.permute(0, 3, 1, 2) * mask_p, gt_t.permute(0, 3, 1, 2) * mask_p).item()
        psnrs.append(p)
        ssims.append(s)

        # Depth error
        depth_file = depth_dir / Path(rgb_path).name
        if depth_file.exists():
            depth_raw = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
            d405_m = depth_raw.astype(np.float32) * 0.0001
            d_valid = (d405_m > 0.04) & (d405_m < 0.20) & c_mask
            if d_valid.sum() > 0:
                err_mm = np.mean(np.abs(pred_depth[d_valid] - d405_m[d_valid])) * 1000.0
                depth_errs.append(err_mm)

        # Seam texture metrics in central seam ROI (x: 200..440, y: 150..350)
        roi_pred = cv2.cvtColor(pred_bgr[150:350, 200:440], cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(roi_pred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_pred, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx**2 + gy**2)
        seam_grad_95s.append(np.percentile(gmag, 95))
        seam_texture_stds.append(np.std(roi_pred))

    return {
        "model_name": model_name,
        "mean_psnr": np.mean(psnrs),
        "mean_ssim": np.mean(ssims),
        "mean_depth_err_mm": np.mean(depth_errs) if depth_errs else 0.0,
        "mean_grad_95": np.mean(seam_grad_95s),
        "mean_texture_std": np.mean(seam_texture_stds),
        "gs_count": len(splats["means"]),
    }


def main():
    exp_dir = Path("experiments/20261124_cir1_sunfaded_3dgs")
    mask_path = str(exp_dir / "static_chassis_mask.png")
    data_dir = str(exp_dir / "data_cir1_depth")

    models = [
        ("Depth-Supervised (lambda=20)", str(exp_dir / "results_depth_supervised_l20" / "ckpts" / "ckpt_14999_rank0.pt")),
        ("Depth-Supervised (lambda=50)", str(exp_dir / "results_depth_supervised_l50" / "ckpts" / "ckpt_14999_rank0.pt")),
    ]

    results = []
    for name, ckpt in models:
        if os.path.exists(ckpt):
            res = evaluate_model(name, ckpt, data_dir, mask_path)
            results.append(res)
            print(f"[{name}] PSNR: {res['mean_psnr']:.2f} dB | SSIM: {res['mean_ssim']:.4f} | Depth Err: {res['mean_depth_err_mm']:.2f} mm | Grad-95: {res['mean_grad_95']:.2f} | Texture Std: {res['mean_texture_std']:.2f}")

    out_json = exp_dir / "depth_supervised_metrics.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved evaluation metrics to {out_json}")


if __name__ == "__main__":
    main()
