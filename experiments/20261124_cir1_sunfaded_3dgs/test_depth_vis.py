#!/usr/bin/env python3
"""
test_depth_vis.py

Verifies depth colormapping, contrast, and 4-panel synchronization on sample frames.
"""

import sys
import os
from pathlib import Path
import cv2
import numpy as np
import torch

EXP_DIR = Path("experiments/20261124_cir1_sunfaded_3dgs")
ROOT_DIR = EXP_DIR.parent.parent
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"

sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)

os.environ["CUDA_HOME"] = "/usr/local/cuda-11.8"
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser
from gsplat.rendering import rasterization

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Loading dataset parser...")
    parser = Parser(str(EXP_DIR / "data_cir1"), factor=1, normalize=True, test_every=16)
    
    ckpt_path = str(EXP_DIR / "results_vanilla_sh3_fixedpose" / "ckpts" / "ckpt_14999_rank0.pt")
    print(f"Loading checkpoint {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)
    splats = {k: v.to(device) for k, v in ckpt["splats"].items()}
    colors_sh = torch.cat([splats["sh0"], splats["shN"]], dim=1)
    
    # Chassis mask
    mask_path = EXP_DIR / "static_chassis_mask.png"
    c_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 128

    sample_indices = [10, 100, 300, 600, 900]
    out_dir = EXP_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx in sample_indices:
        rgb_path = parser.image_paths[idx]
        gt_bgr = cv2.imread(rgb_path)
        
        # Load corresponding depth
        depth_name = Path(rgb_path).name
        depth_path = ROOT_DIR / "preprocess" / "output" / "depth" / "cir1" / depth_name
        d405_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) # uint16 mm
        
        # Rasterize 3DGS
        c2w = torch.from_numpy(parser.camtoworlds[idx]).float().to(device).unsqueeze(0)
        K = torch.from_numpy(parser.Ks_dict[parser.camera_ids[idx]]).float().to(device).unsqueeze(0)
        H, W = gt_bgr.shape[:2]

        with torch.no_grad():
            renders, alphas, _ = rasterization(
                means=splats["means"], quats=splats["quats"], scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]), colors=colors_sh,
                viewmats=torch.linalg.inv(c2w), Ks=K, width=W, height=H, sh_degree=3, render_mode="RGB+ED"
            )

        pred_rgb = np.clip(renders[0, :, :, :3].cpu().numpy() * 255, 0, 255).astype(np.uint8)
        pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
        pred_depth = renders[0, :, :, 3].cpu().numpy()
        pred_alpha = alphas[0, :, :, 0].cpu().numpy()

        # Colormap D405 depth
        # Range on vessel wall is ~680mm to 820mm
        d405_valid = (d405_raw > 400) & (d405_raw < 1200)
        d405_norm = np.clip((d405_raw.astype(np.float32) - 680.0) / (820.0 - 680.0), 0.0, 1.0)
        d405_color = cv2.applyColorMap((d405_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        d405_color[~d405_valid] = [20, 20, 20] # dark gray for dropouts/occlusions

        # Colormap 3DGS depth
        # In normalized scene, wall surface is around 1.10 to 1.35
        gs_norm = np.clip((pred_depth - 1.10) / (1.35 - 1.10), 0.0, 1.0)
        gs_color = cv2.applyColorMap((gs_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        gs_color[pred_alpha < 0.5] = [20, 20, 20]

        # Apply chassis mask dimming
        gt_bgr[~c_mask] = (gt_bgr[~c_mask] * 0.35).astype(np.uint8)
        pred_bgr[~c_mask] = (pred_bgr[~c_mask] * 0.35).astype(np.uint8)
        d405_color[~c_mask] = (d405_color[~c_mask] * 0.35).astype(np.uint8)
        gs_color[~c_mask] = (gs_color[~c_mask] * 0.35).astype(np.uint8)

        # Annotations
        cv2.putText(gt_bgr, f"1. D405 Color Frame (GT) | F{idx:04d}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(d405_color, f"2. D405 Hardware Depth Sensor", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(d405_color, f"Standoff: 680-820mm (Turbo)", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        cv2.putText(pred_bgr, f"3. 3DGS Color Render (Vanilla SH=3)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(gs_color, f"4. 3DGS Reconstructed Depth Map", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(gs_color, f"Expected Depth (ED Rasterization)", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        # Assemble 2x2 grid
        top_row = np.hstack([gt_bgr, d405_color])
        bot_row = np.hstack([pred_bgr, gs_color])
        grid = np.vstack([top_row, bot_row])

        out_img_path = out_dir / f"depth_4panel_f{idx:04d}.png"
        cv2.imwrite(str(out_img_path), grid)
        print(f"Saved sample 4-panel grid to {out_img_path}")

if __name__ == "__main__":
    main()
