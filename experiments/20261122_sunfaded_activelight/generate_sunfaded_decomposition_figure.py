#!/usr/bin/env python3
import cv2
import numpy as np
from pathlib import Path
import shutil

def create_sunfaded_figure():
    base_dir = Path("experiments/20261122_sunfaded_activelight")
    frame_id = "0035"
    step = "14999"

    path_sh0 = base_dir / "results_sunfaded_sh0" / "renders" / f"val_step{step}_{frame_id}.png"
    path_sh1 = base_dir / "results_sunfaded_sh1" / "renders" / f"val_step{step}_{frame_id}.png"
    path_unweighted = base_dir / "results_sunfaded_unweighted" / "renders" / f"val_step{step}_{frame_id}.png"

    if not path_sh0.exists():
        print(f"Error: {path_sh0} not found!")
        return

    comp_sh0 = cv2.imread(str(path_sh0))
    comp_sh1 = cv2.imread(str(path_sh1))
    comp_unw = cv2.imread(str(path_unweighted))

    # In train_sunfaded.py, composite width is 5 * panel_width
    H, total_W, C = comp_sh0.shape
    W = total_W // 5

    gt = comp_sh0[:, 0*W:1*W]
    render_sh0 = comp_sh0[:, 1*W:2*W]
    albedo_sh0 = comp_sh0[:, 2*W:3*W]
    shading_sh0 = comp_sh0[:, 3*W:4*W]
    depth_sh0 = comp_sh0[:, 4*W:5*W]

    render_sh1 = comp_sh1[:, 1*W:2*W]
    albedo_sh1 = comp_sh1[:, 2*W:3*W]

    # Compute PSNRs
    def get_psnr(p, t):
        mse = np.mean((p.astype(float) - t.astype(float))**2)
        return 10 * np.log10(255**2 / (mse + 1e-10))

    psnr_sh0 = get_psnr(render_sh0, gt)
    psnr_sh1 = get_psnr(render_sh1, gt)

    print(f"Frame {frame_id} PSNR:")
    print(f"  SunFaded SH=0: {psnr_sh0:.2f} dB")
    print(f"  SunFaded SH=1: {psnr_sh1:.2f} dB")

    # Inset on weld seam defect center
    iy1, iy2, ix1, ix2 = 160, 320, 180, 380

    def annotate_panel(panel, title, subtitle=None, subcolor=(0, 255, 255)):
        vis = panel.copy()
        cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), (0, 255, 255), 2)
        banner = np.zeros((56, W, 3), dtype=np.uint8)
        cv2.putText(banner, title, (12, 26), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        if subtitle:
            cv2.putText(banner, subtitle, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, subcolor, 1, cv2.LINE_AA)
        vis_with_banner = np.vstack([banner, vis])

        # Crop inset and zoom 2x
        crop = panel[iy1:iy2, ix1:ix2]
        crop_zoom = cv2.resize(crop, (W, int(W * (iy2 - iy1) / (ix2 - ix1))))
        inset_banner = np.zeros((30, W, 3), dtype=np.uint8)
        cv2.putText(inset_banner, "2x Defect Inset", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        full_col = np.vstack([vis_with_banner, inset_banner, crop_zoom])
        return full_col

    col_gt = annotate_panel(gt, "Ground Truth", "Real D405 Image", (200, 200, 200))
    col_render = annotate_panel(render_sh0, "SunFaded Render", f"PSNR: {psnr_sh0:.2f} dB", (0, 255, 0))
    col_albedo = annotate_panel(albedo_sh0, "Intrinsic Albedo", "Unlit Diffuse (De-lit)", (0, 220, 255))
    col_shading = annotate_panel(shading_sh0, "Active Shading S", "Neural Tile + 1/d^2 Prior", (255, 180, 0))
    col_depth = annotate_panel(depth_sh0, "Estimated Depth", "Continuous Surface", (180, 100, 255))

    comparison = np.hstack([col_gt, col_render, col_albedo, col_shading, col_depth])

    # Header for the full figure
    fig_H, fig_W, _ = comparison.shape
    top_header = np.zeros((70, fig_W, 3), dtype=np.uint8)
    cv2.putText(top_header, "CVPR 2026 SunFaded: Illumination-Aware 3DGS on HERO 2.1 Inspection Robot", 
                (25, 32), cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(top_header, "Physical Decoupling of Intrinsic Weld Surface Albedo from Camera-Mounted Active Flashlight Shading (livox_record_longdefect1)", 
                (25, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    final_figure = np.vstack([top_header, comparison])

    out_path = base_dir / "sunfaded_val0035_decomposition.png"
    cv2.imwrite(str(out_path), final_figure)
    print(f"Saved comparison figure to {out_path} ({final_figure.shape})")

    # Copy to artifact directory
    artifact_dir = Path("/home/pratch/.gemini/antigravity/brain/f4ab6c9c-f33e-486b-95cf-bbe37bf50c19")
    if artifact_dir.exists():
        art_path = artifact_dir / "sunfaded_val0035_decomposition.png"
        shutil.copy(str(out_path), str(art_path))
        print(f"Copied figure to artifact path: {art_path}")

if __name__ == "__main__":
    create_sunfaded_figure()
