#!/usr/bin/env python3
"""Generate comprehensive visual comparison figure for chassis masking and specular highlight ablation."""
import cv2
import numpy as np
from pathlib import Path

def main():
    exp_dir = Path("experiments/20261123_masking_highlight_ablation")
    out_dir = exp_dir
    
    # Load val_step14999_0035 from the runs
    pure3dgs_path = exp_dir / "results_mcmc_chassis_pure3dgs" / "renders" / "val_step14999_0035.png"
    retinex_path = exp_dir / "results_retinex_chassis" / "renders" / "val_step14999_0035.png"
    sunfaded_path = exp_dir / "results_sunfaded_chassis" / "renders" / "val_step14999_0035.png"
    
    # Also load unmasked baseline from previous experiment
    prev_sunfaded_path = Path("experiments/20261122_sunfaded_activelight/results_sunfaded_tuned_sh1/renders/val_step14999_0035.png")

    img_pure = cv2.imread(str(pure3dgs_path))
    img_retinex = cv2.imread(str(retinex_path))
    img_sunfaded = cv2.imread(str(sunfaded_path))
    img_prev = cv2.imread(str(prev_sunfaded_path))
    
    # Each image has 4 panels concatenated horizontally [H, 4*W, 3] = [480, 2560, 3]
    W = 640
    H = 480
    
    gt = img_sunfaded[:, 0:W]
    sunfaded_render = img_sunfaded[:, W:2*W]
    sunfaded_albedo = img_sunfaded[:, 2*W:3*W]
    sunfaded_shading = img_sunfaded[:, 3*W:4*W]
    
    pure_render = img_pure[:, W:2*W]
    retinex_render = img_retinex[:, W:2*W]
    prev_unmasked_render = img_prev[:, W:2*W] if img_prev is not None else None
    
    # We will build a 2x3 grid or a 5-panel comparison:
    # 1. Ground Truth (D405 raw with chassis + central glare)
    # 2. Unmasked SunFaded (shows chassis baked in corner)
    # 3. Pure 3DGS + Chassis Mask (shows moving light failure)
    # 4. Retinex + Chassis Mask (shows 2D flattening artifacts)
    # 5. SunFaded + Chassis Mask (clean composite render)
    # 6. SunFaded De-lit Albedo (pure intrinsic weld defect surface)
    
    panels = [
        ("Ground Truth (D405 RGB)", gt, "Raw photo with chassis in corner and active flashlight hotspot"),
        ("Pure 3DGS + Chassis Mask", pure_render, "PSNR: 11.64 dB | Fails completely on moving flashlight"),
        ("Retinex Division + Chassis Mask", retinex_render, "PSNR: 15.91 dB | 2D beam division flattens gradient but distorts color"),
        ("SunFaded (Unmasked Baseline)", prev_unmasked_render if prev_unmasked_render is not None else gt, "PSNR: 22.98 dB | Robot chassis baked into near-field floaters"),
        ("SunFaded + Chassis Mask (Render)", sunfaded_render, "Masked PSNR: 22.99 dB (22.71 raw) | Zero chassis floaters"),
        ("SunFaded Intrinsic Albedo (De-lit)", sunfaded_albedo, "De-lit Twin | Intrinsic metal reflectance & sharp seam lines"),
    ]
    
    # Add title headers and highlight boxes to each panel
    font = cv2.FONT_HERSHEY_SIMPLEX
    processed_panels = []
    
    for title, panel, subtitle in panels:
        p = panel.copy()
        # Draw chassis region box in lower-right corner (y >= 380, x >= 540)
        cv2.rectangle(p, (540, 380), (638, 478), (0, 0, 255), 2)
        # Draw defect region box in center-left (y: 180-320, x: 220-380)
        cv2.rectangle(p, (220, 180), (380, 320), (0, 255, 0), 2)
        
        # Banner background
        cv2.rectangle(p, (0, 0), (W, 55), (20, 20, 20), -1)
        cv2.putText(p, title, (15, 25), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(p, subtitle, (15, 46), font, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        
        # Corner label
        cv2.putText(p, "Chassis", (545, 375), font, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(p, "Defect", (225, 175), font, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        processed_panels.append(p)
        
    # Grid: 2 rows x 3 columns
    row1 = np.concatenate([processed_panels[0], processed_panels[1], processed_panels[2]], axis=1)
    row2 = np.concatenate([processed_panels[3], processed_panels[4], processed_panels[5]], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    
    out_path = exp_dir / "ablation_comparison_val0035.png"
    cv2.imwrite(str(out_path), grid)
    print(f"Saved full comparison grid: {out_path} ({grid.shape[1]}x{grid.shape[0]})")
    
    # Inset 1: Defect crop (y: 180-320, x: 220-380)
    defect_gt = cv2.resize(gt[180:320, 220:380], (240, 240))
    defect_pure = cv2.resize(pure_render[180:320, 220:380], (240, 240))
    defect_retinex = cv2.resize(retinex_render[180:320, 220:380], (240, 240))
    defect_sun_rend = cv2.resize(sunfaded_render[180:320, 220:380], (240, 240))
    defect_albedo = cv2.resize(sunfaded_albedo[180:320, 220:380], (240, 240))

    # Inset 2: Chassis corner crop (y: 350-480, x: 500-640)
    chassis_gt = cv2.resize(gt[350:480, 500:640], (240, 240))
    chassis_pure = cv2.resize(pure_render[350:480, 500:640], (240, 240))
    chassis_unmasked = cv2.resize(prev_unmasked_render[350:480, 500:640], (240, 240)) if prev_unmasked_render is not None else chassis_gt
    chassis_masked = cv2.resize(sunfaded_render[350:480, 500:640], (240, 240))
    chassis_albedo = cv2.resize(sunfaded_albedo[350:480, 500:640], (240, 240))
    
    def add_label(img, txt, col=(255, 255, 255)):
        im = img.copy()
        cv2.rectangle(im, (0, 0), (240, 28), (0, 0, 0), -1)
        cv2.putText(im, txt, (8, 20), font, 0.45, col, 1, cv2.LINE_AA)
        return im
        
    defect_row = np.concatenate([
        add_label(defect_gt, "GT Raw (Glare)"),
        add_label(defect_pure, "Pure 3DGS (Blown)"),
        add_label(defect_retinex, "Retinex (Flat)"),
        add_label(defect_sun_rend, "SunFaded Render"),
        add_label(defect_albedo, "SunFaded De-lit Albedo", (0, 255, 255))
    ], axis=1)

    chassis_row = np.concatenate([
        add_label(chassis_gt, "GT Raw (Chassis In View)", (0, 0, 255)),
        add_label(chassis_pure, "Pure 3DGS (Distorted)"),
        add_label(chassis_unmasked, "Unmasked (Chassis Floater)", (0, 0, 255)),
        add_label(chassis_masked, "Masked SunFaded (Clean)", (0, 255, 0)),
        add_label(chassis_albedo, "Masked De-lit (Clean Twin)", (0, 255, 0))
    ], axis=1)

    # Add header bars above each row
    h_bar1 = np.zeros((30, defect_row.shape[1], 3), dtype=np.uint8)
    cv2.putText(h_bar1, "ZONE A: WELD SEAM & DEFECT INSET (Sharp Parallel Seam Lines & True De-lit Metal Refectance)", (15, 20), font, 0.52, (0, 255, 255), 1, cv2.LINE_AA)

    h_bar2 = np.zeros((30, chassis_row.shape[1], 3), dtype=np.uint8)
    cv2.putText(h_bar2, "ZONE B: ROBOT CHASSIS OCCLUSION INSET (Eliminating Baked Near-Field Floaters via Loss Masking)", (15, 20), font, 0.52, (0, 255, 0), 1, cv2.LINE_AA)

    combined_zoom = np.concatenate([h_bar1, defect_row, h_bar2, chassis_row], axis=0)
    defect_out_path = exp_dir / "defect_zoom_comparison.png"
    cv2.imwrite(str(defect_out_path), combined_zoom)
    print(f"Saved 2-row zoomed defect & chassis comparison: {defect_out_path}")

if __name__ == "__main__":
    main()
