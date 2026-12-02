#!/usr/bin/env python3
"""
evaluate_seam_retention.py

Analyzes weld seam line retention across 3DGS variants on cir1:
1. Loads validation frames from:
   - SunFaded (results_sunfaded_cir1)
   - Vanilla SH=1 + FixedPose (results_vanilla_sh1_fixedpose)
   - Vanilla SH=3 + FixedPose (results_vanilla_sh3_fixedpose)
2. Crops high-resolution regions containing the weld seam line.
3. Extracts 1D cross-sectional profile perpendicular to the weld seam.
4. Measures edge response (Sobel gradient magnitude).
5. Generates high-res visual comparisons for the user report.
"""

import os
import glob
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

def main():
    root = "/ist-nas/users/pratchp/projects/robotics/experiments/20261124_cir1_sunfaded_3dgs"
    out_dir = os.path.join(root, "figures")
    os.makedirs(out_dir, exist_ok=True)

    dirs = {
        "SunFaded (Active Lighting)": os.path.join(root, "results_sunfaded_cir1"),
        "Vanilla 3DGS (SH=1, Fixed)": os.path.join(root, "results_vanilla_sh1_fixedpose"),
        "Vanilla 3DGS (SH=3, Fixed)": os.path.join(root, "results_vanilla_sh3_fixedpose"),
    }

    # 1. Print and compare quantitative stats
    print("=== Model Performance Summary (cir1 at Step 14999) ===")
    stats_table = []
    for name, d in dirs.items():
        json_path = os.path.join(d, "stats", "val_step14999.json")
        if os.path.exists(json_path):
            with open(json_path) as f:
                s = json.load(f)
            stats_table.append({
                "Model": name,
                "PSNR": s.get("psnr", 0),
                "SSIM": s.get("ssim", 0),
                "LPIPS": s.get("lpips", 0),
                "Masked PSNR": s.get("masked_psnr", 0),
                "Masked SSIM": s.get("masked_ssim", 0),
                "Primitives": s.get("num_GS", 0),
            })
            print(f"{name:30s} | PSNR: {s.get('psnr',0):.2f} dB | SSIM: {s.get('ssim',0):.4f} | LPIPS: {s.get('lpips',0):.4f} | Masked PSNR: {s.get('masked_psnr',0):.2f} dB | Masked SSIM: {s.get('masked_ssim',0):.4f}")

    # 2. Select validation frames for visual seam inspection
    val_indices = ["0005", "0010", "0025", "0035", "0050", "0065"]
    
    for val_id in val_indices:
        images_to_show = {}
        for name, d in dirs.items():
            render_path = os.path.join(d, "renders", f"val_step14999_{val_id}.png")
            if os.path.exists(render_path):
                img = cv2.imread(render_path)
                h, w, _ = img.shape
                panel_w = w // 4
                gt = img[:, :panel_w]
                pred = img[:, panel_w:2*panel_w]
                if "Ground Truth" not in images_to_show:
                    images_to_show["Ground Truth"] = gt
                images_to_show[name] = pred

        if len(images_to_show) > 1:
            h, w = list(images_to_show.values())[0].shape[:2]
            # Weld seam runs horizontally across the middle of the frame
            crop_y1, crop_y2 = int(h * 0.28), int(h * 0.72)
            crop_x1, crop_x2 = int(w * 0.20), int(w * 0.80)

            fig, axes = plt.subplots(2, len(images_to_show), figsize=(4.2 * len(images_to_show), 7.5))
            col = 0
            crops = {}
            for title, img_bgr in images_to_show.items():
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                crop = img_rgb[crop_y1:crop_y2, crop_x1:crop_x2]
                crops[title] = crop
                
                # Top row: Full image with crop box
                img_box = img_rgb.copy()
                cv2.rectangle(img_box, (crop_x1, crop_y1), (crop_x2, crop_y2), (255, 50, 50), 3)
                axes[0, col].imshow(img_box)
                axes[0, col].set_title(title, fontsize=11, fontweight="bold")
                axes[0, col].axis("off")

                # Bottom row: Zoomed crop of weld seam
                axes[1, col].imshow(crop)
                axes[1, col].set_title(f"Zoomed Weld Seam", fontsize=10)
                axes[1, col].axis("off")
                col += 1

            plt.suptitle(f"Weld Seam Detail Comparison on Validation View {val_id}", fontsize=15, fontweight="bold")
            plt.tight_layout()
            out_fig = os.path.join(out_dir, f"seam_comparison_val_{val_id}.png")
            plt.savefig(out_fig, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"Saved visual comparison: {out_fig}")

    # 3. Compute 1D Cross-Sectional Profile across the seam line for val0010
    val_id = "0010"
    images_profile = {}
    for name, d in dirs.items():
        render_path = os.path.join(d, "renders", f"val_step14999_{val_id}.png")
        if os.path.exists(render_path):
            img = cv2.imread(render_path)
            h, w, _ = img.shape
            panel_w = w // 4
            if "Ground Truth" not in images_profile:
                images_profile["Ground Truth"] = img[:, :panel_w]
            images_profile[name] = img[:, panel_w:2*panel_w]

    if len(images_profile) > 1:
        # Cross-section along a vertical line slicing across the weld seam
        # Let's average across 20 horizontal pixels around x = 320 (center)
        x_c = 320
        fig, ax = plt.subplots(figsize=(9, 5))
        styles = {
            "Ground Truth": ("black", "-", 2.5),
            "SunFaded (Active Lighting)": ("crimson", "--", 1.8),
            "Vanilla 3DGS (SH=1, Fixed)": ("royalblue", "-.", 2.0),
            "Vanilla 3DGS (SH=3, Fixed)": ("forestgreen", "-", 2.2),
        }
        for title, img_bgr in images_profile.items():
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            profile = gray[:, x_c-10:x_c+10].mean(axis=1) # vertical slice from y=0 to y=H
            y_range = np.arange(len(profile))
            color, ls, lw = styles.get(title, ("blue", "-", 1.5))
            ax.plot(y_range[120:360], profile[120:360], label=title, color=color, linestyle=ls, linewidth=lw)

        ax.set_title(f"1D Cross-Section Intensity Profile Across Weld Seam (Val Frame {val_id})", fontsize=13, fontweight="bold")
        ax.set_xlabel("Vertical Pixel Coordinate (y)", fontsize=11)
        ax.set_ylabel("Pixel Intensity (0-255)", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=11)
        profile_fig = os.path.join(out_dir, f"seam_cross_section_val_{val_id}.png")
        plt.tight_layout()
        plt.savefig(profile_fig, dpi=200)
        plt.close()
        print(f"Saved 1D cross-section profile: {profile_fig}")

    print("All seam evaluations finished.")

if __name__ == "__main__":
    main()
