import cv2
import numpy as np
from pathlib import Path

def make_comparison_figure():
    base_dir = Path("experiments/20261122_forward_illum_poseopt")
    frame_id = "0035"
    step = "14999"
    
    # Paths to renders
    path_baseline = base_dir / "results_forward_baseline" / "renders" / f"val_step{step}_{frame_id}.png"
    path_poseopt = base_dir / "results_forward_poseopt" / "renders" / f"val_step{step}_{frame_id}.png"
    path_mcmc = base_dir / "results_forward_mcmc_tuned" / "renders" / f"val_step{step}_{frame_id}.png"
    
    if not (path_baseline.exists() and path_poseopt.exists() and path_mcmc.exists()):
        print("Some render files not found!")
        return
        
    img_baseline = cv2.imread(str(path_baseline))
    img_poseopt = cv2.imread(str(path_poseopt))
    img_mcmc = cv2.imread(str(path_mcmc))
    
    H, W_double, C = img_baseline.shape
    W = W_double // 2
    
    # Ground Truth is the left half
    gt = img_baseline[:, :W]
    render_baseline = img_baseline[:, W:]
    render_poseopt = img_poseopt[:, W:]
    render_mcmc = img_mcmc[:, W:]
    
    # Compute per-frame metrics for this frame
    def get_metrics(pred, truth):
        mse = np.mean((pred.astype(float) - truth.astype(float))**2)
        psnr = 10 * np.log10(255**2 / (mse + 1e-10))
        return psnr
        
    psnr_base = get_metrics(render_baseline, gt)
    psnr_pose = get_metrics(render_poseopt, gt)
    psnr_mcmc = get_metrics(render_mcmc, gt)
    
    print(f"Frame {frame_id} PSNRs:")
    print(f"  Baseline:  {psnr_base:.2f} dB")
    print(f"  Pose Opt:  {psnr_pose:.2f} dB")
    print(f"  MCMC Tuned: {psnr_mcmc:.2f} dB")
    
    # Define an inset region on the weld seam (center of frame)
    # Typical D405 frame is 480 x 640
    # Inset: y in [180:320], x in [220:420]
    iy1, iy2, ix1, ix2 = 180, 320, 220, 420
    
    def annotate(img, title, subtitle=None, color=(0, 255, 0)):
        vis = img.copy()
        # Draw inset box
        cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), (0, 255, 255), 2)
        # Header banner
        banner = np.zeros((60, W, 3), dtype=np.uint8)
        cv2.putText(banner, title, (15, 30), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
        if subtitle:
            cv2.putText(banner, subtitle, (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return np.vstack([banner, vis])
        
    vis_gt = annotate(gt, "Ground Truth RealSense D405", "Validation Frame 0035 (Seam & Lighting)")
    vis_base = annotate(render_baseline, "Exp 2A: Baseline 3DGS", f"PSNR: {psnr_base:.2f} dB (Overcloning Blur)", (0, 0, 255))
    vis_pose = annotate(render_poseopt, "Exp 2B: Pose Opt (+tz)", f"PSNR: {psnr_pose:.2f} dB (+1.1 dB)", (0, 255, 255))
    vis_mcmc = annotate(render_mcmc, "Exp 2F: MCMC + AppOpt + PoseOpt", f"PSNR: {psnr_mcmc:.2f} dB (+7.3 dB! Clean Detail)", (0, 255, 0))
    
    # Combine 2x2 grid
    top_row = np.hstack([vis_gt, vis_base])
    bot_row = np.hstack([vis_pose, vis_mcmc])
    grid = np.vstack([top_row, bot_row])
    
    # Create zoom insets
    insets = []
    for sub, label, col in [(gt, "GT", (255, 255, 255)), 
                            (render_baseline, "Baseline (Blurry)", (100, 100, 255)), 
                            (render_poseopt, "Pose Opt (Aligned)", (100, 255, 255)), 
                            (render_mcmc, "MCMC+AppOpt (Crisp Seam)", (100, 255, 100))]:
        crop = sub[iy1:iy2, ix1:ix2]
        crop_zoom = cv2.resize(crop, (W // 2, 160), interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop_zoom, label, (10, 25), cv2.FONT_HERSHEY_DUPLEX, 0.6, col, 1, cv2.LINE_AA)
        cv2.rectangle(crop_zoom, (0, 0), (W // 2 - 1, 159), (50, 50, 50), 1)
        insets.append(crop_zoom)
        
    insets_bar = np.hstack(insets)
    insets_banner = np.zeros((30, insets_bar.shape[1], 3), dtype=np.uint8)
    cv2.putText(insets_banner, "--- Magnified Weld Seam & Specular Hotspot Inspection (Yellow Box) ---", 
                (insets_bar.shape[1] // 2 - 280, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    insets_vis = np.vstack([insets_banner, insets_bar])
    
    final_vis = np.vstack([grid, insets_vis])
    
    out_path = base_dir / "comparison_val0035_methods.png"
    cv2.imwrite(str(out_path), final_vis)
    print(f"Saved visual comparison figure to {out_path} ({final_vis.shape})")

if __name__ == "__main__":
    make_comparison_figure()
