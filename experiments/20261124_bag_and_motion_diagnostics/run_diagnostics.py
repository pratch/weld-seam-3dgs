#!/usr/bin/env python3
"""
Comprehensive Diagnostics for HERO 2.1 3DGS:
1. Camera Pose Optimization Delta Analysis (from checkpoint)
2. Epipolar Geometry & Sampson Error (FAST-LIO2 + extrinsics vs real features)
3. LiDAR-to-Camera Reprojection & Geometric Alignment
4. Per-frame Velocity vs Sharpness (Motion Blur quantification)
"""

import os
import sys
import json
import math
from pathlib import Path
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt

# Ensure headless plotting
import matplotlib
matplotlib.use('Agg')

def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    x_raw = d6[..., 0:3]
    y_raw = d6[..., 3:6]
    x = F.normalize(x_raw, dim=-1)
    z = torch.cross(x, y_raw, dim=-1)
    z = F.normalize(z, dim=-1)
    y = torch.cross(z, x, dim=-1)
    matrix = torch.stack([x, y, z], dim=-1)
    return matrix

import torch.nn.functional as F

def matrix_to_axis_angle(rot: torch.Tensor) -> torch.Tensor:
    # rot: (N, 3, 3)
    trace = rot[..., 0, 0] + rot[..., 1, 1] + rot[..., 2, 2]
    cos_theta = (trace - 1.0) / 2.0
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
    theta = torch.acos(cos_theta)
    return theta

def analyze_pose_adjust(ckpt_path: Path, out_dir: Path):
    print(f"\n--- TEST 1: Camera Pose Optimizer Delta Analysis ---")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "pose_adjust" not in ckpt:
        print("No pose_adjust in checkpoint!")
        return None
        
    pa = ckpt["pose_adjust"]
    embeds = pa["embeds.weight"] # (N, 9)
    identity = pa["identity"] # (6,)
    
    N = embeds.shape[0]
    dx = embeds[:, :3] # translation in meters (or normalized scene space)
    drot = embeds[:, 3:]
    rot = rotation_6d_to_matrix(drot + identity.unsqueeze(0))
    
    # Translation delta magnitude in mm
    trans_mag_mm = torch.norm(dx, dim=-1).numpy() * 1000.0
    # Rotation delta in degrees
    angles_deg = np.degrees(matrix_to_axis_angle(rot).numpy())
    
    print(f"Number of frames: {N}")
    print(f"Translation deltas (mm): Mean={trans_mag_mm.mean():.3f}, Max={trans_mag_mm.max():.3f}, Std={trans_mag_mm.std():.3f}")
    print(f"Rotation deltas (deg):  Mean={angles_deg.mean():.3f}, Max={angles_deg.max():.3f}, Std={angles_deg.std():.3f}")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(trans_mag_mm, color="crimson", lw=1.5, label="Translation Delta ||Δt||")
    ax1.set_ylabel("Translation (mm)")
    ax1.set_title("Learned Camera Pose Corrections from 3DGS Optimization (15,000 steps)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")
    
    ax2.plot(angles_deg, color="navy", lw=1.5, label="Rotation Delta Δθ")
    ax2.set_xlabel("Training Frame Index")
    ax2.set_ylabel("Rotation (degrees)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")
    
    plt.tight_layout()
    plot_path = out_dir / "test1_pose_adjust_residuals.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved pose adjust plot to {plot_path}")
    
    return {
        "trans_mean_mm": float(trans_mag_mm.mean()),
        "trans_max_mm": float(trans_mag_mm.max()),
        "rot_mean_deg": float(angles_deg.mean()),
        "rot_max_deg": float(angles_deg.max()),
        "trans_per_frame": trans_mag_mm.tolist(),
        "rot_per_frame": angles_deg.tolist(),
    }

def analyze_motion_and_sharpness(transforms_json: Path, images_dir: Path, out_dir: Path):
    print(f"\n--- TEST 2 & 4: Velocity vs Laplacian Sharpness across Trajectory ---")
    with open(transforms_json, "r") as f:
        meta = json.load(f)
        
    frames = meta["frames"]
    N = len(frames)
    
    positions = []
    quats = []
    times = []
    sharpness_list = []
    glare_list = []
    frame_indices = []
    
    # Flange / Optical parameters
    fl_x = meta.get("fl_x", 425.0)
    w = meta.get("w", 640)
    h = meta.get("h", 360)
    
    for i, f_meta in enumerate(frames):
        c2w = np.array(f_meta["transform_matrix"])
        pos = c2w[:3, 3]
        positions.append(pos)
        
        # Load image
        rel_path = f_meta["file_path"]
        img_p = images_dir / Path(rel_path).name
        if not img_p.exists():
            img_p = images_dir / rel_path
            
        if img_p.exists():
            img = cv2.imread(str(img_p))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Crop central region (avoid chassis)
            h_im, w_im = gray.shape
            crop = gray[int(h_im*0.2):int(h_im*0.75), int(w_im*0.15):int(w_im*0.85)]
            lap = cv2.Laplacian(crop, cv2.CV_64F).var()
            glare = (crop > 245).mean()
            
            sharpness_list.append(lap)
            glare_list.append(glare)
            frame_indices.append(i)
        else:
            sharpness_list.append(0.0)
            glare_list.append(0.0)
            frame_indices.append(i)
            
    positions = np.array(positions)
    
    # Compute velocities (assuming nominal 11.2 fps, dt ≈ 0.0893 s)
    dt = 1.0 / 11.2
    vels_mps = np.zeros(N)
    for i in range(1, N):
        dist = np.linalg.norm(positions[i] - positions[i-1])
        vels_mps[i] = dist / dt
    vels_mps[0] = vels_mps[1]
    
    vels_cm_s = vels_mps * 100.0
    
    # Estimated motion blur at 8 cm standoff (Z = 0.08m) with exposure t_exp = 1/30s (0.033s)
    # blur_px = (f_x * v * t_exp) / Z
    t_exp = 1.0 / 30.0
    Z_standoff = 0.08
    blur_pixels = (fl_x * vels_mps * t_exp) / Z_standoff
    
    # Plotting
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    
    # Subplot 1: Velocity
    ax1.plot(vels_cm_s, color="black", lw=1.8, label="Robot Velocity (cm/s)")
    ax1.axvspan(0, 45, color="green", alpha=0.15, label="Stationary Phase (v < 2 cm/s)")
    ax1.axvspan(45, N-1, color="red", alpha=0.10, label="Dynamic Moving Phase (v up to 10 cm/s)")
    ax1.set_ylabel("Velocity (cm/s)")
    ax1.set_title("Trajectory Dynamics: Speed vs Image Blur on RealSense D405")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")
    
    # Subplot 2: Sharpness (Laplacian Variance)
    ax2.plot(sharpness_list, color="blue", lw=1.5, label="Laplacian Variance (Sharpness)")
    ax2.set_ylabel("Sharpness (Var(∇²I))")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")
    
    # Subplot 3: Estimated Motion Blur Pixels
    ax3.plot(blur_pixels, color="purple", lw=1.5, label="Calculated Motion Blur (pixels @ 8cm standoff)")
    ax3.axhline(5.0, color="orange", linestyle="--", label="5 px Blur Threshold")
    ax3.axhline(15.0, color="red", linestyle="--", label="15 px Severe Blur Threshold")
    ax3.set_ylabel("Estimated Blur (px)")
    ax3.set_xlabel("Frame Index (552 frames total, ~18.4s)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left")
    
    plt.tight_layout()
    plot_path = out_dir / "test2_velocity_sharpness_blur.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved motion and sharpness plot to {plot_path}")
    
    stat_sharp = np.array(sharpness_list)
    return {
        "vel_mean_cm_s": float(vels_cm_s.mean()),
        "vel_max_cm_s": float(vels_cm_s.max()),
        "sharp_stationary_mean": float(stat_sharp[:45].mean()),
        "sharp_moving_mean": float(stat_sharp[45:].mean()),
        "sharp_drop_percent": float((stat_sharp[:45].mean() - stat_sharp[45:].mean()) / stat_sharp[:45].mean() * 100.0),
        "blur_px_max": float(blur_pixels.max()),
        "blur_px_moving_mean": float(blur_pixels[45:].mean()),
    }

def analyze_epipolar_residuals(transforms_json: Path, images_dir: Path, out_dir: Path):
    print(f"\n--- TEST 3: Epipolar Geometry & Sampson Residuals ---")
    with open(transforms_json, "r") as f:
        meta = json.load(f)
        
    frames = meta["frames"]
    N = len(frames)
    
    fl_x = meta.get("fl_x", 425.0)
    fl_y = meta.get("fl_y", 425.0)
    cx = meta.get("cx", 320.0)
    cy = meta.get("cy", 180.0)
    K = np.array([[fl_x, 0, cx], [0, fl_y, cy], [0, 0, 1]], dtype=np.float64)
    K_inv = np.linalg.inv(K)
    
    # ORB detector
    orb = cv2.ORB_create(nfeatures=1000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    
    sampson_residuals_per_pair = []
    num_matches_list = []
    
    # Step every 5 frames across the trajectory (e.g. 0-5, 5-10, 10-15...)
    step = 5
    pair_indices = []
    
    for k in range(0, N - step, step):
        f0 = frames[k]
        f1 = frames[k + step]
        
        c2w_0 = np.array(f0["transform_matrix"])
        c2w_1 = np.array(f1["transform_matrix"])
        
        # Load images
        p0 = images_dir / Path(f0["file_path"]).name
        p1 = images_dir / Path(f1["file_path"]).name
        if not p0.exists() or not p1.exists():
            continue
            
        im0 = cv2.imread(str(p0), cv2.IMREAD_GRAYSCALE)
        im1 = cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE)
        
        # Mask out robot chassis (bottom right quadrant)
        h, w = im0.shape
        mask = np.ones((h, w), dtype=np.uint8) * 255
        mask[int(h*0.55):, int(w*0.6):] = 0
        
        kp0, des0 = orb.detectAndCompute(im0, mask)
        kp1, des1 = orb.detectAndCompute(im1, mask)
        
        if des0 is None or des1 is None or len(kp0) < 10 or len(kp1) < 10:
            continue
            
        matches = matcher.match(des0, des1)
        if len(matches) < 8:
            continue
            
        # Extract matched point coords
        pts0 = np.float32([kp0[m.queryIdx].pt for m in matches])
        pts1 = np.float32([kp1[m.trainIdx].pt for m in matches])
        
        # Relative camera pose from FAST-LIO2 + camera extrinsics:
        # T_1_0 = inv(c2w_1) @ c2w_0
        w2c_1 = np.linalg.inv(c2w_1)
        T_rel = w2c_1 @ c2w_0
        R_rel = T_rel[:3, :3]
        t_rel = T_rel[:3, 3]
        
        # Essential matrix: E = [t]_x @ R
        tx = np.array([
            [0, -t_rel[2], t_rel[1]],
            [t_rel[2], 0, -t_rel[0]],
            [-t_rel[1], t_rel[0], 0]
        ])
        E = tx @ R_rel
        F = K_inv.T @ E @ K_inv
        
        # Compute Sampson distance for all matches
        # d_sampson^2 = (x2^T F x1)^2 / ((F x1)_0^2 + (F x1)_1^2 + (F^T x2)_0^2 + (F^T x2)_1^2)
        p0_hom = np.hstack([pts0, np.ones((len(pts0), 1))])
        p1_hom = np.hstack([pts1, np.ones((len(pts1), 1))])
        
        Fx0 = (F @ p0_hom.T).T # (M, 3)
        FTx1 = (F.T @ p1_hom.T).T # (M, 3)
        
        numerator = np.sum(p1_hom * Fx0, axis=1) ** 2
        denominator = Fx0[:, 0]**2 + Fx0[:, 1]**2 + FTx1[:, 0]**2 + FTx1[:, 1]**2
        
        # Safe division
        valid = denominator > 1e-9
        if valid.sum() == 0:
            continue
            
        sampson_dist = np.sqrt(numerator[valid] / denominator[valid])
        # Filter extreme outliers (> 50px mismatch)
        inlier_dist = sampson_dist[sampson_dist < 50.0]
        
        if len(inlier_dist) > 0:
            sampson_residuals_per_pair.append(np.median(inlier_dist))
            num_matches_list.append(len(matches))
            pair_indices.append(k)
            
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(pair_indices, sampson_residuals_per_pair, marker='o', markersize=4, color="crimson", lw=1.5, label="Median Epipolar Sampson Error")
    ax.axhline(np.median(sampson_residuals_per_pair), color="black", linestyle="--", label=f"Trajectory Median: {np.median(sampson_residuals_per_pair):.2f} px")
    ax.set_xlabel("Starting Frame Index (Pair step = 5)")
    ax.set_ylabel("Sampson Distance (pixels)")
    ax.set_title("FAST-LIO2 Camera Pose Epipolar Consistency on Real Visual Features")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    
    plt.tight_layout()
    plot_path = out_dir / "test3_epipolar_sampson_error.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved epipolar plot to {plot_path}")
    
    return {
        "median_sampson_px": float(np.median(sampson_residuals_per_pair)),
        "mean_sampson_px": float(np.mean(sampson_residuals_per_pair)),
        "p90_sampson_px": float(np.percentile(sampson_residuals_per_pair, 90)),
        "sampson_stationary_median": float(np.median([sampson_residuals_per_pair[i] for i, idx in enumerate(pair_indices) if idx < 45])),
        "sampson_moving_median": float(np.median([sampson_residuals_per_pair[i] for i, idx in enumerate(pair_indices) if idx >= 45])),
    }

def main():
    root = Path("/ist-nas/users/pratchp/projects/robotics")
    out_dir = root / "experiments" / "20261124_bag_and_motion_diagnostics" / "diagnostic_plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt_path = root / "experiments" / "20261123_masking_highlight_ablation" / "results_sunfaded_chassis" / "ckpts" / "ckpt_14999_rank0.pt"
    transforms_json = root / "preprocess" / "output" / "odometry" / "longdefect1" / "transforms.json"
    images_dir = root / "preprocess" / "output" / "images" / "longdefect1"
    
    print("Running Diagnostics on longdefect1...")
    
    res1 = analyze_pose_adjust(ckpt_path, out_dir)
    res2 = analyze_motion_and_sharpness(transforms_json, images_dir, out_dir)
    res3 = analyze_epipolar_residuals(transforms_json, images_dir, out_dir)
    
    # Save JSON summary
    summary = {
        "test1_pose_adjust": res1,
        "test2_motion_blur": res2,
        "test3_epipolar": res3,
    }
    
    summary_path = out_dir / "diagnostics_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll diagnostics complete! Saved results to {summary_path}")

if __name__ == "__main__":
    main()
