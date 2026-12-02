#!/usr/bin/env python3
"""
Analyze learned camera pose adjustments from CameraOptModule.
Extracts empirical camera-to-body extrinsic corrections (dx, dy, dz, droll, dpitch, dyaw).
"""

import sys
import torch
import numpy as np
from pathlib import Path

# Utility to convert 6D rotation representation to rotation matrix
def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    x_raw = d6[..., 0:3]
    y_raw = d6[..., 3:6]
    x = torch.nn.functional.normalize(x_raw, dim=-1)
    z = torch.cross(x, y_raw, dim=-1)
    z = torch.nn.functional.normalize(z, dim=-1)
    y = torch.cross(z, x, dim=-1)
    return torch.stack([x, y, z], dim=-1)

def matrix_to_euler_angles(R: np.ndarray):
    # R: 3x3
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0
    return np.degrees([x, y, z]) # roll, pitch, yaw in degrees

def analyze_ckpt(ckpt_path: str):
    p = Path(ckpt_path)
    if not p.exists():
        print(f"Checkpoint not found: {p}")
        return

    print(f"\n=======================================================")
    print(f"Analyzing Camera Pose Adjustments from: {p.name}")
    print(f"=======================================================")
    ckpt = torch.load(p, map_location="cpu")
    if "pose_adjust" not in ckpt:
        print("No 'pose_adjust' module found in checkpoint.")
        return

    state = ckpt["pose_adjust"]
    weights = state["embeds.weight"] # (N, 9)
    print(f"Total optimized training cameras: {weights.shape[0]}")

    dx = weights[:, :3].numpy() # meters
    drot = weights[:, 3:] # 6D

    identity = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expand(weights.shape[0], -1)
    R_mats = rotation_6d_to_matrix(drot + identity).numpy()

    # Translation stats (mm)
    dx_mm = dx * 1000.0
    mean_t = np.mean(dx_mm, axis=0)
    std_t = np.std(dx_mm, axis=0)
    median_t = np.median(dx_mm, axis=0)

    print("\n--- Learned Camera Translation Correction (Camera Frame) ---")
    print(f"  dx (Right/Left):  Mean = {mean_t[0]:+.2f} mm | Median = {median_t[0]:+.2f} mm | Std = {std_t[0]:.2f} mm")
    print(f"  dy (Down/Up):     Mean = {mean_t[1]:+.2f} mm | Median = {median_t[1]:+.2f} mm | Std = {std_t[1]:.2f} mm")
    print(f"  dz (Optical/Z):   Mean = {mean_t[2]:+.2f} mm | Median = {median_t[2]:+.2f} mm | Std = {std_t[2]:.2f} mm")
    print(f"  Total lever arm correction magnitude: {np.linalg.norm(mean_t):.2f} mm")

    # Rotation stats (degrees)
    eulers = np.array([matrix_to_euler_angles(R) for R in R_mats])
    mean_e = np.mean(eulers, axis=0)
    std_e = np.std(eulers, axis=0)

    print("\n--- Learned Camera Orientation Correction ---")
    print(f"  Roll  (dRx): Mean = {mean_e[0]:+.3f}° | Std = {std_e[0]:.3f}°")
    print(f"  Pitch (dRy): Mean = {mean_e[1]:+.3f}° | Std = {std_e[1]:.3f}°")
    print(f"  Yaw   (dRz): Mean = {mean_e[2]:+.3f}° | Std = {std_e[2]:.3f}°")
    print("=======================================================\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_pose_opt.py <path_to_ckpt.pt>")
        sys.exit(1)
    analyze_ckpt(sys.argv[1])
