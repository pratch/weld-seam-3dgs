#!/usr/bin/env python3
"""
prepare_data.py — build four COLMAP-format datasets for a controlled pose ablation on cir1.

All conditions use the SAME 1,016 frames (confident frames of transforms_fused_final_clean.json),
the same split (trainer test_every), and an initial cloud back-projected from D405 depth with the
condition's OWN poses (glare- and chassis-filtered, coloured). Only poses / undistortion differ:

  A_orig       identity extrinsic + header stamps (original align_poses_to_3dgs.py)   raw images
  B_prevRz     previous agent's R_z matrix + header stamps                             raw images
  C_fused_raw  fused BA + loop closures (handeye_extrinsic_calib)                      raw (distorted) images
  D_fused_und  fused BA + loop closures                                                UNDISTORTED images
  D2_fused_und_robotmask  as D, but with the full robot mask (wheel flange + chassis bar + tether cable,
                          make_robot_mask.py) for both the D405 init and training

Undistorted colour/depth go to preprocess/output/{images,depth}/cir1_undistorted (same K -> PINHOLE
intrinsics unchanged). Masks: static chassis mask (remapped for D) AND the valid undistortion region.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "preprocess" / "scripts"))
from export_to_colmap import export_to_colmap  # noqa: E402

CAL = ROOT / "experiments" / "20261125_handeye_extrinsic_calib"
sys.path.insert(0, str(CAL))
from build_matches import K, DIST  # noqa: E402
from calibrate_handeye import Odom, R_ZROT  # noqa: E402

IMG = ROOT / "preprocess/output/images/cir1"
DEP = ROOT / "preprocess/output/depth/cir1"
IMG_U = ROOT / "preprocess/output/images/cir1_undistorted"
DEP_U = ROOT / "preprocess/output/depth/cir1_undistorted"
CHASSIS = ROOT / "experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png"
W, H = 640, 480


def undistort_all(names):
    IMG_U.mkdir(parents=True, exist_ok=True)
    DEP_U.mkdir(parents=True, exist_ok=True)
    m1, m2 = cv2.initUndistortRectifyMap(K, DIST, None, K, (W, H), cv2.CV_32FC1)
    for n in names:
        if not (IMG_U / n).exists():
            cv2.imwrite(str(IMG_U / n), cv2.remap(cv2.imread(str(IMG / n)), m1, m2, cv2.INTER_LINEAR))
        if not (DEP_U / n).exists():
            d = cv2.imread(str(DEP / n), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(str(DEP_U / n), cv2.remap(d, m1, m2, cv2.INTER_NEAREST))
    valid = cv2.remap(np.full((H, W), 255, np.uint8), m1, m2, cv2.INTER_NEAREST) == 255
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    chassis = cv2.imread(str(CHASSIS), cv2.IMREAD_GRAYSCALE)
    chassis_u = cv2.remap(chassis, m1, m2, cv2.INTER_NEAREST) > 128
    mask = (chassis_u & valid).astype(np.uint8) * 255
    cv2.imwrite(str(HERE / "mask_undistorted.png"), mask)
    print(f"undistorted {len(names)} frames; valid region {valid.mean():.3f}, mask valid {(mask > 0).mean():.3f}")


def backproject(frames, img_dir, dep_dir, mask, depth_scale, every=4, per_frame=600, seed=0):
    rng = np.random.default_rng(seed)
    pts, cols = [], []
    for name, c2w in frames[::every]:
        rgb = cv2.imread(str(img_dir / name))
        d = cv2.imread(str(dep_dir / name), cv2.IMREAD_UNCHANGED).astype(np.float64) * 1e-4 * depth_scale
        ok = (d > 0.04) & (d < 0.18) & mask & (rgb.max(-1) < 225)
        v, u = np.nonzero(ok)
        if len(v) < per_frame:
            continue
        k = rng.choice(len(v), per_frame, replace=False)
        u, v = u[k], v[k]
        z = d[v, u]
        P = np.c_[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]
        pts.append(P @ c2w[:3, :3].T + c2w[:3, 3])
        cols.append(rgb[v, u, ::-1])
    return np.vstack(pts), np.vstack(cols)


def write_ply_ascii(path, pts, cols):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(pts, cols):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]}\n")


def write_points3d_bin(path, pts, cols):
    """COLMAP points3D.bin WITH colours (export_to_colmap.py writes grey 128)."""
    import struct
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        s = struct.Struct("<Q 3d 3B d Q")
        for i, (p, c) in enumerate(zip(pts, cols), start=1):
            f.write(s.pack(i, *map(float, p), *map(int, c), 1.0, 0))


def build(cond, frames, img_dir, dep_dir, mask, depth_scale):
    out = HERE / "data" / cond
    if out.exists():
        shutil.rmtree(out)
    (out / "sparse" / "0").mkdir(parents=True)
    (out / "images").symlink_to(img_dir)
    tj = {"camera_model": "PINHOLE", "camera_convention": "OPENCV", "fl_x": K[0, 0], "fl_y": K[1, 1],
          "cx": K[0, 2], "cy": K[1, 2], "w": W, "h": H,
          "frames": [{"file_path": f"images/{n}", "transform_matrix": T.tolist()} for n, T in frames]}
    (out / "transforms.json").write_text(json.dumps(tj))
    pts, cols = backproject(frames, img_dir, dep_dir, mask, depth_scale)
    write_ply_ascii(out / "init_points.ply", pts, cols)
    export_to_colmap(str(out / "transforms.json"), str(out / "sparse" / "0"), None)
    write_points3d_bin(out / "sparse" / "0" / "points3D.bin", pts, cols)
    print(f"[{cond}] {len(frames)} frames, {len(pts)} init points")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["A_orig", "B_prevRz", "C_fused_raw", "D_fused_und"])
    args = ap.parse_args()
    clean = json.loads((ROOT / "preprocess/output/odometry/cir1/transforms_fused_final_clean.json").read_text())
    names = [Path(f["file_path"]).name for f in clean["frames"]]
    fused = {Path(f["file_path"]).name: np.array(f["transform_matrix"]) for f in clean["frames"]}
    s_fused = float(clean.get("depth_scale_d405", 1.0))

    ft = np.load(CAL / "frame_times_cir1.npz")
    stamp = dict(zip(map(str, ft["names"]), ft["stamps"]))
    odom = Odom(ROOT / "preprocess/output/odometry/cir1/odometry.csv", 0)

    def lio_frames(RX):
        t = np.array([stamp[n] for n in names])
        Rwb, pwb = odom(t)
        T = np.tile(np.eye(4), (len(names), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = Rwb @ RX, pwb
        return list(zip(names, T))

    undistort_all(names)
    chassis = cv2.imread(str(CHASSIS), cv2.IMREAD_GRAYSCALE) > 128
    mask_u = cv2.imread(str(HERE / "mask_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
    fused_frames = [(n, fused[n]) for n in names]

    recipes = {
        "A_orig": lambda: build("A_orig", lio_frames(np.eye(3)), IMG, DEP, chassis, 1.0),
        "B_prevRz": lambda: build("B_prevRz", lio_frames(R_ZROT), IMG, DEP, chassis, 1.0),
        "C_fused_raw": lambda: build("C_fused_raw", fused_frames, IMG, DEP, chassis, s_fused),
        "D_fused_und": lambda: build("D_fused_und", fused_frames, IMG_U, DEP_U, mask_u, s_fused),
        "D2_fused_und_robotmask": lambda: build(
            "D2_fused_und_robotmask", fused_frames, IMG_U, DEP_U,
            cv2.imread(str(HERE / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128, s_fused),
    }
    for c in args.conds:
        recipes[c]()


if __name__ == "__main__":
    main()
