#!/usr/bin/env python3
"""
export_transforms.py — write a 3DGS transforms.json (OpenCV camera-to-world, PINHOLE) from
fused poses (fuse_poses_lc.py) for every valid frame.

Usage:
  python export_transforms.py --poses fused_poses_lc_cir1.npz \
      --out ../../preprocess/output/odometry/cir1/transforms_fused_lc.json

NOTE: images are still the raw (distorted) D405 frames; the plumb_bob distortion is stored
under "distortion_plumb_bob" for reference but camera_model stays PINHOLE (as consumed by
export_to_colmap.py). Undistorting the images is a recommended follow-up (~1-2 px at edges).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from build_matches import K, DIST, ROOT

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", default=str(HERE / "fused_poses_final_cir1.npz"))
    ap.add_argument("--images", default=str(ROOT / "preprocess/output/images/cir1"))
    ap.add_argument("--out", default=str(ROOT / "preprocess/output/odometry/cir1/transforms_fused_final.json"))
    ap.add_argument("--quality", default=str(HERE / "frame_quality_final_cir1.npz"),
                    help="per-frame flags (few inlier matches / residual > 2 px)")
    ap.add_argument("--drop-flagged", action="store_true")
    args = ap.parse_args()

    z = np.load(args.poses)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    flagged = np.zeros(len(z["names"]), dtype=bool)
    if args.quality and Path(args.quality).exists():
        q = np.load(args.quality)
        flagged[q["frame_index"]] = q["flagged"]
    frames = []
    for n, t, T, v, fl in zip(z["names"], z["tau"], z["c2w"], z["valid"], flagged):
        if not v or (fl and args.drop_flagged):
            continue
        frames.append({"file_path": os.path.relpath(Path(args.images) / str(n), out.parent),
                       "timestamp": float(t), "transform_matrix": T.tolist(), "pose_low_confidence": bool(fl)})
    data = {
        "camera_model": "PINHOLE", "camera_convention": "OPENCV",
        "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": 640, "h": 480,
        "distortion_plumb_bob": DIST.tolist(),
        "pose_source": f"{Path(args.poses).name}: LiDAR-anchored visual BA (FAST-LIO2 + D405), "
                       "see experiments/20261125_handeye_extrinsic_calib",
        "depth_scale_d405": float(z["depth_scale"]) if "depth_scale" in z.files else 1.0,
        "frames": frames,
    }
    out.write_text(json.dumps(data, indent=2))
    print(f"wrote {len(frames)} frames -> {out}")


if __name__ == "__main__":
    main()
