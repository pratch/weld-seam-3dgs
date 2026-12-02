#!/usr/bin/env python3
"""
render_oracle_video.py

Renders `cir1_oracle_seam.mp4`: the 1,016 original (undistorted) cir1 input frames
with ONLY the thin 3D Weld-Plane Oracle seam line overlaid.
"""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GT_IMG_DIR = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/gt_images"
AUDIT_JSON = HERE / "per_frame_audit.json"
OUT_MP4 = HERE / "cir1_oracle_seam.mp4"


def main():
    audit = json.loads(AUDIT_JSON.read_text())
    W, H = 640, 480
    fps = 15

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "16",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    n_drawn = 0
    for rec in audit:
        img = cv2.imread(str(GT_IMG_DIR / rec["file_name"]))
        orc = rec["oracle"]
        if orc.get("in_fov", False):
            # Sub-pixel anti-aliased thin line (shift=4 -> 1/16 px precision)
            x_top = int(round(float(orc["u_top"]) * 16.0))
            x_bot = int(round(float(orc["u_bot"]) * 16.0))
            cv2.line(
                img,
                (x_top, 0),
                (x_bot, (H - 1) * 16),
                (120, 255, 0),  # crisp spring-green/cyan (BGR), thin 2 px
                thickness=2,
                lineType=cv2.LINE_AA,
                shift=4,
            )
            n_drawn += 1
        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}):\n{stderr}")

    print(f"Wrote {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB) | {len(audit)} frames @ {fps} fps | oracle visible on {n_drawn}/{len(audit)} frames")


if __name__ == "__main__":
    main()
