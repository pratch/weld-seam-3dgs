#!/usr/bin/env python3
"""Builds report figures from existing experiment outputs (no training needed).

Outputs (report/figures/):
  fig_render_compare.jpg  - held-out RGB + metric-depth comparison (GT / 3DGS / 2DGS / PGSR)
  fig_mesh.jpg            - PGSR TSDF mesh renders (title bars cropped)
  fig_seam_timeline.jpg   - detector-vs-oracle trajectory (top + bottom panels of the taxonomy fig.)
  fig_calib.jpg           - held-out forward/return checkerboard (original vs fused poses)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VE = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
EXP = ROOT / "experiments"
FRAMES = [int(a) for a in sys.argv[1:]] or [400, 704]


def put(img, txt):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def load(p):
    im = cv2.imread(str(p))
    assert im is not None, p
    im = im[60:420]  # 16:9 centre crop (640x360) to save page height
    return cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA)


def render_compare():
    """Rows: RGB of frame A, depth of frame A, depth of frame B (D405 dropout case)."""
    import json
    sd = json.loads((VE / "scene_data.json").read_text())["frames"]
    a, b = FRAMES[0], FRAMES[1]
    for i in (a, b):
        assert sd[i]["is_val"], f"frame {i} is not held-out"
    fa, fb = sd[a], sd[b]
    rgb = [load(VE / "gt_images" / fa["file_name"]), load(VE / "renders_fused" / fa["render_name"]),
           load(VE / "renders_2dgs_gsplat" / fa["render_name"]), load(VE / "renders_pgsr" / fa["render_name"])]
    dep_a = [load(VE / "gt_depth" / fa["render_name"]), load(VE / "depth_fused" / fa["render_name"]),
             load(VE / "depth_2dgs_gsplat" / fa["render_name"]), load(VE / "depth_pgsr" / fa["render_name"])]
    dep_b = [load(VE / "gt_depth" / fb["render_name"]), load(VE / "depth_fused" / fb["render_name"]),
             load(VE / "depth_2dgs_gsplat" / fb["render_name"]), load(VE / "depth_pgsr" / fb["render_name"])]
    rgb = [put(x, t) for x, t in zip(rgb, ["GT RGB", "3DGS", "2DGS", "PGSR"])]
    dep_a = [put(x, t) for x, t in zip(dep_a, ["D405 depth", "3DGS depth", "2DGS depth", "PGSR ray-plane"])]
    rows = [np.hstack(rgb), np.hstack(dep_a), np.hstack(dep_b)]
    cv2.imwrite(str(HERE / "fig_render_compare.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def mesh():
    im = cv2.imread(str(EXP / "20261127_cir1_lidar_vs_pgsr_mesh/figures/pgsr_mesh_render_concat.jpg"))
    h = im.shape[0] // 2
    out = np.vstack([im[22:h], im[h + 22:]])
    cv2.imwrite(str(HERE / "fig_mesh.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])


def timeline():
    im = cv2.imread(str(EXP / "20261127_cir1_seam_failure_taxonomy/figures/fig3_trajectory_timeline_seams.png"))
    H = im.shape[0]
    top = im[: int(H * 0.355)]
    bot = im[int(H * 0.655):]
    out = np.vstack([top, bot])
    cv2.imwrite(str(HERE / "fig_seam_timeline.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 90])


def calib():
    im = cv2.imread(str(EXP / "20261125_handeye_extrinsic_calib/figures/crosspass_checkerboard.jpg"))
    h = im.shape[0] // 3
    cv2.imwrite(str(HERE / "fig_calib.jpg"), im[: 2 * h], [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    render_compare(); mesh(); timeline(); calib()
    print("ok", FRAMES)
