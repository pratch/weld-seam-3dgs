#!/usr/bin/env python3
"""
encode_rgbd_free_push_video.py

CPU-only video encoder (reusing cached `results/full_renders/` and `results/pgsr_official_and_lidar_eval.json`)
that generates `videos/cir1_rgbd_free_push_2x3.mp4` (1920 x 1008, 15 fps, 1,016 frames):
  - Row 1 (RGB-D-Free Refinements):  Idea 1 (+GlareMask) | Idea 2 (+YOSO-Normal, Best) | Ideas 1+2+3 Combined
  - Row 2 (Baselines + Idea 3):      Vanilla 3DGS + LiDAR | Official PGSR + LiDAR       | Idea 3 (+NearField-PS)
"""

import json
from pathlib import Path

import cv2
import numpy as np
import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAXONOMY_EXP = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"
VIEWER_OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"

import sys
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from render_ablation_seam_videos import draw_tile, open_ffmpeg_writer  # noqa: E402


def make_push_header(width: int, frame_idx: int, total_frames: int, is_val: bool) -> np.ndarray:
    bar = np.full((48, width, 3), (18, 22, 30), dtype=np.uint8)
    cv2.putText(
        bar,
        "100% RGB-D-Free Weld Seam Tracking (Monocular RGB + Sparse Livox LiDAR Only — Zero RealSense D405)",
        (16, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 242, 255),
        2,
        cv2.LINE_AA,
    )
    right_txt = f"Blue: 1D Seam | Cyan Dashed: 3D Oracle | Frame {frame_idx + 1:04d}/{total_frames}"
    (tw, _), _ = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.putText(
        bar,
        right_txt,
        (width - tw - 16, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (150, 245, 190) if is_val else (190, 210, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.line(bar, (0, 47), (width, 47), (60, 75, 95), 1)
    return bar


def main():
    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    frames = scene_json["frames"]
    audit = json.loads((TAXONOMY_EXP / "per_frame_audit.json").read_text())

    seams_v0 = json.loads((HERE / "results/ablation_seams_v0.json").read_text())
    pgsr_eval = json.loads((HERE / "results/pgsr_official_and_lidar_eval.json").read_text())
    for k in ("pgsr_official_lidar_l5", "pgsr_lidar_i1_glare", "pgsr_lidar_i2_mono", "pgsr_lidar_i3_nfps", "pgsr_lidar_i123_all"):
        seams_v0[k] = pgsr_eval[k]["paper"]

    out_mp4 = HERE / "videos/cir1_rgbd_free_push_2x3.mp4"
    fig_dir = HERE / "figures"
    proc = open_ffmpeg_writer(out_mp4, 1920, 1008, fps=15)

    def read_r(cid: str, fn_png: str) -> np.ndarray:
        stem = Path(fn_png).stem
        return cv2.imread(str(HERE / "results/full_renders" / cid / f"{stem}.jpg"))

    for i, f in enumerate(tqdm.tqdm(frames, desc="encode_rgbd_free_2x3")):
        fn = f["file_name"]
        is_val = bool(f.get("is_val", i % 16 == 0))
        orc = audit[i]["oracle"]

        t_i1 = draw_tile(read_r("pgsr_lidar_i1_glare", fn), "Idea 1: PGSR+LiDAR + GlareMask", seams_v0["pgsr_lidar_i1_glare"][i], orc, is_val)
        t_i2 = draw_tile(read_r("pgsr_lidar_i2_mono", fn), "Idea 2: PGSR+LiDAR + YOSO-Normal", seams_v0["pgsr_lidar_i2_mono"][i], orc, is_val)
        t_all = draw_tile(read_r("pgsr_lidar_i123_all", fn), "Ideas 1+2+3: PGSR+LiDAR Combined", seams_v0["pgsr_lidar_i123_all"][i], orc, is_val)

        t_3d = draw_tile(read_r("3dgs_lidar_l5", fn), "Baseline: Vanilla 3DGS + LiDAR", seams_v0["3dgs_lidar_l5"][i], orc, is_val)
        t_pg = draw_tile(read_r("pgsr_official_lidar_l5", fn), "Baseline: Official PGSR + LiDAR", seams_v0["pgsr_official_lidar_l5"][i], orc, is_val)
        t_i3 = draw_tile(read_r("pgsr_lidar_i3_nfps", fn), "Idea 3: PGSR+LiDAR + NearField-PS", seams_v0["pgsr_lidar_i3_nfps"][i], orc, is_val)

        hdr = make_push_header(1920, i, len(frames), is_val)
        r1 = np.hstack([t_i1, t_i2, t_all])
        r2 = np.hstack([t_3d, t_pg, t_i3])
        cv2.line(r1, (0, 479), (1920, 479), (70, 90, 115), 2)
        canvas = np.vstack([hdr, r1, r2])
        proc.stdin.write(canvas.tobytes())

        if i in (160, 480, 800):
            cv2.imwrite(str(fig_dir / f"video_preview_rgbd_free_f{i:04d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}):\n{err}")
    print(f"Wrote {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
