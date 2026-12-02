#!/usr/bin/env python3
"""
render_updated_and_lidar_videos.py

1. Renders full 1,016-frame RGB + V0 seam detections for `3dgs_lidar_l5`.
2. Updates `videos/cir1_ablation_rgb_seam_2x3.mp4` and `videos/cir1_ablation_rgb_seam_2x4_with_gt.mp4`
   so `PGSR w/o Depth (λ=0)` uses the bug-fixed `pgsr_official_no_depth` model.
3. Creates `videos/cir1_lidar_supervision_3dgs_vs_pgsr.mp4` (1920 x 1008, 2 rows x 3 cols):
     - Row 1 (Vanilla 3DGS):   +D405 Depth (λ=20) | +LiDAR Depth (λ=5, No RGB-D) | RGB-Only (λ=0)
     - Row 2 (Official PGSR):  +D405 Depth (λ=20) | +LiDAR Depth (λ=5, No RGB-D) | RGB-Only (λ=0)
   Wait — to match the user's preferred row convention (With Depth on Top, Without Depth on Bottom),
   we make `cir1_lidar_vs_nodepth_2x2.mp4` (1280 x 1008):
     - Row 1 (WITH LiDAR Depth Supervision, ZERO RGB-D):  Vanilla 3DGS + LiDAR (λ=5) | Official PGSR + LiDAR (λ=5)
     - Row 2 (WITHOUT Depth Supervision, RGB-Only λ=0):   Vanilla 3DGS w/o Depth     | Official PGSR w/o Depth
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
TAXONOMY_EXP = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"
VIEWER_OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA_D405 = METHODS_EXP / "data/cir1_fused"
DATA_LIDAR = HERE / "data/cir1_lidar"
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"

for p in (str(HERE), str(METHODS_EXP), f"{GSPLAT_ROOT}/examples", GSPLAT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser  # noqa: E402
from render_ablation_seam_videos import (  # noqa: E402
    draw_tile,
    make_header_bar,
    open_ffmpeg_writer,
    render_gsplat_sequence,
)


def make_lidar_header_bar(width: int, frame_idx: int, total_frames: int, is_val: bool) -> np.ndarray:
    bar = np.full((48, width, 3), (18, 22, 30), dtype=np.uint8)
    cv2.putText(
        bar,
        "Row 1: WITH LiDAR Depth (No RGB-D!)  |  Row 2: WITHOUT Depth (RGB-only)",
        (16, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 242, 255),
        2,
        cv2.LINE_AA,
    )
    right_txt = f"Blue: 1D Seam | Cyan: Oracle | {frame_idx + 1:04d}/{total_frames}"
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
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text().strip())
    z_from_m = 10.0 / depth_scale

    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = scene_json["intrinsics"], scene_json["frames"]
    audit = json.loads((TAXONOMY_EXP / "per_frame_audit.json").read_text())

    seams_cache_path = HERE / "results/ablation_seams_v0.json"
    seams_all = json.loads(seams_cache_path.read_text())
    pgsr_new = json.loads((HERE / "results/pgsr_official_and_lidar_eval.json").read_text())

    seams_all["pgsr_official_no_depth"] = pgsr_new["pgsr_official_no_depth"]["paper"]
    seams_all["pgsr_official_lidar_l5"] = pgsr_new["pgsr_official_lidar_l5"]["paper"]
    if "pgsr_official_d405_l20" in pgsr_new:
        seams_all["pgsr_official_d405_l20"] = pgsr_new["pgsr_official_d405_l20"]["paper"]

    # Render full 1,016-frame RGB + V0 seams for 3dgs_lidar_l5 if not cached
    rdir_3d_lid = HERE / "results/full_renders/3dgs_lidar_l5"
    if "3dgs_lidar_l5" not in seams_all or not rdir_3d_lid.exists() or len(list(rdir_3d_lid.glob("*.jpg"))) < len(frames):
        parser_lid = Parser(data_dir=str(DATA_LIDAR), factor=1, normalize=True, test_every=16)
        metric_m_lid = float(np.cbrt(np.linalg.det(np.linalg.inv(parser_lid.transform)[:3, :3])))
        seams_all["3dgs_lidar_l5"] = render_gsplat_sequence(
            "3dgs_lidar_l5",
            "3dgs",
            HERE / "results/3dgs_lidar_l5/ckpts/ckpt_14999_rank0.pt",
            parser_lid,
            metric_m_lid,
            frames,
            intr,
            z_from_m,
            rdir_3d_lid,
        )
    seams_cache_path.write_text(json.dumps(seams_all))

    rgb_dirs = {
        "gt": DATA_D405 / "images",
        "3dgs_l20": HERE / "results/full_renders/3dgs_l20",
        "3dgs_l0": VIEWER_OUT / "renders_fused",
        "3dgs_lidar_l5": HERE / "results/full_renders/3dgs_lidar_l5",
        "2dgs_l20": HERE / "results/full_renders/2dgs_l20",
        "2dgs_l0": HERE / "results/full_renders/2dgs_l0",
        "pgsr_l20": (HERE / "results/full_renders/pgsr_official_d405_l20")
        if (HERE / "results/full_renders/pgsr_official_d405_l20").exists()
        else (VIEWER_OUT / "renders_pgsr"),
        "pgsr_official_no_depth": HERE / "results/full_renders/pgsr_official_no_depth",
        "pgsr_official_lidar_l5": HERE / "results/full_renders/pgsr_official_lidar_l5",
    }

    def read_rgb(key: str, fn_png: str) -> np.ndarray:
        if key == "gt":
            return cv2.imread(str(rgb_dirs["gt"] / fn_png))
        stem = Path(fn_png).stem
        return cv2.imread(str(rgb_dirs[key] / f"{stem}.jpg"))

    vid_dir = HERE / "videos"
    fig_dir = HERE / "figures"
    out_2x3 = vid_dir / "cir1_ablation_rgb_seam_2x3.mp4"
    out_2x4 = vid_dir / "cir1_ablation_rgb_seam_2x4_with_gt.mp4"
    out_lid_2x2 = vid_dir / "cir1_lidar_vs_nodepth_2x2.mp4"

    p_2x3 = open_ffmpeg_writer(out_2x3, 1920, 1008, fps=15)
    p_2x4 = open_ffmpeg_writer(out_2x4, 1920, 768, fps=15)
    p_lid = open_ffmpeg_writer(out_lid_2x2, 1280, 1008, fps=15)

    for i, f in enumerate(tqdm.tqdm(frames, desc="encode_updated_videos")):
        fn = f["file_name"]
        is_val = bool(f.get("is_val", i % 16 == 0))
        orc = audit[i]["oracle"]

        gt_img = read_rgb("gt", fn)
        t_d405 = draw_tile(gt_img, "Raw D405 RGB-D (Hardware Depth)", seams_all["gt_d405"][i], orc, is_val)
        t_orc = draw_tile(gt_img, "GT RGB + 3D Weld-Plane Oracle", None, orc, is_val, oracle_only_mode=True)

        t_3d_sup = draw_tile(read_rgb("3dgs_l20", fn), "3DGS + D405 Depth (lambda=20)", seams_all["3dgs_l20"][i], orc, is_val)
        t_2d_sup = draw_tile(read_rgb("2dgs_l20", fn), "2DGS + D405 Depth (lambda=20)", seams_all["2dgs_l20"][i], orc, is_val)
        pg_sup_seams = seams_all.get("pgsr_official_d405_l20", seams_all["pgsr_l20"])
        t_pg_sup = draw_tile(read_rgb("pgsr_l20", fn), "PGSR (Official) + D405 Depth (lambda=20)", pg_sup_seams[i], orc, is_val)

        t_3d_no = draw_tile(read_rgb("3dgs_l0", fn), "3DGS w/o Depth (lambda=0)", seams_all["3dgs_l0"][i], orc, is_val)
        t_2d_no = draw_tile(read_rgb("2dgs_l0", fn), "2DGS w/o Depth (lambda=0)", seams_all["2dgs_l0"][i], orc, is_val)
        t_pg_no = draw_tile(read_rgb("pgsr_official_no_depth", fn), "PGSR (Official) w/o Depth (lambda=0)", seams_all["pgsr_official_no_depth"][i], orc, is_val)

        t_3d_lid = draw_tile(read_rgb("3dgs_lidar_l5", fn), "3DGS + LiDAR Depth (No RGB-D)", seams_all["3dgs_lidar_l5"][i], orc, is_val)
        t_pg_lid = draw_tile(read_rgb("pgsr_official_lidar_l5", fn), "PGSR + LiDAR Depth (No RGB-D)", seams_all["pgsr_official_lidar_l5"][i], orc, is_val)

        hdr = make_header_bar(1920, i, len(frames), is_val)
        row1_3 = np.hstack([t_3d_sup, t_2d_sup, t_pg_sup])
        row2_3 = np.hstack([t_3d_no, t_2d_no, t_pg_no])
        cv2.line(row1_3, (0, 479), (1920, 479), (70, 90, 115), 2)
        f_2x3 = np.vstack([hdr, row1_3, row2_3])
        p_2x3.stdin.write(f_2x3.tobytes())

        rz = lambda im: cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA)
        row1_4 = np.hstack([rz(t_d405), rz(t_3d_sup), rz(t_2d_sup), rz(t_pg_sup)])
        row2_4 = np.hstack([rz(t_orc), rz(t_3d_no), rz(t_2d_no), rz(t_pg_no)])
        cv2.line(row1_4, (0, 359), (1920, 359), (70, 90, 115), 2)
        f_2x4 = np.vstack([hdr, row1_4, row2_4])
        p_2x4.stdin.write(f_2x4.tobytes())

        hdr_lid = make_lidar_header_bar(1280, i, len(frames), is_val)
        row1_l = np.hstack([t_3d_lid, t_pg_lid])
        row2_l = np.hstack([t_3d_no, t_pg_no])
        cv2.line(row1_l, (0, 479), (1280, 479), (70, 90, 115), 2)
        f_lid = np.vstack([hdr_lid, row1_l, row2_l])
        p_lid.stdin.write(f_lid.tobytes())

        if i in (160, 480, 800):
            cv2.imwrite(str(fig_dir / f"video_preview_2x3_f{i:04d}.jpg"), f_2x3, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(fig_dir / f"video_preview_lidar_2x2_f{i:04d}.jpg"), f_lid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    for proc, path in [(p_2x3, out_2x3), (p_2x4, out_2x4), (p_lid, out_lid_2x2)]:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed on {path} ({rc}):\n{err}")
        print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
