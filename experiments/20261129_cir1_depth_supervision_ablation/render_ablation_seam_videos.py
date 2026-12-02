#!/usr/bin/env python3
"""
render_ablation_seam_videos.py

1. Renders full 1,016-frame RGB sequences + FastPaperSeamDetector (V0) 2D seam overlays
   for any missing `gsplat` ablation cells (`3dgs_l20`, `2dgs_l20`, `2dgs_l0`), reusing
   already-exported sequences for `3dgs_l0` (`renders_fused`), `pgsr_l20` (`renders_pgsr`),
   and `pgsr_l0` (`results/full_renders/pgsr_l0`), plus Raw D405 RGB-D seam detections.
2. Encodes two synchronized 15 fps H.264 MP4 comparison videos in `videos/`:
   - `cir1_ablation_rgb_seam_2x3.mp4` (1920 x 1008):
       * Row 1 (With Depth Supervision, λ=20):    3DGS (λ=20) | 2DGS (λ=20) | PGSR (λ=20)
       * Row 2 (Without Depth Supervision, λ=0):  3DGS (λ=0)  | 2DGS (λ=0)  | PGSR (λ=0)
   - `cir1_ablation_rgb_seam_2x4_with_gt.mp4` (1920 x 768):
       * Adds Left Column: Top = GT RGB + Raw D405 Seam | Bottom = GT RGB + 3D Oracle Seam
3. Exports sample comparison keyframes into `figures/` for inspection and documentation.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF3DGS = ROOT / "experiments/20261125_cir1_fused_pose_3dgs"
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
TAXONOMY_EXP = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"
VIEWER_OUT = REF3DGS / "viewer_export"
DATA = METHODS_EXP / "data/cir1_fused"
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"

for p in (str(METHODS_EXP), f"{GSPLAT_ROOT}/examples", GSPLAT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

from datasets.colmap import Parser  # noqa: E402
from export_method_seams import FastPaperSeamDetector  # noqa: E402
from gsplat.rendering import rasterization, rasterization_2dgs  # noqa: E402


@torch.no_grad()
def render_gsplat_sequence(
    cid: str,
    kind: str,
    ckpt_path: Path,
    parser: Parser,
    metric_m: float,
    frames: list,
    intr: dict,
    z_from_m: float,
    out_rgb_dir: Path,
):
    out_rgb_dir.mkdir(parents=True, exist_ok=True)
    s_cpu = torch.load(ckpt_path, map_location="cpu")["splats"]
    means = s_cpu["means"].cuda()
    quats = s_cpu["quats"].cuda()
    scales = torch.exp(s_cpu["scales"].cuda())
    opac = torch.sigmoid(s_cpu["opacities"].cuda())
    colors = (torch.cat([s_cpu["sh0"], s_cpu["shN"]], 1) if "shN" in s_cpu else s_cpu["sh0"]).cuda()
    sh = int(np.sqrt(colors.shape[1]) - 1)
    del s_cpu

    idx_map = {n: i for i, n in enumerate(parser.image_names)}
    det = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
    seams = []

    for f in tqdm.tqdm(frames, desc=f"render+seam:{cid}"):
        i = idx_map[f["file_name"]]
        stem = Path(f["file_name"]).stem
        c2w = torch.from_numpy(parser.camtoworlds[i]).float().cuda()[None]
        K = torch.from_numpy(parser.Ks_dict[parser.camera_ids[i]]).float().cuda()[None]

        if kind == "3dgs":
            r, _, _ = rasterization(
                means, quats, scales, opac, colors,
                torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
                render_mode="RGB+ED", near_plane=0.01, far_plane=10.0,
            )
            rgb = (r[0, ..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            d_m = r[0, ..., 3].cpu().numpy() * metric_m
        else:
            res = rasterization_2dgs(
                means, quats, scales, opac, colors,
                torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh,
                render_mode="RGB+ED", near_plane=0.01, far_plane=10.0,
            )
            rgb = (res[0][0, ..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            d_m = res[0][0, ..., 3].cpu().numpy() * metric_m

        cv2.imwrite(str(out_rgb_dir / f"{stem}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        z_paper = np.where(d_m > 0.005, d_m * z_from_m, np.nan)
        seams.append(det.detect_from_paper_z(z_paper))

    del colors, means, quats, scales, opac
    torch.cuda.empty_cache()
    return seams


def draw_dashed_line(img: np.ndarray, p1, p2, color, thickness=2, dash_len=12, gap_len=8):
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    vec = p2 - p1
    dist = float(np.linalg.norm(vec))
    if dist < 1.0:
        return
    u = vec / dist
    s = 0.0
    while s < dist:
        e = min(s + dash_len, dist)
        a = (int(round((p1[0] + u[0] * s) * 16)), int(round((p1[1] + u[1] * s) * 16)))
        b = (int(round((p1[0] + u[0] * e) * 16)), int(round((p1[1] + u[1] * e) * 16)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA, shift=4)
        s += dash_len + gap_len


def draw_tile(
    base_bgr: np.ndarray,
    title: str,
    det: dict | None,
    oracle: dict,
    is_val: bool,
    oracle_only_mode: bool = False,
) -> np.ndarray:
    img = base_bgr.copy()
    h, w = img.shape[:2]

    # Subtle yellow camera optical center reference line (matching paper UI)
    cv2.line(img, (w // 2, 0), (w // 2, h), (0, 210, 235), 1, cv2.LINE_AA)

    orc_in_fov = bool(oracle.get("in_fov", False))
    orc_err = oracle.get("err_mm", None)

    if oracle_only_mode:
        if orc_in_fov:
            p1 = (int(round(float(oracle["u_top"]) * 16)), 0)
            p2 = (int(round(float(oracle["u_bot"]) * 16)), (h - 1) * 16)
            cv2.line(img, p1, p2, (255, 255, 255), 5, cv2.LINE_AA, shift=4)
            cv2.line(img, p1, p2, (120, 255, 0), 3, cv2.LINE_AA, shift=4)
        hud = img.copy()
        cv2.rectangle(hud, (8, 8), (336, 78), (12, 16, 24), -1)
        cv2.addWeighted(hud, 0.76, img, 0.24, 0, img)
        cv2.putText(img, title, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 160), 2, cv2.LINE_AA)
        if orc_in_fov and orc_err is not None:
            cv2.putText(img, f"True 3D Seam: {orc_err:+.1f} mm (in FOV)", (16, 53),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 245, 255), 1, cv2.LINE_AA)
            cv2.putText(img, "Global 3D weld-plane projection", (16, 71),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 200, 220), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "True 3D Seam: outside camera FOV", (16, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 200), 1, cv2.LINE_AA)
        if is_val:
            cv2.rectangle(img, (w - 118, 8), (w - 8, 34), (20, 130, 220), -1)
            cv2.putText(img, "HELD-OUT", (w - 108, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    # Draw 3D Weld-Plane Oracle reference as crisp cyan-green dashed line
    if orc_in_fov:
        draw_dashed_line(
            img,
            (float(oracle["u_top"]), 0.0),
            (float(oracle["u_bot"]), float(h - 1)),
            color=(140, 255, 0),
            thickness=2,
            dash_len=11,
            gap_len=7,
        )

    # Draw Paper 1D Seam detection overlay if detected
    if det is not None:
        p1 = np.array(det["p1"], dtype=np.float32)
        p2 = np.array(det["p2"], dtype=np.float32)
        dv = p2 - p1
        dn = float(np.linalg.norm(dv))
        if dn > 1e-3:
            d = dv / dn
            perp = np.array([-d[1], d[0]], dtype=np.float32)
            half_w = float(det.get("w_px", 0.0)) * 0.5
            if half_w > 1.5:
                poly = np.array([
                    p1 - perp * half_w,
                    p2 - perp * half_w,
                    p2 + perp * half_w,
                    p1 + perp * half_w,
                ], dtype=np.int32)
                ov = img.copy()
                cv2.fillPoly(ov, [poly], (0, 220, 120))
                cv2.addWeighted(ov, 0.22, img, 0.78, 0, img)
                cv2.line(img, tuple(poly[0]), tuple(poly[1]), (0, 255, 120), 1, cv2.LINE_AA)
                cv2.line(img, tuple(poly[3]), tuple(poly[2]), (0, 255, 120), 1, cv2.LINE_AA)

        for pu, pv in det.get("pts", []):
            iu, iv = int(round(pu)), int(round(pv))
            if 0 <= iu < w and 0 <= iv < h:
                cv2.circle(img, (iu, iv), 2, (0, 255, 255), -1, cv2.LINE_AA)

        pt1 = (int(round(p1[0] * 16)), int(round(p1[1] * 16)))
        pt2 = (int(round(p2[0] * 16)), int(round(p2[1] * 16)))
        cv2.line(img, pt1, pt2, (255, 255, 255), 5, cv2.LINE_AA, shift=4)
        cv2.line(img, pt1, pt2, (255, 80, 0), 3, cv2.LINE_AA, shift=4)

        hud = img.copy()
        cv2.rectangle(hud, (8, 8), (348, 82), (12, 16, 24), -1)
        cv2.addWeighted(hud, 0.76, img, 0.24, 0, img)
        cv2.putText(img, title, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 245, 255), 2, cv2.LINE_AA)

        if orc_in_fov and orc_err is not None:
            d_orc = abs(float(det["err_mm"]) - float(orc_err))
            ok_col = (90, 255, 120) if d_orc <= 3.0 else ((0, 200, 255) if d_orc <= 5.0 else (90, 100, 255))
            tag = "HIT" if d_orc <= 3.0 else ("NEAR" if d_orc <= 5.0 else "FALSE POS")
            cv2.putText(
                img,
                f"Err: {det['err_mm']:+.1f} mm | |dOracle|: {d_orc:.1f} mm ({tag})",
                (16, 53),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                ok_col,
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                img,
                f"Err: {det['err_mm']:+.1f} mm (Oracle out of FOV)",
                (16, 53),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 190, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            img,
            f"Width: {det.get('w_mm', 0.0):.1f} mm ({det.get('n', 0)} inliers)",
            (16, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (180, 235, 200),
            1,
            cv2.LINE_AA,
        )
    else:
        hud = img.copy()
        cv2.rectangle(hud, (8, 8), (330, 62), (12, 16, 24), -1)
        cv2.addWeighted(hud, 0.76, img, 0.24, 0, img)
        cv2.putText(img, title, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 245, 255), 2, cv2.LINE_AA)
        msg = "NO SEAM DETECTED (missed)" if orc_in_fov else "No seam detected (out of FOV)"
        col = (95, 105, 255) if orc_in_fov else (175, 185, 200)
        cv2.putText(img, msg, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.49, col, 2, cv2.LINE_AA)

    if is_val:
        cv2.rectangle(img, (w - 118, 8), (w - 8, 34), (20, 130, 220), -1)
        cv2.putText(img, "HELD-OUT", (w - 108, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def make_header_bar(width: int, frame_idx: int, total_frames: int, is_val: bool) -> np.ndarray:
    bar = np.full((48, width, 3), (18, 22, 30), dtype=np.uint8)
    cv2.putText(
        bar,
        "Row 1: WITH D405 Depth Supervision (lambda=20)   |   Row 2: WITHOUT Depth Supervision (lambda=0, RGB-only)",
        (18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 242, 255),
        2,
        cv2.LINE_AA,
    )
    right_txt = f"Blue: Detected 1D Seam  |  Cyan Dashed: 3D Oracle GT  |  Frame {frame_idx + 1:04d}/{total_frames}"
    (tw, _), _ = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
    cv2.putText(
        bar,
        right_txt,
        (width - tw - 18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (150, 245, 190) if is_val else (190, 210, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.line(bar, (0, 47), (width, 47), (60, 75, 95), 1)
    return bar


def open_ffmpeg_writer(out_path: Path, width: int, height: int, fps: int = 15):
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def main():
    parser = Parser(data_dir=str(DATA), factor=1, normalize=True, test_every=16)
    metric_m = float(np.cbrt(np.linalg.det(np.linalg.inv(parser.transform)[:3, :3])))
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text().strip())
    scale_m_per_u16 = 1e-4 * depth_scale
    z_from_m = 10.0 / depth_scale

    scene_json = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = scene_json["intrinsics"], scene_json["frames"]
    audit = json.loads((TAXONOMY_EXP / "per_frame_audit.json").read_text())
    ms_existing = json.loads((VIEWER_OUT / "method_seams.json").read_text())

    seams_cache_path = HERE / "results/ablation_seams_v0.json"
    seams_all = json.loads(seams_cache_path.read_text()) if seams_cache_path.exists() else {}

    # 1. Raw D405 seam detections (2D overlay format)
    if "gt_d405" not in seams_all:
        det_d405 = FastPaperSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"])
        d405_seams = []
        for f in tqdm.tqdm(frames, desc="seam:gt_d405"):
            u16 = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED)
            d_m = u16.astype(np.float32) * scale_m_per_u16
            z_p = np.where(u16 > 0, d_m * z_from_m, np.nan)
            d405_seams.append(det_d405.detect_from_paper_z(z_p))
        seams_all["gt_d405"] = d405_seams

    # 2. Reuse existing viewer_export seams for 3dgs_l0 (fused) and pgsr_l20 (pgsr)
    seams_all["3dgs_l0"] = ms_existing["fused"]
    seams_all["pgsr_l20"] = ms_existing["pgsr"]
    seams_all["pgsr_l0"] = json.loads((HERE / "results/pgsr_l0_full_seams.json").read_text())

    # 3. Render full 1,016-frame RGB + V0 seams for the 3 gsplat ablation cells if not cached
    gsplat_jobs = [
        ("3dgs_l20", "3dgs", HERE / "results/3dgs_depth_l20/ckpts/ckpt_14999_rank0.pt"),
        ("2dgs_l20", "2dgs", HERE / "results/2dgs_depth_l20/ckpts/ckpt_29999.pt"),
        ("2dgs_l0", "2dgs", METHODS_EXP / "methods/2dgs_gsplat/results_pure_rgb/ckpts/ckpt_29999.pt"),
    ]
    for cid, kind, ckpt in gsplat_jobs:
        rdir = HERE / "results/full_renders" / cid
        if cid not in seams_all or not rdir.exists() or len(list(rdir.glob("*.jpg"))) < len(frames):
            seams_all[cid] = render_gsplat_sequence(cid, kind, ckpt, parser, metric_m, frames, intr, z_from_m, rdir)
            seams_cache_path.write_text(json.dumps(seams_all))

    seams_cache_path.write_text(json.dumps(seams_all))

    rgb_dirs = {
        "gt": DATA / "images",
        "3dgs_l20": HERE / "results/full_renders/3dgs_l20",
        "3dgs_l0": VIEWER_OUT / "renders_fused",
        "2dgs_l20": HERE / "results/full_renders/2dgs_l20",
        "2dgs_l0": HERE / "results/full_renders/2dgs_l0",
        "pgsr_l20": VIEWER_OUT / "renders_pgsr",
        "pgsr_l0": HERE / "results/full_renders/pgsr_l0",
    }

    vid_dir = HERE / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = HERE / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Video 1: Exact 2x3 (Row 1 = With Depth Sup, Row 2 = Without Depth Sup across 3DGS | 2DGS | PGSR)
    # 3 * 640 = 1920 wide, 48 header + 2 * 480 = 1008 tall (divisible by 16!)
    out_2x3 = vid_dir / "cir1_ablation_rgb_seam_2x3.mp4"
    # Video 2: 2x4 adding Left Column (Top: GT RGB + Raw D405 Seam | Bottom: GT RGB + 3D Oracle Seam)
    # Scaled 0.75x per tile -> 4 * 480 = 1920 wide, 48 header + 2 * 360 = 768 tall (divisible by 16!)
    out_2x4 = vid_dir / "cir1_ablation_rgb_seam_2x4_with_gt.mp4"

    p_2x3 = open_ffmpeg_writer(out_2x3, 1920, 1008, fps=15)
    p_2x4 = open_ffmpeg_writer(out_2x4, 1920, 768, fps=15)

    def read_rgb(key: str, fn_png: str) -> np.ndarray:
        if key == "gt":
            return cv2.imread(str(rgb_dirs["gt"] / fn_png))
        stem = Path(fn_png).stem
        return cv2.imread(str(rgb_dirs[key] / f"{stem}.jpg"))

    sample_indices = {160, 480, 800}

    for i, f in enumerate(tqdm.tqdm(frames, desc="encode_videos")):
        fn = f["file_name"]
        is_val = bool(f.get("is_val", i % 16 == 0))
        orc = audit[i]["oracle"]

        gt_img = read_rgb("gt", fn)
        t_d405 = draw_tile(gt_img, "Raw D405 RGB-D (Hardware Depth)", seams_all["gt_d405"][i], orc, is_val)
        t_orc = draw_tile(gt_img, "GT RGB + 3D Weld-Plane Oracle", None, orc, is_val, oracle_only_mode=True)

        t_3d_sup = draw_tile(read_rgb("3dgs_l20", fn), "3DGS + Depth Sup (lambda=20)", seams_all["3dgs_l20"][i], orc, is_val)
        t_2d_sup = draw_tile(read_rgb("2dgs_l20", fn), "2DGS + Depth Sup (lambda=20)", seams_all["2dgs_l20"][i], orc, is_val)
        t_pg_sup = draw_tile(read_rgb("pgsr_l20", fn), "PGSR + Depth Sup (lambda=20)", seams_all["pgsr_l20"][i], orc, is_val)

        t_3d_no = draw_tile(read_rgb("3dgs_l0", fn), "3DGS w/o Depth (lambda=0)", seams_all["3dgs_l0"][i], orc, is_val)
        t_2d_no = draw_tile(read_rgb("2dgs_l0", fn), "2DGS w/o Depth (lambda=0)", seams_all["2dgs_l0"][i], orc, is_val)
        t_pg_no = draw_tile(read_rgb("pgsr_l0", fn), "PGSR w/o Depth (lambda=0)", seams_all["pgsr_l0"][i], orc, is_val)

        hdr = make_header_bar(1920, i, len(frames), is_val)

        # 2x3 frame (1920 x 1008)
        row1_3 = np.hstack([t_3d_sup, t_2d_sup, t_pg_sup])
        row2_3 = np.hstack([t_3d_no, t_2d_no, t_pg_no])
        cv2.line(row1_3, (0, 479), (1920, 479), (70, 90, 115), 2)
        frame_2x3 = np.vstack([hdr, row1_3, row2_3])
        p_2x3.stdin.write(frame_2x3.tobytes())

        # 2x4 frame (1920 x 768)
        rz = lambda im: cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA)
        row1_4 = np.hstack([rz(t_d405), rz(t_3d_sup), rz(t_2d_sup), rz(t_pg_sup)])
        row2_4 = np.hstack([rz(t_orc), rz(t_3d_no), rz(t_2d_no), rz(t_pg_no)])
        cv2.line(row1_4, (0, 359), (1920, 359), (70, 90, 115), 2)
        frame_2x4 = np.vstack([hdr, row1_4, row2_4])
        p_2x4.stdin.write(frame_2x4.tobytes())

        if i in sample_indices:
            cv2.imwrite(str(fig_dir / f"video_preview_2x3_f{i:04d}.jpg"), frame_2x3, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(fig_dir / f"video_preview_2x4_f{i:04d}.jpg"), frame_2x4, [cv2.IMWRITE_JPEG_QUALITY, 92])

    for proc, path in [(p_2x3, out_2x3), (p_2x4, out_2x4)]:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed on {path} ({rc}):\n{err}")
        print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
