#!/usr/bin/env python3
"""
make_iros_vs_ours_slide.py

Generates a clean 16:9 presentation comparison diagram in report/presentation/:
  - iros_vs_ours_comparison.png (300 DPI for slides / Markdown)
  - iros_vs_ours_comparison.pdf (vector PDF for Beamer / Keynote / PowerPoint)
  - iros_vs_ours_comparison.svg (editable vector SVG for Figma / Google Slides / Inkscape)

Compares:
  Top:    Original IROS 2026 Pipeline (D405 RGB-D + FAST-LIO2 -> 1D Seam + Synthetic Noise Ribbon + YOLO Faults)
  Bottom: Proposed 3DGS Pipeline (RGB + LiDAR-Anchored Pose Fusion -> 2DGS/PGSR Surface -> Rendered Depth -> Seam/Faults + True 3D Mesh)
"""

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG_FONTS = ROOT / "report/figures/fonts"
EXP_ABL = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"
EXP_METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"
EXP_MESH = ROOT / "experiments/20261127_cir1_lidar_vs_pgsr_mesh"
STEM = "frame_00083_1375591950816"

plt.rcParams.update({
    "font.family": ["DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
})


def load_thumbnails():
    turbo = plt.get_cmap("turbo").copy()

    def depth_to_rgb(mm):
        out = (turbo(np.clip((mm - 55.0) / 40.0, 0.0, 1.0))[..., :3] * 255).astype(np.uint8)
        out[~(mm > 5.0)] = (16, 20, 30)
        return out

    rgb = cv2.cvtColor(
        cv2.imread(str(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/gt_images" / f"{STEM}.png")),
        cv2.COLOR_BGR2RGB,
    )
    ds = float((EXP_METH / "depth_scale.txt").read_text().strip())
    d405_mm = (
        cv2.imread(str(EXP_METH / "data/cir1_fused/depth" / f"{STEM}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        * 1e-4 * ds * 1000.0
    )
    d405_vis = depth_to_rgb(d405_mm)

    lid_raw = cv2.imread(str(EXP_ABL / "data/cir1_lidar/depth" / f"{STEM}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.1
    lid_vis = (rgb.astype(np.float32) * 0.32).astype(np.uint8)
    vv, uu = np.where(lid_raw > 5.0)
    for v, u in zip(vv, uu):
        c = turbo(np.clip((lid_raw[v, u] - 55.0) / 40.0, 0.0, 1.0))[:3]
        cv2.circle(lid_vis, (int(u), int(v)), 4, tuple(int(255 * x) for x in c), -1)

    z_npz = np.load(EXP_ABL / "results/qualitative/frame32.npz")
    m_json = json.loads((EXP_ABL / "results/qualitative/frame32.json").read_text())
    ren_depth_vis = depth_to_rgb(z_npz["pgsr_free"])
    det = m_json["dets"]["pgsr_free"]

    # Extract glare-free raking clay crop from Exp 3 mesh concat (top-right panel: cols 1200..1600, rows 34..300)
    concat_path = EXP_MESH / "figures/pgsr_mesh_render_concat.jpg"
    if concat_path.exists():
        mc = cv2.cvtColor(cv2.imread(str(concat_path)), cv2.COLOR_BGR2RGB)
        clay_vis = cv2.resize(mc[36:300, 1200:1600], (640, 480), interpolation=cv2.INTER_AREA)
    else:
        clay_vis = cv2.cvtColor(cv2.imread(str(EXP_ABL / "results/qualitative/splat_overview.png")), cv2.COLOR_BGR2RGB)

    # Generate schematic thumbnail for IROS synthetic random-noise ribbon: p_dense = p_int + eps
    rng = np.random.default_rng(7)
    synth = np.full((360, 480, 3), (18, 23, 34), dtype=np.uint8)
    # Subtle grid
    for gx in range(40, 480, 60):
        cv2.line(synth, (gx, 0), (gx, 360), (32, 40, 56), 1)
    for gy in range(40, 360, 60):
        cv2.line(synth, (0, gy), (480, gy), (32, 40, 56), 1)
    t = np.linspace(25, 335, 350)
    cx_curve = 240 + 28 * np.sin((t - 25) / 310.0 * np.pi)
    # Uniform random noise ribbon around 1D spline
    n_pts = 1600
    ti = rng.integers(0, len(t), size=n_pts)
    px = (cx_curve[ti] + rng.uniform(-26, 26, size=n_pts)).astype(int)
    py = (t[ti] + rng.uniform(-4, 4, size=n_pts)).astype(int)
    for x, y in zip(px, py):
        if 0 <= x < 480 and 0 <= y < 360:
            cv2.circle(synth, (int(x), int(y)), 1, (110, 175, 255), -1)
    # 1D smoothed spline
    pts_sp = np.column_stack([cx_curve, t]).astype(np.int32)
    cv2.polylines(synth, [pts_sp], False, (255, 210, 60), 3, cv2.LINE_AA)
    # Snapped YOLO fault markers (red stars/circles)
    for idx_f in [95, 245]:
        fx_p, fy_p = int(cx_curve[idx_f]), int(t[idx_f])
        cv2.circle(synth, (fx_p, fy_p), 9, (255, 75, 85), -1, cv2.LINE_AA)
        cv2.circle(synth, (fx_p, fy_p), 11, (255, 255, 255), 2, cv2.LINE_AA)

    return {
        "rgb": rgb,
        "d405": d405_vis,
        "lidar": lid_vis,
        "ren_depth": ren_depth_vis,
        "clay_mesh": clay_vis,
        "synth_ribbon": synth,
        "det": det,
    }


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    th = load_thumbnails()

    # 16:9 widescreen slide layout
    W, H = 16.0, 9.0
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Palette
    INK = "#1e293b"
    MUTED = "#64748b"
    RED_ACC = "#dc2626"
    RED_BG = "#fef2f2"
    RED_BD = "#fca5a5"
    BLUE_ACC = "#0284c7"
    BLUE_BG = "#f0f9ff"
    BLUE_BD = "#7dd3fc"
    GREEN_ACC = "#059669"
    GREEN_BG = "#ecfdf5"
    GREEN_BD = "#6ee7b7"
    AMBER_ACC = "#d97706"
    CARD_TOP = "#f8fafc"
    CARD_BOT = "#f4f9ff"

    # Slide Title
    ax.text(
        0.45, 8.62,
        "Weld Seam Reconstruction & Fault Localization: Original IROS 2026 vs. Proposed 3DGS Pipeline",
        fontsize=15.5, fontweight="bold", color=INK, ha="left", va="center",
    )
    ax.text(
        0.45, 8.27,
        "Replacing noisy single-frame RGB-D depth with multi-view LiDAR-anchored Gaussian Surface Splatting (zero COLMAP)",
        fontsize=10.5, color=MUTED, ha="left", va="center",
    )

    # Helper functions
    def add_lane(x, y, w, h, title, badge_text, bg, bd, title_color):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.14",
            fc=bg, ec=bd, lw=1.6, zorder=0.5
        ))
        ax.text(x + 0.22, y + h - 0.26, title, fontsize=12.0, fontweight="bold", color=title_color, ha="left", va="center", zorder=2)
        if badge_text:
            ax.text(
                x + w - 0.22, y + h - 0.26, badge_text,
                fontsize=9.2, fontweight="bold", color=title_color, ha="right", va="center",
                bbox=dict(fc="white", ec=bd, lw=1.0, boxstyle="round,pad=0.28"), zorder=2,
            )

    def add_box(x, y, w, h, header, body, fc="white", ec="#cbd5e1", hc=INK, lw=1.2, fs_h=9.8, fs_b=8.5, ls="-"):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.09",
            fc=fc, ec=ec, lw=lw, ls=ls, zorder=2
        ))
        if body:
            n_h = header.count("\n") + 1
            h_pad = 0.24 if n_h == 1 else 0.34
            ax.text(x + w / 2, y + h - h_pad, header, fontsize=fs_h, fontweight="bold", color=hc, ha="center", va="center", linespacing=1.18, zorder=3)
            ax.text(x + w / 2, y + (h - h_pad * 1.65) / 2, body, fontsize=fs_b, color=INK, ha="center", va="center", linespacing=1.30, zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, header, fontsize=fs_h, fontweight="bold", color=hc, ha="center", va="center", linespacing=1.3, zorder=3)

    def add_thumb(x, y, w, h, img, label, ec="#64748b", stack=0, chip_bg="black", overlay_fn=None):
        for k in range(stack, 0, -1):
            dx, dy = 0.05 * k, 0.05 * k
            ax.imshow(img, extent=(x + dx, x + dx + w, y + dy, y + dy + h), aspect="auto", zorder=1.8 - 0.1 * k)
            ax.add_patch(Rectangle((x + dx, y + dy), w, h, fc="none", ec="#94a3b8", lw=0.7, zorder=1.9 - 0.1 * k))
        ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", zorder=2.5)
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=1.3, zorder=3.2))
        if overlay_fn:
            overlay_fn(x, y, w, h)
        ax.text(
            x + 0.05, y + h - 0.05, label,
            fontsize=7.8, fontweight="bold", color="white", ha="left", va="top", zorder=4,
            bbox=dict(fc=chip_bg, ec="none", alpha=0.78, boxstyle="round,pad=0.2"),
        )

    def arrow(p1, p2, color="#475569", lw=1.6, ls="-", rad=0.0, label="", lpos=(0, 0), lcolor=None):
        conn = f"arc3,rad={rad}"
        ax.add_patch(FancyArrowPatch(
            p1, p2, arrowstyle="-|>", mutation_scale=13,
            color=color, lw=lw, ls=ls, connectionstyle=conn, zorder=5
        ))
        if label:
            ax.text(lpos[0], lpos[1], label, fontsize=8.0, color=lcolor or color, fontweight="bold", ha="center", va="center", zorder=6)

    # =========================================================================
    # TOP LANE: ORIGINAL IROS 2026 PAPER
    # =========================================================================
    add_lane(
        0.35, 4.55, 15.30, 3.42,
        "A. Original IROS 2026 Pipeline (Chitsiriparat et al.)",
        "Relies on Raw Single-Frame D405 Stereo Depth  ·  No True 3D Surface",
        CARD_TOP, "#cbd5e1", "#334155",
    )

    # 1. Sensors (Top Left — stacked cleanly so zero arrows cross thumbnails!)
    add_thumb(0.60, 6.42, 1.24, 0.88, th["rgb"], "D405 RGB", ec="#64748b", stack=1)
    add_thumb(2.14, 6.42, 1.24, 0.88, th["d405"], "Raw D405 Depth", ec=RED_ACC, stack=1, chip_bg=RED_ACC)
    ax.text(2.76, 6.29, "Blind strip + glare holes", fontsize=7.5, color=RED_ACC, fontweight="bold", ha="center", va="top")

    add_box(
        0.60, 4.78, 2.84, 1.22,
        "Livox Mid-360 LiDAR + IMU",
        "Onboard FAST-LIO2 odometry\n→ 6-DoF robot pose $\\mathbf{T}_b^W$ (10 Hz)\n(cm-scale beam too coarse for welds)",
        fc="white", ec="#94a3b8", fs_h=9.5, fs_b=8.2,
    )

    # 2. Local Per-Frame Detection (Top Mid-Left)
    add_box(
        4.05, 6.60, 2.95, 0.95,
        "YOLO Fault Detector (2D)",
        "Detects target markers $(u_c, v_c)$ on RGB\n+ projects via working standoff $d_w$",
        fc="white", ec="#94a3b8", fs_h=9.5, fs_b=8.2,
    )
    add_box(
        4.05, 5.22, 2.95, 1.18,
        "1D Depth Seam Detector",
        "RANSAC plane tilt + deg-2 poly detrend\n+ Gaussian matched filter + 2D TLS line\n→ 1D center $\\bar{\\mathbf{p}}^c_{\\mathrm{seam}}$ & width $\\Delta w$ only",
        fc=RED_BG, ec=RED_BD, hc=RED_ACC, fs_h=9.5, fs_b=8.2,
    )

    # Route D405 RGB -> YOLO cleanly between lane title and Raw D405 Depth
    arrow((1.35, 7.36), (4.02, 7.32), color="#475569", rad=-0.08)
    arrow((3.44, 6.72), (4.02, 5.92), color=RED_ACC, rad=-0.10)

    # 3. Coordinate Fusion & Smoothing (Top Mid-Right)
    add_box(
        7.55, 6.02, 3.20, 1.50,
        "Global Fusion & 1D Spline",
        "• Chain $\\mathbf{p}^W = \\mathbf{T}_b^W \\mathbf{T}_c^b \\bar{\\mathbf{p}}^c_{\\mathrm{seam}}$ (nominal $\\mathbf{T}_c^b$)\n"
        "• PCA ordering + Savitzky–Golay filter\n"
        "• Snap YOLO faults to 1D spline (KD-tree)\n  + velocity-adaptive clustering",
        fc="white", ec="#94a3b8", fs_h=9.5, fs_b=8.1,
    )
    arrow((7.03, 7.05), (7.52, 6.95))
    arrow((7.03, 5.82), (7.52, 6.45))
    # Route LiDAR 6-DoF Pose cleanly underneath 1D Depth Seam Detector
    arrow((3.47, 5.02), (8.25, 5.99), rad=0.22, label="6-DoF Pose $\\mathbf{T}_b^W$", lpos=(5.85, 4.78), lcolor="#475569")

    # 4. Output: Synthetic Ribbon (Top Right)
    add_thumb(11.30, 6.14, 1.65, 1.32, th["synth_ribbon"], "Synthetic Ribbon", ec=RED_ACC, chip_bg="#b91c1c")
    add_box(
        13.12, 6.14, 2.32, 1.32,
        "IROS Map Output",
        "• 1D seam path + fault xyz\n"
        "• Fake random-noise cloud:\n  $\\mathbf{p}_{\\mathrm{dense}} = \\mathbf{p}_{\\mathrm{int}} + \\boldsymbol{\\epsilon}$\n"
        "• No 3D bead relief / mesh",
        fc=RED_BG, ec=RED_BD, hc=RED_ACC, fs_h=9.5, fs_b=8.1,
    )
    arrow((10.78, 6.78), (11.26, 6.78))
    ax.text(
        11.95, 5.26,
        "Limitations:  (1) D405 stereo blind zone & LED glare dropouts   ·   "
        "(2) Nominal mounting / host stamps (63.6 px error)\n"
        "                       (3) Outputs a synthetic noise ribbon — cannot inspect 3D weld crown, toe angle, ripples, or micro-defects",
        fontsize=8.0, color="#991b1b", ha="center", va="center",
        bbox=dict(fc="#fff1f2", ec=RED_BD, lw=1.0, boxstyle="round,pad=0.30"), zorder=3,
    )

    # =========================================================================
    # CENTER CALLOUT BANNER
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (2.35, 3.98), 11.30, 0.42, boxstyle="round,pad=0.02,rounding_size=0.18",
        fc="#0f172a", ec="#0284c7", lw=1.5, zorder=6
    ))
    ax.text(
        8.00, 4.19,
        "What We Change:  Replace Raw RGB-D Depth with Multi-View LiDAR-Anchored 2DGS / PGSR Surface Splatting  →  Render Clean Depth + True 3D Mesh",
        fontsize=9.2, fontweight="bold", color="#f8fafc", ha="center", va="center", zorder=7,
    )

    # =========================================================================
    # BOTTOM LANE: OUR PROPOSED 3DGS / 2DGS / PGSR PIPELINE
    # =========================================================================
    add_lane(
        0.35, 0.28, 15.30, 3.55,
        "B. Proposed Pipeline (Ours: LiDAR-Anchored Gaussian Splatting Replaces Raw RGB-D)",
        "Works RGB-D-Free (RGB + LiDAR) or w/ D405  ·  True Sub-mm 3D Surface",
        CARD_BOT, BLUE_BD, BLUE_ACC,
    )

    # 1. Sensors & Pose Fusion (Bottom Left)
    add_thumb(0.60, 2.30, 1.24, 0.92, th["rgb"], "Monocular RGB", ec=BLUE_ACC, stack=2, chip_bg=BLUE_ACC)
    add_thumb(2.14, 2.30, 1.24, 0.92, th["lidar"], "Livox LiDAR + IMU", ec=BLUE_ACC, stack=2, chip_bg="#0369a1")
    ax.text(2.98, 2.16, "No RGB-D required*", fontsize=7.6, color=BLUE_ACC, fontweight="bold", ha="center", va="top")

    add_box(
        0.60, 0.50, 2.84, 1.32,
        "Calibrated Pose Fusion (No COLMAP)",
        "FAST-LIO2 + calibrated $\\mathbf{T}_c^b$ + Viterbi\n"
        "exposure re-timing + fwd/return loop BA\n"
        "→ 1.02 px multi-pass accuracy (was 63.6 px)",
        fc=BLUE_BG, ec=BLUE_BD, hc=BLUE_ACC, fs_h=9.1, fs_b=8.0,
    )
    arrow((2.16, 2.26), (1.98, 1.85), color=BLUE_ACC)
    arrow((1.22, 2.26), (1.62, 1.85), color=BLUE_ACC)

    # 2. Multi-View Surface Splatting (Bottom Mid-Left — core replacement block!)
    add_box(
        4.02, 0.92, 3.12, 2.28,
        "Multi-View Surface Splatting\n(2DGS-MCMC / Official PGSR)",
        "• Seeded from LiDAR / fused poses\n"
        "• $\\mathcal{L}_{\\mathrm{rgb}} + \\lambda_d \\mathcal{L}_{\\mathrm{depth}} + \\lambda_n \\mathcal{L}_{\\mathrm{normal}}$\n"
        "  (sparse LiDAR + YOSO normal, or D405*)\n"
        "• Heals blind zones & LED glare across\n"
        "  views into one coherent 3D wall\n"
        "  (or 0-step online surfels @ 62 Hz)",
        fc="#e0f2fe", ec=BLUE_ACC, hc="#0369a1", lw=1.8, fs_h=9.3, fs_b=7.9,
    )
    arrow((3.48, 2.75), (3.99, 2.45), color=BLUE_ACC)
    arrow((3.48, 1.18), (3.99, 1.55), color=BLUE_ACC)

    # 3. Rendered Depth -> Drop-in Seam & Fault Detector (Bottom Mid-Right)
    add_thumb(7.65, 2.15, 1.36, 1.02, th["ren_depth"], "Rendered Depth", ec=GREEN_ACC, chip_bg=GREEN_ACC)
    ax.text(8.33, 2.02, "Hole-free metric depth $\\hat{D}$", fontsize=7.6, color=GREEN_ACC, fontweight="bold", ha="center", va="top")

    add_box(
        9.45, 2.05, 2.45, 1.18,
        "Same Seam + YOLO Modules",
        "Drop-in D405-format $\\hat{D}$:\n"
        "• 1D Seam Detector (+ V4 gates)\n"
        "• 3D metric projection of\n  YOLO fault detections",
        fc="white", ec=GREEN_BD, hc=GREEN_ACC, fs_h=9.0, fs_b=7.9,
    )
    arrow((7.17, 2.42), (7.62, 2.62), color=GREEN_ACC, label="render", lpos=(7.39, 2.76))
    arrow((9.04, 2.66), (9.42, 2.66), color=GREEN_ACC)

    # Bottom sub-branch: TSDF Mesh extraction
    add_box(
        7.65, 0.50, 4.25, 1.18,
        "TSDF Fusion & 3D Digital Twin",
        "Fuse unbiased ray-plane depth $\\hat{D}_{\\mathrm{plane}}$ at 1.2 mm voxels\n"
        "→ 959k-triangle metric surface mesh + interactive WebGL viewer\n"
        "(*LiDAR+Normal: 1.65 mm MAE  ·  Optional D405: 0.52 mm MAE)",
        fc="white", ec=BLUE_BD, hc=BLUE_ACC, fs_h=9.0, fs_b=7.7,
    )
    arrow((7.17, 1.55), (7.62, 1.12), color=BLUE_ACC)

    # 4. Dual Outputs (Bottom Right)
    det = th["det"]

    def draw_seam_overlay(x, y, w, h):
        sc = lambda p: (x + p[0] / 640.0 * w, y + (1.0 - p[1] / 480.0) * h)
        p1, p2 = np.array(det["p1"], float), np.array(det["p2"], float)
        dv = p2 - p1
        perp = np.array([-dv[1], dv[0]]) / (np.linalg.norm(dv) + 1e-8) * det["w_px"] * 0.5
        ax.add_patch(Polygon(
            [sc(p1 - perp), sc(p2 - perp), sc(p2 + perp), sc(p1 + perp)],
            closed=True, fc="#10b981", ec="#10b981", alpha=0.32, lw=0.6, zorder=3.5
        ))
        a, b = sc(p1), sc(p2)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#ecfdf5", lw=2.6, zorder=3.6)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#059669", lw=1.6, zorder=3.7)

    add_thumb(12.35, 2.08, 1.42, 1.07, th["rgb"], "Robust Seam + Faults", ec=GREEN_ACC, chip_bg=GREEN_ACC, overlay_fn=draw_seam_overlay)
    add_thumb(12.35, 0.52, 1.42, 1.07, th["clay_mesh"], "True 3D Weld Mesh", ec=BLUE_ACC, chip_bg="#0369a1")

    add_box(
        13.90, 2.08, 1.56, 1.07,
        "Better Tracking",
        "• 93–98% recall\n• 0.45 mm med err\n• P95: 86 → 2.8 mm\n• Bridges blind zone",
        fc=GREEN_BG, ec=GREEN_BD, hc=GREEN_ACC, fs_h=8.9, fs_b=7.8,
    )
    add_box(
        13.90, 0.52, 1.56, 1.07,
        "True 3D Surface",
        "• Real weld crown,\n  ripples & toes\n• Glare-free mesh\n• Virtual NDT twin",
        fc=BLUE_BG, ec=BLUE_BD, hc=BLUE_ACC, fs_h=8.9, fs_b=7.8,
    )
    arrow((11.93, 2.62), (12.31, 2.62), color=GREEN_ACC)
    arrow((11.93, 1.06), (12.31, 1.06), color=BLUE_ACC)

    for ext in ("png", "pdf", "svg"):
        out_p = HERE / f"iros_vs_ours_comparison.{ext}"
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.06, facecolor="white", **kw)
        print(f"Saved {out_p} ({out_p.stat().st_size / 1e3:.0f} KB)")
    plt.close(fig)


if __name__ == "__main__":
    main()
