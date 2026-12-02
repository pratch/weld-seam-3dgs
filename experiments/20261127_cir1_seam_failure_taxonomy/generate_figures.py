#!/usr/bin/env python3
"""
generate_figures.py

Generates the three diagnostic figures for `20261127_cir1_seam_failure_taxonomy`:
  - figures/fig1_pgsr_missed_frames.jpg
  - figures/fig2_d405_vs_pgsr_disagreements.jpg
  - figures/fig3_trajectory_timeline_seams.png
"""

import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VIEWER_DIR = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_dashed_line(img, pt1, pt2, color, thickness=2, dash_len=10, gap_len=7):
    p1 = np.array(pt1, dtype=np.float32)
    p2 = np.array(pt2, dtype=np.float32)
    vec = p2 - p1
    dist = float(np.linalg.norm(vec))
    if dist < 1.0:
        return
    u = vec / dist
    s = 0.0
    while s < dist:
        e = min(dist, s + dash_len)
        a = tuple(np.round(p1 + u * s).astype(int))
        b = tuple(np.round(p1 + u * e).astype(int))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        s += dash_len + gap_len


def draw_method_overlay(base_bgr, det, oracle, title_txt, line_bgr=(255, 0, 255), draw_oracle=True):
    out = base_bgr.copy()
    h, w = out.shape[:2]
    # Camera center reference (yellow thin vertical line)
    cv2.line(out, (w // 2, 0), (w // 2, h), (0, 220, 255), 1, cv2.LINE_AA)

    # True 3D weld-plane oracle (cyan dashed line)
    if draw_oracle and oracle.get("in_fov", False):
        draw_dashed_line(out, (oracle["u_top"], 0), (oracle["u_bot"], h - 1), (255, 255, 0), thickness=2)

    if det is not None:
        p1 = np.array(det["p1"], dtype=np.float32)
        p2 = np.array(det["p2"], dtype=np.float32)
        d = p2 - p1
        dn = float(np.linalg.norm(d))
        if dn > 1e-3 and det.get("w_px", 0) > 3.0:
            d_u = d / dn
            perp = np.array([-d_u[1], d_u[0]], dtype=np.float32)
            hw = det["w_px"] * 0.5
            poly = np.array([p1 - perp * hw, p2 - perp * hw, p2 + perp * hw, p1 + perp * hw], dtype=np.int32)
            ov = out.copy()
            cv2.fillPoly(ov, [poly], (0, 190, 255))
            cv2.addWeighted(ov, 0.18, out, 0.82, 0, out)
        for px, py in det.get("pts", []):
            cv2.circle(out, (int(round(px)), int(round(py))), 2, (255, 255, 0), -1, cv2.LINE_AA)
        pt1 = (int(round(p1[0])), int(round(p1[1])))
        pt2 = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(out, pt1, pt2, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.line(out, pt1, pt2, line_bgr, 3, cv2.LINE_AA)
        sub_txt = f"err={det['err_mm']:+.1f} mm | w={det['w_mm']:.1f} mm ({det['n']} pts)"
        sub_col = (160, 255, 190)
    else:
        sub_txt = "NO DETECTION"
        sub_col = (110, 120, 255)

    hud = out.copy()
    cv2.rectangle(hud, (6, 6), (370, 58), (12, 16, 24), -1)
    cv2.addWeighted(hud, 0.78, out, 0.22, 0, out)
    cv2.putText(out, title_txt, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 242, 255), 1, cv2.LINE_AA)
    cv2.putText(out, sub_txt, (14, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.52, sub_col, 2, cv2.LINE_AA)
    return out


def add_oracle_to_gt_panel(img_bgr, oracle):
    out = img_bgr.copy()
    h, w = out.shape[:2]
    if oracle.get("in_fov", False):
        draw_dashed_line(out, (oracle["u_top"], 0), (oracle["u_bot"], h - 1), (255, 255, 0), thickness=2)
    return out


def make_header_bar(width, col_titles, title_main, subtitle):
    bar_h = 84
    bar = np.full((bar_h, width, 3), (18, 22, 32), dtype=np.uint8)
    cv2.putText(bar, title_main, (18, 31), cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, subtitle, (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (180, 220, 255), 1, cv2.LINE_AA)
    col_w = width // len(col_titles)
    cv2.line(bar, (0, 62), (width, 62), (60, 70, 90), 1)
    for ci, ct in enumerate(col_titles):
        cv2.putText(bar, ct, (ci * col_w + 10, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 235, 255), 1, cv2.LINE_AA)
    return bar


def make_row_banner(width, left_badge, right_detail, badge_bgr):
    bh = 32
    b = np.full((bh, width, 3), (28, 33, 46), dtype=np.uint8)
    cv2.rectangle(b, (0, 0), (435, bh), badge_bgr, -1)
    cv2.putText(b, left_badge, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(b, right_detail, (446, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (225, 232, 245), 1, cv2.LINE_AA)
    return b


def build_fig1(frames, pf, ms):
    """Figure 1: Group A (33 PGSR Ray-Plane Missed Frames) across all 4 Root-Cause Categories."""
    pw, ph = 400, 300
    cols = [
        "1. GT RGB + D405 Seam (Blue) + Oracle (Cyan--)",
        "2. GT D405 Depth (55-95 mm) + D405 Seam",
        "3. PGSR RGB Render + PGSR Seam",
        "4. PGSR Ray-Plane Depth + PGSR Seam",
    ]
    total_w = pw * 4

    cases = [
        (466, "A1: Border / Out-of-ROI (4/33 = 12.1%)",
         "idx=466 (frame_00531) | True seam at right border u=562 px (err=+48.8 mm), clipped by PGSR adaptive edge_ignore=65 px",
         (35, 95, 165)),
        (558, "A1: Border / Apex Exit (4/33 = 12.1%)",
         "idx=558 (frame_00635) | Turnaround apex: true seam at u=611 px (err=+57.6 mm); D405 fits diagonal glare outlier (+32.9 mm)",
         (35, 95, 165)),
        (655, "A2: Hard z_min=70 mm Clip (11/33 = 33.3%)",
         "idx=655 (frame_00760) | Camera tilts to 65.5 mm standoff -> 72.1% of PGSR pixels clipped by z_min=0.70 (Fixed by z_min=0.60!)",
         (25, 125, 95)),
        (808, "A2: Hard z_min=70 mm Clip (11/33 = 33.3%)",
         "idx=808 (frame_00950) | Median depth 67.5 mm (51.4% <= 70 mm) + glare speckle -> RANSAC fails (Fixed to 0.4 mm by z_min=0.60!)",
         (25, 125, 95)),
        (185, "A3: Left Stereo-Blind Cliff (13/33 = 39.4%)",
         "idx=185 (frame_00238) | Seam at u=80 px next to D405 left blind-zone cliff; PGSR cliff warps full-row polyfit (Fixed by V2/V3!)",
         (135, 85, 35)),
        (242, "A3: Left Stereo-Blind Cliff (13/33 = 39.4%)",
         "idx=242 (frame_00295) | Seam clearly visible at u=190 px (-24.8 mm), but 120 px left z<=0.7 cliff hijacks row argmin (Fixed by V2!)",
         (135, 85, 35)),
        (267, "A4: Genuine PGSR Surface Hole (5/33 = 15.2%)",
         "idx=267 (frame_00320) | Genuine 9.1% horizontal surface tear in PGSR across mid-plate (2DGS-MCMC stays continuous at -7.2 mm)",
         (45, 45, 165)),
        (399, "A4: PGSR Specular Floaters (5/33 = 15.2%)",
         "idx=399 (frame_00454) | Specular LED glare induces foreground PGSR depth floaters (<65 mm) right over the seam at u=409 px",
         (45, 45, 165)),
    ]

    blocks = [
        make_header_bar(
            total_w,
            cols,
            "Figure 1 - Taxonomy of All 33 PGSR Ray-Plane Non-Detections (Group A, cir1 1,016 Frames)",
            "Cyan dashed = 3D Circumferential Weld-Plane Oracle (0.39 mm med error). 22/33 (66.7%) recover via V2 (z_min=0.60, edge=20px); 29/33 (87.9%) across V1-V4.",
        )
    ]

    for idx, badge, detail, bcol in cases:
        f = frames[idx]
        rn = f["render_name"]
        orc = pf[idx]["oracle"]
        p1 = cv2.resize(add_oracle_to_gt_panel(cv2.imread(str(VIEWER_DIR / "gt_rgb_seam" / rn)), orc), (pw, ph))
        p2 = cv2.resize(add_oracle_to_gt_panel(cv2.imread(str(VIEWER_DIR / "gt_depth_seam" / rn)), orc), (pw, ph))
        p3 = cv2.resize(draw_method_overlay(cv2.imread(str(VIEWER_DIR / "renders_pgsr" / rn)), ms["pgsr"][idx], orc, "PGSR RGB + Seam"), (pw, ph))
        p4 = cv2.resize(draw_method_overlay(cv2.imread(str(VIEWER_DIR / "depth_pgsr" / rn)), ms["pgsr"][idx], orc, "PGSR Ray-Plane Depth"), (pw, ph))
        blocks.append(make_row_banner(total_w, badge, detail, bcol))
        blocks.append(np.hstack([p1, p2, p3, p4]))

    out_path = FIG_DIR / "fig1_pgsr_missed_frames.jpg"
    cv2.imwrite(str(out_path), np.vstack(blocks), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved {out_path}")


def build_fig2(frames, pf, ms):
    """Figure 2: Group B (D405 Dropouts) & Group C (Large Disagreements) - Who Is Right?"""
    pw, ph = 360, 270
    cols = [
        "1. GT RGB + D405 (Blue) + Oracle (Cyan--)",
        "2. GT D405 Depth + D405 Seam",
        "3. PGSR RGB + PGSR Seam (Magenta)",
        "4. PGSR Ray-Plane Depth + Seam",
        "5. 2DGS-MCMC RGB + Seam (Green)",
    ]
    total_w = pw * 5

    cases = [
        (214, "Group B: PGSR & 2DGS Win",
         "idx=214 (frame_00267) | Seam at u=55 px inside D405 left-stereo blind zone (D405=None). Both PGSR (-49.7 mm) & 2DGS (-49.4 mm) track true seam (-51.0 mm)!",
         (25, 130, 75)),
        (221, "Group C (|d|=79 mm): GS Wins",
         "idx=221 (frame_00274) | D405 (+29.2 mm, 2 pts) jumps onto dangling conduit on right; PGSR (-49.9 mm) & 2DGS (-50.0 mm) stay on true left seam!",
         (25, 130, 75)),
        (975, "Group C: D405 Glare Jump, 2DGS Wins",
         "idx=975 (frame_01120) | D405 (+2.5 mm, 91 pts) jumps 23 mm onto central vertical LED glare! 2DGS (-21.6 mm) tracks true seam (-20.6 mm); PGSR hits cliff.",
         (30, 115, 125)),
        (515, "Group C: Seam Outside ROI (67 frms)",
         "idx=515 (frame_00586) | Apex turnaround: seam at extreme right u=624 px (+63.0 mm). Without inlier gate, D405 (-24 mm), PGSR (-40 mm) & 2DGS (-28 mm) fit noise.",
         (120, 90, 35)),
        (147, "Group C (|d|=58 mm): D405 & 2DGS Win",
         "idx=147 (frame_00200) | D405 (-26.4 mm) & 2DGS (-26.9 mm) track true seam (-26.8 mm), while PGSR (+31.6 mm) jumps 58 mm onto right-side glare floaters.",
         (50, 50, 165)),
        (950, "Group C (|d|=69 mm): 2DGS Wins",
         "idx=950 (frame_01094) | Seam at left border u=46 px (-52.3 mm): 2DGS (-48.5 mm, 106 pts) tracks true seam; D405 clips edge (-31.8 mm); PGSR hits conduit (+37.4 mm).",
         (95, 50, 145)),
    ]

    blocks = [
        make_header_bar(
            total_w,
            cols,
            "Figure 2 - Disagreement Resolution (Groups B & C): Raw D405 Glare/Blind-Zone vs. PGSR & 2DGS-MCMC",
            "Cyan dashed = 3D Physical Weld-Plane Oracle. Across 50 D405-failed frames, 2DGS-MCMC locks onto the true seam on 42/50 (84%) and PGSR on 30/50 (60%).",
        )
    ]

    for idx, badge, detail, bcol in cases:
        f = frames[idx]
        rn = f["render_name"]
        orc = pf[idx]["oracle"]
        p1 = cv2.resize(add_oracle_to_gt_panel(cv2.imread(str(VIEWER_DIR / "gt_rgb_seam" / rn)), orc), (pw, ph))
        p2 = cv2.resize(add_oracle_to_gt_panel(cv2.imread(str(VIEWER_DIR / "gt_depth_seam" / rn)), orc), (pw, ph))
        p3 = cv2.resize(draw_method_overlay(cv2.imread(str(VIEWER_DIR / "renders_pgsr" / rn)), ms["pgsr"][idx], orc, "PGSR RGB + Seam", (255, 0, 255)), (pw, ph))
        p4 = cv2.resize(draw_method_overlay(cv2.imread(str(VIEWER_DIR / "depth_pgsr" / rn)), ms["pgsr"][idx], orc, "PGSR Ray-Plane Depth", (255, 0, 255)), (pw, ph))
        p5 = cv2.resize(draw_method_overlay(cv2.imread(str(VIEWER_DIR / "renders_2dgs_mcmc" / rn)), ms["2dgs_mcmc"][idx], orc, "2DGS-MCMC RGB + Seam", (80, 255, 140)), (pw, ph))
        blocks.append(make_row_banner(total_w, badge, detail, bcol))
        blocks.append(np.hstack([p1, p2, p3, p4, p5]))

    out_path = FIG_DIR / "fig2_d405_vs_pgsr_disagreements.jpg"
    cv2.imwrite(str(out_path), np.vstack(blocks), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved {out_path}")


def build_fig3(pf):
    """Figure 3: Full 1,016-Frame Trajectory Timeline of Seam Lateral Offset, Disagreements & V4 Fix."""
    n = len(pf)
    xs = np.arange(n)

    orc_err = np.array([r["oracle"]["err_mm"] if r["oracle"]["in_fov"] else np.nan for r in pf], dtype=float)
    d405_err = np.array([r["d405_err_mm"] if r["d405_err_mm"] is not None else np.nan for r in pf], dtype=float)
    pgsr_err = np.array([r["pgsr_err_mm"] if r["pgsr_err_mm"] is not None else np.nan for r in pf], dtype=float)
    m2d_err = np.array([r["m2d_err_mm"] if r["m2d_err_mm"] is not None else np.nan for r in pf], dtype=float)
    pgsr_v4 = np.array([r["pgsr_v4_err_mm"] if r["pgsr_v4_err_mm"] is not None else np.nan for r in pf], dtype=float)
    m2d_v4 = np.array([r["m2d_v4_err_mm"] if r["m2d_v4_err_mm"] is not None else np.nan for r in pf], dtype=float)

    diff_pg_d4 = np.abs(pgsr_err - d405_err)
    diff_pg_orc = np.abs(pgsr_err - orc_err)
    diff_m2_orc = np.abs(m2d_err - orc_err)

    plt.rcParams.update({
        "font.size": 10,
        "axes.facecolor": "#0f141e",
        "figure.facecolor": "#0a0e16",
        "text.color": "#e8eef8",
        "axes.labelcolor": "#dce6f7",
        "xtick.color": "#b8c6de",
        "ytick.color": "#b8c6de",
        "axes.edgecolor": "#323d52",
        "grid.color": "#232c3d",
    })

    fig, axes = plt.subplots(3, 1, figsize=(16, 10.5), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0, 1.15]})

    def shade_regimes(ax, add_labels=False):
        regimes = [
            (163, 191, "#f59e0b", 0.13, "Left Swerve\n+ Cliff", 69),
            (205, 223, "#10b981", 0.16, "D405 Blind Zone\n(GS Wins)", 48),
            (484, 558, "#ef4444", 0.16, "Turnaround Apex:\nSeam at Right Border u>595 px", 69),
            (626, 661, "#3b82f6", 0.15, "Close Standoff\nd < 70 mm", 69),
            (662, 687, "#f59e0b", 0.14, "Left Border\n+ Conduit", 46),
            (932, 968, "#10b981", 0.14, "D405 Blind Zone\n+ Conduit Edge", 69),
        ]
        for s, e, col, al, lbl, y_pos in regimes:
            ax.axvspan(s, e, color=col, alpha=al, lw=0)
            if add_labels:
                ax.text(0.5 * (s + e), y_pos, lbl, color=col, fontsize=7.6, ha="center", va="top", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f141e", edgecolor=col, alpha=0.88, lw=0.8))

    # Panel 1: Unmodified Paper Detector across GT D405, PGSR, 2DGS-MCMC vs 3D Oracle
    ax0 = axes[0]
    shade_regimes(ax0, add_labels=True)
    ax0.axhline(0, color="#64748b", lw=0.8, ls=":")
    ax0.axhline(45, color="#94a3b8", lw=0.7, ls="--", alpha=0.5)
    ax0.axhline(-45, color="#94a3b8", lw=0.7, ls="--", alpha=0.5)
    ax0.plot(xs, orc_err, color="#38bdf8", lw=2.0, ls="--", label="3D Weld-Plane Oracle (True Physical Seam)", zorder=5)
    ax0.plot(xs, d405_err, color="#60a5fa", lw=1.2, alpha=0.9, label="GT D405 (966/1016 = 95.1%)", zorder=3)
    ax0.plot(xs, m2d_err, color="#34d399", lw=1.2, alpha=0.9, label="2DGS-MCMC Mean (996/1016 = 98.0%)", zorder=4)
    ax0.plot(xs, pgsr_err, color="#f472b6", lw=1.15, alpha=0.88, label="PGSR Ray-Plane (983/1016 = 96.8%)", zorder=4)

    miss_pg = [i for i, r in enumerate(pf) if r["pgsr_err_mm"] is None]
    miss_d4 = [i for i, r in enumerate(pf) if r["d405_err_mm"] is None]
    ax0.scatter(miss_pg, np.full(len(miss_pg), -71.0), marker="|", s=75, lw=1.8, color="#f472b6", label=f"PGSR Missed ({len(miss_pg)})")
    ax0.scatter(miss_d4, np.full(len(miss_d4), -76.5), marker="|", s=75, lw=1.8, color="#60a5fa", label=f"D405 Missed ({len(miss_d4)})")
    ax0.set_ylim(-82, 76)
    ax0.set_ylabel("Seam Lateral Offset\nerror_center_mm (mm)")
    ax0.set_title("cir1 Full 1,016-Frame Trajectory — Unmodified Paper 1D Seam Detector vs. 3D Physical Weld-Plane Oracle", fontsize=12, fontweight="bold", pad=8)
    ax0.grid(True, alpha=0.5)
    ax0.legend(loc="lower left", ncol=3, fontsize=8.5, framealpha=0.85, facecolor="#131a28", edgecolor="#334155")

    # Panel 2: Disagreement Magnitude |PGSR - D405| and |Method - 3D Oracle|
    ax1 = axes[1]
    shade_regimes(ax1, add_labels=False)
    ax1.plot(xs, diff_pg_d4, color="#fbbf24", lw=1.1, alpha=0.9, label="|PGSR − D405| Disagreement (P95 = 40.95 mm)")
    ax1.plot(xs, diff_pg_orc, color="#f472b6", lw=1.0, alpha=0.8, label="|PGSR − 3D Oracle|")
    ax1.plot(xs, diff_m2_orc, color="#34d399", lw=1.0, alpha=0.85, label="|2DGS-MCMC − 3D Oracle|")
    ax1.axhline(5.0, color="#fb923c", lw=1.0, ls="--", label="5 mm Disagreement Threshold (136 frames)")
    ax1.axhline(15.0, color="#ef4444", lw=1.0, ls=":", label="15 mm Large-Outlier Threshold (83 frames)")
    ax1.set_ylim(0, 95)
    ax1.set_ylabel("|Centerline Δ| (mm)")
    ax1.set_title("Centerline Disagreement Spikes: 46% Driven by Seam Leaving ROI [46..594 px], Remaining by Glare/Border Cliffs", fontsize=10.8, fontweight="bold", pad=6)
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper right", ncol=3, fontsize=8.3, framealpha=0.85, facecolor="#131a28", edgecolor="#334155")

    # Panel 3: Improved Detector V4 (z_min=0.60, edge_ignore=20 px, RANSAC gate n>=20, 5-frame outlier filter)
    in_fov_m = np.array([r["oracle"]["in_fov"] for r in pf], dtype=bool)
    m2_tp = np.sum(in_fov_m & np.isfinite(m2d_v4) & (np.abs(m2d_v4 - orc_err) <= 5.0))
    m2_p95 = np.nanpercentile(np.abs(m2d_v4[in_fov_m] - orc_err[in_fov_m]), 95)
    pg_tp = np.sum(in_fov_m & np.isfinite(pgsr_v4) & (np.abs(pgsr_v4 - orc_err) <= 5.0))
    pg_p95 = np.nanpercentile(np.abs(pgsr_v4[in_fov_m] - orc_err[in_fov_m]), 95)

    ax2 = axes[2]
    shade_regimes(ax2, add_labels=False)
    ax2.axhline(0, color="#64748b", lw=0.8, ls=":")
    ax2.plot(xs, orc_err, color="#38bdf8", lw=2.0, ls="--", label="3D Weld-Plane Oracle", zorder=5)
    ax2.plot(xs, m2d_v4, color="#34d399", lw=1.4, alpha=0.95,
             label=f"2DGS-MCMC + V4 Detector Fix ({m2_tp}/1014 = {100*m2_tp/1014:.1f}% True Seam Recall, P95 = {m2_p95:.2f} mm!)", zorder=4)
    ax2.plot(xs, pgsr_v4, color="#f472b6", lw=1.2, alpha=0.88,
             label=f"PGSR Ray-Plane + V4 Detector Fix ({pg_tp}/1014 = {100*pg_tp/1014:.1f}% True Seam Recall, P95 = {pg_p95:.2f} mm)", zorder=3)
    ax2.set_ylim(-72, 75)
    ax2.set_xlim(0, n - 1)
    ax2.set_ylabel("Improved V4\nerror_center_mm (mm)")
    ax2.set_xlabel("Trajectory Frame Index (0 .. 1,015 — Upward Climb 0->515, Apex Turnaround 484->558, Downward Descent 559->1,015)")
    ax2.set_title("After Lightweight Detector Fix (V4: z_min=0.60, edge_ignore=20 px, RANSAC Inlier Gate n>=20, 5-Frame Jump Gate)", fontsize=10.8, fontweight="bold", pad=6)
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower left", ncol=3, fontsize=8.6, framealpha=0.85, facecolor="#131a28", edgecolor="#334155")

    plt.tight_layout()
    out_path = FIG_DIR / "fig3_trajectory_timeline_seams.png"
    fig.savefig(str(out_path), dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    scene = json.loads((VIEWER_DIR / "scene_data.json").read_text())
    ms = json.loads((VIEWER_DIR / "method_seams.json").read_text())
    pf = json.loads((HERE / "per_frame_audit.json").read_text())
    frames = scene["frames"]

    build_fig1(frames, pf, ms)
    build_fig2(frames, pf, ms)
    build_fig3(pf)


if __name__ == "__main__":
    main()
