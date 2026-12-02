"""Schematic: how the pseudo ground-truth weld seam is obtained (3 steps), drawn, no renders.

(a) keep frames where RGB-D, PGSR and 2DGS seams agree within 2.5 mm
(b) lift their seam points to the world, fit a weld plane and circle
(c) intersect the weld plane with the wall of EVERY frame -> seam line
Numbers: experiments/20261127_cir1_seam_failure_taxonomy (615 frames, 15,770 points, 0.69 mm, R=1.224 m).
Run: /ist-nas/users/pratchp/conda_envs/gsplat/bin/python make_oracle_method.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IDX = 242  # frame with a clearly visible, slanted seam
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json"))
A = audit[IDX]
frame_rgb = cv2.cvtColor(cv2.imread(str(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/gt_images" / (A["file_name"].rsplit(".", 1)[0] + ".png"))), cv2.COLOR_BGR2RGB)
FH, FW = frame_rgb.shape[:2]
from matplotlib import font_manager as fm

# Aptos (PowerPoint default) is proprietary: drop Aptos*.ttf into report/figures/fonts/ to use it, else fall back.
for _f in (HERE / "fonts").glob("Aptos*.ttf"):
    fm.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Aptos", "Calibri", "Carlito", "DejaVu Sans"], "font.size": 5.5, "pdf.fonttype": 42})

INK, MUTED = "#222222", "#777777"
C_RGBD, C_PGSR, C_2DGS = "#1b6ca8", "#c2410c", "#0f8b8d"
C_DET = "#1fa34a"
C_SEAM, C_PLANE = "#d62f8f", "#6b4eff"
WALL = "#d9dde3"

SH = 0.04  # shift of panels (b),(c) left to close the gap after panel (a)
FIGW, FIGH = 3.45, 0.95  # one IEEE column
fig = plt.figure(figsize=(FIGW, FIGH))
rng = np.random.default_rng(3)


from matplotlib.patches import PathPatch
from matplotlib.path import Path


def brace(ax, x, y0, y1, w=0.6, d=0.5, color=MUTED, lw=0.9):
    ym = 0.5 * (y0 + y1)
    P = Path
    v = [(x, y1), (x + w / 2, y1), (x + w / 2, y1 - d), (x + w / 2, ym + d), (x + w / 2, ym), (x + w, ym),
         (x + w, ym), (x + w / 2, ym), (x + w / 2, ym - d), (x + w / 2, y0 + d), (x + w / 2, y0), (x, y0)]
    c = [P.MOVETO, P.CURVE3, P.CURVE3, P.LINETO, P.CURVE3, P.CURVE3,
         P.MOVETO, P.CURVE3, P.CURVE3, P.LINETO, P.CURVE3, P.CURVE3]
    ax.add_patch(PathPatch(P(v, c), fc="none", ec=color, lw=lw))


def title(x, txt):
    fig.text(x, 0.99, txt, ha="left", va="top", fontsize=6.2, fontweight="bold", color=INK)


# (a) agreement
axa = fig.add_axes([0.0, 0.0, 0.29, 0.86])
axa.set_xlim(0, 10)
axa.set_ylim(0, 10)
axa.axis("off")
title(0.005, "(a) Agree")
names = [("RGB-D", C_RGBD, 0.00), ("PGSR", C_PGSR, 0.18), ("2DGS", C_2DGS, -0.12)]
for k, (nm, col, dx) in enumerate(names):
    y0 = 6.9 - k * 3.05
    axa.add_patch(Rectangle((0.1, y0), 4.6, 2.65, fc=WALL, ec=MUTED, lw=0.6))
    x_mid = 3.3 + dx * 1.6
    axa.plot([x_mid - 0.25, x_mid + 0.25], [y0 + 0.2, y0 + 2.45], color=col, lw=1.6, solid_capstyle="round")
    axa.text(0.3, y0 + 1.32, nm, fontsize=5.0, color=col, va="center", fontweight="bold")
brace(axa, 4.95, 1.0, 9.2, w=0.7, d=1.0)
axa.text(5.95, 5.1, "agree\n= keep", fontsize=5.3, color=INK, va="center", fontweight="bold")

# (b) 3D fit
axb = fig.add_axes([0.335-SH, -0.06, 0.27, 1.08], projection="3d")
title(0.35-SH, "(b) Fit plane")
R = 1.0
th = np.linspace(np.deg2rad(200), np.deg2rad(340), 60)
zc = np.linspace(-0.55, 0.55, 2)
TH, Z = np.meshgrid(th, zc)
axb.plot_surface(R * np.cos(TH), R * np.sin(TH), Z, color=WALL, alpha=0.35, linewidth=0, shade=False)
for z in (-0.55, 0.55):
    axb.plot(R * np.cos(th), R * np.sin(th), z * np.ones_like(th), color=MUTED, lw=0.5)
axb.plot(R * np.cos(th), R * np.sin(th), np.zeros_like(th), color=C_PLANE, lw=1.4, zorder=5)
tp = rng.uniform(th.min(), th.max(), 110)
nz = rng.normal(0, 0.015, (3, tp.size))
axb.scatter(R * np.cos(tp) + nz[0], R * np.sin(tp) + nz[1], nz[2] * 1.2, s=2.2, color=C_SEAM, depthshade=False, zorder=6)
pxs = np.array([-1.15, 1.15, 1.15, -1.15])
pys = np.array([-1.15, -1.15, -0.05, -0.05])
axb.plot_trisurf(pxs, pys, np.zeros(4), triangles=[[0, 1, 2], [0, 2, 3]], color=C_PLANE, alpha=0.12, linewidth=0)
axb.set_box_aspect((1.8, 1.0, 0.7), zoom=1.05)
axb.view_init(elev=24, azim=-72)
axb.set_axis_off()
axb.set_xlim(-1.1, 1.1)
axb.set_ylim(-1.2, 0.0)
axb.set_zlim(-0.6, 0.6)
fig.text(0.43, 0.19, "weld plane", fontsize=5.0, color=C_PLANE, va="center", ha="center", fontweight="bold")

# (c) per-frame intersection
axc = fig.add_axes([0.70-SH, 0.0, 0.34, 0.86])
axc.set_xlim(0, 10)
axc.set_ylim(0, 10)
axc.axis("off")
title(0.705-SH, "(c) Intersect")
# real frame, extent maps pixels -> data units (frame height 6.4 units, width keeps 4:3 in inches)
ext_w = 5.4
awi, ahi = 0.34 * FIGW, 0.86 * FIGH
ext_h = ext_w * (awi / ahi) * (FH / FW)  # axes are ~2.4 x 1.16 in for a 10 x 10 data box
x0f, y0f = 0.2, (10 - ext_h) / 2 - 0.2
axc.imshow(frame_rgb, extent=(x0f, x0f + ext_w, y0f, y0f + ext_h), aspect="auto", zorder=1)


def px2d(u, v):
    return x0f + u / FW * ext_w, y0f + (1 - v / FH) * ext_h


gx0, gy0 = px2d(A["oracle"]["u_top"], 0)
gx1, gy1 = px2d(A["oracle"]["u_bot"], FH - 4)
axc.plot([gx0, gx1], [gy0, gy1], color=C_PLANE, lw=1.2, solid_capstyle="round", zorder=3)
dxo = 1.5  # detected line placed beside the GT line, only to show e
axc.plot([gx0 + dxo, gx1 + dxo], [gy0, gy1], color=C_DET, lw=1.2, solid_capstyle="round", zorder=4)
ym_ = gy1 + 0.38 * (gy0 - gy1)
xm_ = gx1 + 0.38 * (gx0 - gx1)
axc.add_patch(FancyArrowPatch((xm_, ym_), (xm_ + dxo, ym_), arrowstyle="<->", mutation_scale=4, color=C_SEAM, lw=0.8, zorder=5))
axc.text(xm_ + dxo / 2, ym_ + 0.45, "$e$", fontsize=6.0, color=C_SEAM, ha="center", fontstyle="italic", zorder=5,
         bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
axc.text(ext_w + 0.7, y0f + 0.68 * ext_h, "pseudo GT", fontsize=5.0, color=C_PLANE, va="center", fontweight="bold")
axc.text(ext_w + 0.7, y0f + 0.28 * ext_h, "detected", fontsize=5.0, color=C_DET, va="center", fontweight="bold")

for x0, x1 in ((0.245, 0.29), (0.64-SH, 0.69-SH)):
    fig.add_artist(FancyArrowPatch((x0, 0.45), (x1, 0.45), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6, color=MUTED, lw=0.9))

out = HERE / "fig_oracle_method.pdf"
# crop to the drawn content (the invisible 3D axes would otherwise leave white space at the bottom)
from matplotlib.transforms import Bbox
DPI = 300
fig.savefig(HERE / "_tmp_full.png", dpi=DPI, facecolor="white")
_im = cv2.imread(str(HERE / "_tmp_full.png")); _ys, _xs = np.where((_im < 245).any(2))
_h = _im.shape[0]; pad = 0.02
bb = Bbox([[_xs.min() / DPI - pad, (_h - _ys.max()) / DPI - pad], [_xs.max() / DPI + pad, (_h - _ys.min()) / DPI + pad]])
(HERE / "_tmp_full.png").unlink()
fig.savefig(out, bbox_inches=bb)
fig.savefig(HERE / "fig_oracle_method.png", dpi=220, bbox_inches=bb)
print("saved", out)
