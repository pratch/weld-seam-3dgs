"""Merged qualitative figure: input | rendered depth (3DGS, 2DGS, PGSR) | detected seam on the RGB image (same 3 methods).
Rows: RGB-D supervision / LiDAR + normal (RGB-D-free). Data: experiments/20261129_cir1_depth_supervision_ablation/results/qualitative/frame<idx>.*
Run: OMP_NUM_THREADS=2 python make_qualitative_merged.py <idx>   -> fig_qualitative_merged_f<idx>.pdf/.png"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import json, sys
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import Polygon
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"
IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 160
for _f in (HERE / "fonts").glob("Aptos*.ttf"):
    fm.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Aptos", "Calibri", "Carlito", "DejaVu Sans"], "font.size": 6, "pdf.fonttype": 42})
Z = np.load(EXP / f"results/qualitative/frame{IDX}.npz"); M = json.load(open(EXP / f"results/qualitative/frame{IDX}.json"))
stem = Path(M["file"]).stem
rgb = cv2.cvtColor(cv2.imread(str(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/gt_images" / f"{stem}.png")), cv2.COLOR_BGR2RGB)
C_DET, C_GT, INK = "#1fa34a", "#6b4eff", "#222222"
cmap = plt.get_cmap("turbo").copy(); cmap.set_bad("#0c1018")
O = M["oracle"]

def overlay(ax, det):
    ax.plot([O["u_top"], O["u_bot"]], [0, 476], color=C_GT, lw=1.0, solid_capstyle="round")
    txt = "no seam"
    if det is not None:
        p1, p2 = np.array(det["p1"], float), np.array(det["p2"], float)
        dv = p2 - p1
        if np.linalg.norm(dv) > 1e-3 and det.get("w_px", 0) > 3:
            perp = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv) * det["w_px"] * 0.5
            ax.add_patch(Polygon([p1 - perp, p2 - perp, p2 + perp, p1 + perp], closed=True, fc=C_DET, ec=C_DET, alpha=0.28, lw=0.4))
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_DET, lw=1.1, solid_capstyle="round")
        txt = f"{abs(det['err_mm'] - O['err_mm']):.1f} mm"
    ax.text(6, 470, txt, color="white", fontsize=5, va="bottom", ha="left", bbox=dict(fc="black", ec="none", alpha=0.55, pad=1.0))

def tile(ax, img, depth, det=None, mark=False):
    ax.imshow(np.where(img > 5, img, np.nan), cmap=cmap, vmin=55, vmax=95) if depth else ax.imshow(img)
    if mark: overlay(ax, det)
    ax.set_xlim(0, 640); ax.set_ylim(480, 0); ax.axis("off")

fig = plt.figure(figsize=(7.16, 2.1))
gs = fig.add_gridspec(2, 9, left=0, right=1, top=0.90, bottom=0, wspace=0.03, hspace=0.04, width_ratios=[1, 0.1, 1, 1, 1, 0.08, 1, 1, 1])
cols = [0, 2, 3, 4, 6, 7, 8]
ax = {(r, c): fig.add_subplot(gs[r, c]) for r in range(2) for c in range(9)}
for r in range(2):
    for c in (1, 5): ax[(r, c)].axis("off")
tile(ax[(0, 0)], rgb, False)
tile(ax[(1, 0)], Z["raw"], True, M["dets"]["raw"], mark=True)
for r, suf in ((0, "rgbd"), (1, "free")):
    for j, m in enumerate(("3dgs", "2dgs", "pgsr")):
        d = Z[f"{m}_{suf}"]
        tile(ax[(r, 2 + j)], d, True)
        tile(ax[(r, 6 + j)], rgb, False, M["dets"][f"{m}_{suf}"], mark=True)
def head(c0, c1, text, y, **kw):
    b0, b1 = ax[(0, c0)].get_position(), ax[(0, c1)].get_position()
    fig.text((b0.x0 + b1.x1) / 2, y, text, ha="center", va="top", **kw)
head(0, 0, "Input", 0.99, fontsize=6.5, fontweight="bold", color=INK)
head(2, 4, "Rendered depth", 0.99, fontsize=6.5, fontweight="bold", color=INK)
head(6, 8, "Detected seam", 0.99, fontsize=6.5, fontweight="bold", color=INK)
for j, m in enumerate(("3DGS", "2DGS", "PGSR")):
    head(2 + j, 2 + j, m, 0.935, fontsize=6, color=INK); head(6 + j, 6 + j, m, 0.935, fontsize=6, color=INK)
for r, t in ((0, "With RGB-D"), (1, "With LiDAR")):
    bb = ax[(r, 1)].get_position()
    fig.text(bb.x0 + bb.width / 2, bb.y0 + bb.height / 2, t, rotation=90, ha="center", va="center", fontsize=5.5, color=INK)
fig.savefig(HERE / f"fig_qualitative_merged_f{IDX:03d}.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(HERE / f"fig_qualitative_merged_f{IDX:03d}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
print("saved")
