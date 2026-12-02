"""Supervision ablation: rendered depth + detected seam of 3DGS/2DGS/PGSR (columns) for four supervision levels (rows). Data: results/qualitative/sup_frame<idx>.* (render_supervision_ablation_frame.py)
Run: OMP_NUM_THREADS=2 python make_supervision_ablation.py 160 [--wide] -> fig_supervision_ablation.pdf/.png"""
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
WIDE = "--wide" in sys.argv
for _f in (HERE / "fonts").glob("Aptos*.ttf"):
    fm.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Aptos", "Calibri", "Carlito", "DejaVu Sans"], "font.size": 6, "pdf.fonttype": 42})
Z = np.load(EXP / f"results/qualitative/sup_frame{IDX}.npz"); M = json.load(open(EXP / f"results/qualitative/sup_frame{IDX}.json"))
C_DET, C_GT, INK = "#1fa34a", "#6b4eff", "#222222"
cmap = plt.get_cmap("turbo").copy(); cmap.set_bad("#0c1018")
O = M["oracle"]
def tile(ax, d, det):
    ax.imshow(np.where(d > 5, d, np.nan), cmap=cmap, vmin=55, vmax=95)
    ax.plot([O["u_top"], O["u_bot"]], [0, 476], color=C_GT, lw=1.0, solid_capstyle="round")
    txt = "no seam"
    if det is not None:
        p1, p2 = np.array(det["p1"], float), np.array(det["p2"], float); dv = p2 - p1
        if np.linalg.norm(dv) > 1e-3 and det.get("w_px", 0) > 3:
            perp = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv) * det["w_px"] * 0.5
            ax.add_patch(Polygon([p1 - perp, p2 - perp, p2 + perp, p1 + perp], closed=True, fc=C_DET, ec=C_DET, alpha=0.28, lw=0.4))
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_DET, lw=1.1, solid_capstyle="round")
        txt = f"{abs(det['err_mm'] - O['err_mm']):.1f} mm"
    ax.text(6, 470, txt, color="white", fontsize=5, va="bottom", ha="left", bbox=dict(fc="black", ec="none", alpha=0.55, pad=1.0))
    ax.set_xlim(0, 640); ax.set_ylim(480, 0); ax.axis("off")
W = 7.16 if WIDE else 3.45
fig = plt.figure(figsize=(W, 0.745 * (W - 0.18) / 3 * 4 / 0.955 + 0.0))
gs = fig.add_gridspec(4, 4, left=0, right=1, top=0.955, bottom=0, wspace=0.03, hspace=0.03, width_ratios=[0.08, 1, 1, 1])
ax = {(r, c): fig.add_subplot(gs[r, c]) for r in range(4) for c in range(4)}
rows = [("none", "None"), ("lidar", "LiDAR"), ("free", "LiDAR + normal"), ("rgbd", "RGB-D")]
for r, (suf, lab) in enumerate(rows):
    ax[(r, 0)].axis("off")
    bb = ax[(r, 0)].get_position()
    fig.text(bb.x0 + bb.width / 2, bb.y0 + bb.height / 2, lab, rotation=90, ha="center", va="center", fontsize=5.5, color=INK)
    for j, m in enumerate(("3dgs", "2dgs", "pgsr")):
        tile(ax[(r, 1 + j)], Z[f"{m}_{suf}"], M["dets"][f"{m}_{suf}"])
for j, m in enumerate(("3DGS", "2DGS", "PGSR")):
    bb = ax[(0, 1 + j)].get_position()
    fig.text(bb.x0 + bb.width / 2, 0.998, m, ha="center", va="top", fontsize=6.5, fontweight="bold", color=INK)
fig.savefig(HERE / "fig_supervision_ablation.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(HERE / "fig_supervision_ablation.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
print("saved", fig.get_size_inches())
