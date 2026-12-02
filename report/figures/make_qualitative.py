"""Qualitative figure: input + rendered depth of 3DGS / 2DGS / PGSR with RGB-D and RGB-D-free supervision, with detected and pseudo-GT seam.
Data: experiments/20261129_cir1_depth_supervision_ablation/render_qualitative_frame.py (frame IDX).
Run: OMP_NUM_THREADS=2 /ist-nas/users/pratchp/conda_envs/gsplat/bin/python make_qualitative.py"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import json, sys
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Polygon
from matplotlib import font_manager as fm
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"
IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 976
PLAIN = "--plain" in sys.argv  # depth maps only: no GT / detected seam / error labels
SUFFIX = "" if len(sys.argv) < 3 or sys.argv[2].startswith("--") else "_" + sys.argv[2]
for _f in (HERE / "fonts").glob("Aptos*.ttf"):
    fm.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Aptos", "Calibri", "Carlito", "DejaVu Sans"], "font.size": 6.5, "pdf.fonttype": 42})
Z = np.load(EXP / f"results/qualitative/frame{IDX}.npz")
M = json.load(open(EXP / f"results/qualitative/frame{IDX}.json"))
stem = Path(M["file"]).stem
rgb = cv2.cvtColor(cv2.imread(str(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/gt_images" / f"{stem}.png")), cv2.COLOR_BGR2RGB)
C_DET, C_GT, INK = "#1fa34a", "#6b4eff", "#222222"
cmap = plt.get_cmap("turbo").copy(); cmap.set_bad("#0c1018")
O = M["oracle"]

def show(ax, img, det=None, depth=True, label=None):
    if depth:
        ax.imshow(np.where(img > 5, img, np.nan), cmap=cmap, vmin=55, vmax=95)
    else:
        ax.imshow(img)
    if PLAIN:
        ax.set_xlim(0, 640); ax.set_ylim(480, 0); ax.axis("off")
        return
    ax.plot([O["u_top"], O["u_bot"]], [0, 476], color=C_GT, lw=1.1, solid_capstyle="round")
    txt = "no seam"
    if det is not None:
        p1, p2 = np.array(det["p1"], float), np.array(det["p2"], float)
        dv = p2 - p1
        if np.linalg.norm(dv) > 1e-3 and det.get("w_px", 0) > 3:
            perp = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv) * det["w_px"] * 0.5  # band = detected seam width, as in the videos
            ax.add_patch(Polygon([p1 - perp, p2 - perp, p2 + perp, p1 + perp], closed=True, fc=C_DET, ec=C_DET, alpha=0.28, lw=0.5))
        ax.plot([det["p1"][0], det["p2"][0]], [det["p1"][1], det["p2"][1]], color=C_DET, lw=1.3, solid_capstyle="round")
        txt = f"error {abs(det['err_mm'] - O['err_mm']):.1f} mm"
    if label:
        ax.text(6, 470, txt, color="white", fontsize=5.8, va="bottom", ha="left",
                bbox=dict(fc="black", ec="none", alpha=0.55, pad=1.2))
    ax.set_xlim(0, 640); ax.set_ylim(480, 0); ax.axis("off")

fig = plt.figure(figsize=(7.16, 2.75))
gs = fig.add_gridspec(2, 5, left=0.0, right=1.0, top=0.9, bottom=0.0, wspace=0.03, hspace=0.04, width_ratios=[1, 0.09, 1, 1, 1])
ax = [[fig.add_subplot(gs[r, c]) for c in (0, 2, 3, 4)] for r in range(2)]
sp = [fig.add_subplot(gs[r, 1]) for r in range(2)]
for a in sp:
    a.axis("off")
show(ax[0][0], rgb, depth=False)
show(ax[1][0], Z["raw"], M["dets"]["raw"], label=True)
for r, suf in ((0, "rgbd"), (1, "free")):
    for c, m in ((1, "3dgs"), (2, "2dgs"), (3, "pgsr")):
        show(ax[r][c], Z[f"{m}_{suf}"], M["dets"][f"{m}_{suf}"], label=True)
heads = ["Input", "3DGS", "2DGS", "PGSR"]
for c, h in enumerate(heads):
    bb = ax[0][c].get_position()
    fig.text(bb.x0 + bb.width / 2, 0.97, h, ha="center", va="top", fontsize=7, fontweight="bold", color=INK)
for r, t in ((0, "With RGB-D supervision"), (1, "With LiDAR + normal")):
    bb = sp[r].get_position()
    fig.text(bb.x0 + bb.width / 2, bb.y0 + bb.height / 2, t, rotation=90, ha="center", va="center", fontsize=6, color=INK)
fig.savefig(HERE / f"fig_qualitative{SUFFIX}.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(HERE / f"fig_qualitative{SUFFIX}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
print("saved")
