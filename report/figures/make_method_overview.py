"""Method overview: training inputs (RGB, sparse LiDAR depth, YOSO normal prior, optional RGB-D depth) -> splat model with its losses -> rendered depth -> seam detection.
Real thumbnails from held-out frame 32 (video frame 83). Run: OMP_NUM_THREADS=2 python make_method_overview.py"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import json
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
EXP = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"; METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"
STEM = "frame_00083_1375591950816"
for _f in (HERE / "fonts").glob("Aptos*.ttf"):
    fm.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Aptos", "Calibri", "Carlito", "DejaVu Sans"], "font.size": 6.5, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
INK, MUTED, C_DET, C_GT = "#222222", "#777777", "#1fa34a", "#6b4eff"
turbo = plt.get_cmap("turbo").copy(); turbo.set_bad("#0c1018")

rgb = cv2.cvtColor(cv2.imread(str(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/gt_images" / f"{STEM}.png")), cv2.COLOR_BGR2RGB)
normal = cv2.cvtColor(cv2.imread(str(EXP / f"results/qualitative/yoso_{STEM}.png")), cv2.COLOR_BGR2RGB)
def depth_rgb(mm):
    img = (turbo(np.clip((mm - 55) / 40, 0, 1))[..., :3] * 255).astype(np.uint8); img[~(mm > 5)] = (12, 16, 24); return img
lid = cv2.imread(str(EXP / "data/cir1_lidar/depth" / f"{STEM}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.1  # 0.1 mm PNG -> mm
lid_img = np.full((480, 640, 3), (12, 16, 24), np.uint8)
vv, uu = np.where(lid > 5)
for v, u in zip(vv, uu):
    c = (turbo(np.clip((lid[v, u] - 55) / 40, 0, 1))[:3] if False else turbo(np.clip((lid[v, u] - 55) / 40, 0, 1))[:3])
    cv2.circle(lid_img, (int(u), int(v)), 3, tuple(int(255 * x) for x in c), -1)
ds = float((METH / "depth_scale.txt").read_text().strip())
d405 = cv2.imread(str(METH / "data/cir1_fused/depth" / f"{STEM}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * 1e-4 * ds * 1000
Z = np.load(EXP / "results/qualitative/frame32.npz"); M = json.load(open(EXP / "results/qualitative/frame32.json"))
ren_depth = depth_rgb(Z["pgsr_free"])
det = M["dets"]["pgsr_free"]
splat = cv2.cvtColor(cv2.imread(str(EXP / "results/qualitative/splat_overview.png")), cv2.COLOR_BGR2RGB)

W, H = 6.45, 1.95
YB = 0.32
fig = plt.figure(figsize=(W, H - YB)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(YB, H); ax.axis("off")
TW, TH = 0.66, 0.495
def thumb(x, y, img, chip, dashed=False, alpha=1.0, overlay=None, tw=TW, th=TH, stack=0):
    for k in range(stack, 0, -1):  # copies behind the front frame -> reads as a video
        ax.imshow(img, extent=(x + 0.035 * k, x + 0.035 * k + tw, y + 0.035 * k, y + 0.035 * k + th), aspect="auto", alpha=alpha, zorder=1.5 - 0.1 * k)
        ax.add_patch(Rectangle((x + 0.035 * k, y + 0.035 * k), tw, th, fc="none", ec=MUTED, lw=0.5, ls="--" if dashed else "-", zorder=1.6 - 0.1 * k))
    ax.imshow(img, extent=(x, x + tw, y, y + th), aspect="auto", alpha=alpha, zorder=2)
    ax.add_patch(Rectangle((x, y), tw, th, fc="none", ec=MUTED, lw=0.7, ls="--" if dashed else "-", zorder=3))
    if overlay: overlay(x, y)
    ax.text(x + 0.03, y + th - 0.03, chip, fontsize=4.8, color="white", va="top", ha="left", fontweight="bold", zorder=4, bbox=dict(fc="black", ec="none", alpha=0.6, pad=1.0))
def arrow(p, q, ls="-", color=MUTED):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=0.9, ls=ls, zorder=5))
def box(x, y, w, h, lines, fs=6.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc="#f1f3f7", ec=INK, lw=0.9, zorder=2))
    ax.text(x + w / 2, y + h / 2, lines, fontsize=fs, color=INK, ha="center", va="center", linespacing=1.4, zorder=3)
cy = 1.15
# inputs: 2 x 2 block
ix, gx, gy = 0.05, 0.13, 0.12
rows_y = [cy + gy / 2, cy - gy / 2 - TH]
ax.text(ix + TW + gx / 2 + 0.035, rows_y[0] + TH + 0.16, "Training inputs", fontsize=6.8, fontweight="bold", color=INK, ha="center", va="bottom")
thumb(ix, rows_y[0], rgb, "RGB", stack=2)
thumb(ix + TW + gx, rows_y[0], lid_img, "LiDAR depth", stack=2)
thumb(ix, rows_y[1], normal, "Normal (YOSO)", stack=2)
thumb(ix + TW + gx, rows_y[1], (0.45*depth_rgb(d405)+0.55*255).astype(np.uint8), "RGB-D (optional)", dashed=True, stack=2)
# model
mx, mw, mh = 2.05, 1.25, 0.62
box(mx, cy - mh / 2, mw, mh, "Gaussian Splatting\n3DGS · 2DGS · PGSR", fs=6.6)
arrow((ix + 2 * TW + gx + 0.11, cy), (mx - 0.03, cy))
ax.text(mx + mw / 2, H - 0.1, "Camera poses (FAST-LIO2 + BA)", fontsize=6, color=INK, ha="center", va="center", bbox=dict(fc="white", ec=MUTED, lw=0.6, boxstyle="round,pad=0.25"))
arrow((mx + mw / 2, H - 0.22), (mx + mw / 2, cy + mh / 2 + 0.02))
ax.text(mx + mw / 2 - 0.04, cy - mh / 2 - 0.17, r"Loss: $\mathcal{L}=\mathcal{L}_{rgb}+\lambda_d\mathcal{L}_{depth}+\lambda_n\mathcal{L}_{normal}+\lambda_r\mathcal{L}_{reg}$", fontsize=6, color=INK, ha="center", va="center")
# branch 1 (top): rendered depth -> seam detection -> detected seam
yu = cy + 0.5
rx = mx + mw + 0.42
thumb(rx, yu - TH / 2, ren_depth, "Rendered depth")
arrow((mx + mw + 0.03, cy + 0.12), (rx - 0.03, yu - 0.05))
ax.text(mx + mw + 0.2, cy + 0.38, "render", fontsize=5, color=MUTED, ha="center", va="bottom")
sx, sw, sh = rx + TW + 0.33, 0.72, 0.4
box(sx, yu - sh / 2, sw, sh, "Seam\ndetection", fs=6.3)
arrow((rx + TW + 0.03, yu), (sx - 0.03, yu))
def seam_overlay(x, y):
    sc = lambda p: (x + p[0] / 640 * TW, y + (1 - p[1] / 480) * TH)
    p1, p2 = np.array(det["p1"], float), np.array(det["p2"], float); dv = p2 - p1; perp = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv) * det["w_px"] * 0.5
    ax.add_patch(Polygon([sc(p1 - perp), sc(p2 - perp), sc(p2 + perp), sc(p1 + perp)], closed=True, fc=C_DET, ec=C_DET, alpha=0.3, lw=0.4, zorder=3.5))
    a, b = sc(p1), sc(p2); ax.plot([a[0], b[0]], [a[1], b[1]], color=C_DET, lw=1.2, zorder=3.6)
ox = sx + sw + 0.33
thumb(ox, yu - TH / 2, rgb, "Detected seam", overlay=seam_overlay)
arrow((sx + sw + 0.03, yu), (ox - 0.03, yu))
# branch 2 (bottom): the whole splat model
yl = cy - 0.42
sw2 = 0.9; sh2 = sw2 * splat.shape[0] / splat.shape[1]
thumb(rx, yl - sh2 / 2, splat, "3D vessel model", tw=sw2, th=sh2)
arrow((mx + mw + 0.03, cy - 0.12), (rx - 0.03, yl + 0.02))
ax.text(rx + sw2 + 0.12, yl, "Visualization,\nvirtual inspection,\nplanning", fontsize=6, color=INK, ha="left", va="center", linespacing=1.4)
fig.savefig(HERE / "fig_method_overview.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(HERE / "fig_method_overview.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
print("saved")
