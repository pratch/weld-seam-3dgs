"""Figure: weld seam detection where raw D405 depth is missing (held-out view of cir1).

Layout (1x4 strip, cropped to the seam region): RGB | RGB-D depth | 2DGS rendered depth (clean) | seam detected on 2DGS depth (drawn on RGB).
Held-out views only (every 16th sorted frame, never trained on).
Frame idx 208 is the only held-out frame where the paper detector finds nothing on raw D405 depth
but finds the true seam (<= 5 mm vs the 3D weld-plane oracle) on 2DGS-MCMC rendered depth.
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json"))
seams = json.load(open(V / "method_seams.json"))["2dgs_mcmc"]

ROWS = [208]  # held-out only; add 976 for a second held-out example (D405 detection 24 mm off)
assert all(audit[i]["is_val"] for i in ROWS), "figure must use held-out views only"


DATA = ROOT / "experiments/20261125_cir1_fusedpose_methods/data/cir1_fused"
DEPTH_SCALE = float((ROOT / "experiments/20261125_cir1_fusedpose_methods/depth_scale.txt").read_text())
D_MIN_MM, D_MAX_MM = 63.0, 87.0  # slightly narrowed from the viewer 55-95 mm; keeps the original look, seam more visible


def colorize(d_mm):
    valid = np.isfinite(d_mm) & (d_mm > 5.0)
    norm = np.clip((np.nan_to_num(d_mm, nan=0.0) - D_MIN_MM) / (D_MAX_MM - D_MIN_MM), 0.0, 1.0)
    bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~valid] = np.array([24, 16, 12], dtype=np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


titles = ["RGB", "RGB-D\nDepth", "2DGS rendered\ndepth", "Detected seam\n(2DGS)"]
assert len(ROWS) == 1  # compact single-column strip: 4 panels in one row, cropped around the seam
fig, axes2 = plt.subplots(1, 4, figsize=(3.5, 1.12))
axes = axes2.reshape(1, 4)
CROP_X, CROP_Y = (0, 320), (380, 100)  # (x0, x1), (y1, y0) in the 640x480 frame
for r, idx in enumerate(ROWS):
    a = audit[idx]
    stem = a["file_name"].rsplit(".", 1)[0]
    rgb = load(V / "gt_images" / (stem + ".png"))
    # float depth in mm, both panels recolored with the SAME range (D_MIN_MM..D_MAX_MM) so the seam is visible
    raw = cv2.imread(str(DATA / "depth" / a["file_name"]), cv2.IMREAD_UNCHANGED).astype(np.float32)
    d405 = colorize(raw * 1e-4 * DEPTH_SCALE * 1000.0)
    rend = colorize(np.load(HERE / f"rendered_depth_{idx}.npy"))  # python render_depth_frame.py <idx>
    for c, img in enumerate([rgb, d405, rend, rgb]):
        ax = axes[r, c]
        ax.imshow(img)
        ax.set_xlim(*CROP_X); ax.set_ylim(*CROP_Y)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(titles[c], fontsize=5.2, pad=1.5, linespacing=1.0)
    # detection from the 2DGS rendered depth, drawn on the RGB image
    s = seams[idx]
    p1, p2 = np.array(s["p1"]), np.array(s["p2"])
    d = p2 - p1
    ys = np.array([0.0, 479.0])
    xs = p1[0] + (ys - p1[1]) * d[0] / d[1]
    hw = s["w_px"] / 2.0
    axes[r, 3].fill_betweenx(ys, xs - hw, xs + hw, color="#ff00ff", alpha=0.25, lw=0)
    axes[r, 3].plot(xs, ys, color="#ff00ff", lw=1.2)
    print(idx, stem, "is_val", a["is_val"], "delta_vs_oracle_mm", round(s["err_mm"] - a["oracle"]["err_mm"], 2), "n", s["n"])

fig.subplots_adjust(left=0.005, right=0.995, top=0.80, bottom=0.01, wspace=0.04, hspace=0.0)
fig.savefig(HERE / "rendered_depth_fill.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(HERE / "rendered_depth_fill.png", dpi=200, bbox_inches="tight", pad_inches=0.01)
