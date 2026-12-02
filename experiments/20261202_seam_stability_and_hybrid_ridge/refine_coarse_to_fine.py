"""Coarse-to-fine ridge: take the coarse fused line (edge-gated + temporal guard, sigma-14 ridge) and re-search it with a FINER ridge scale (sigma S px) inside a +/-W px window around its two end points, to fix the 5-7 mm mid-image misses (ridge localisation limit of the 14 px blur).
Pseudo GT only for scoring; small grid, fully reported, tuned on this sequence.  Run: OMP_NUM_THREADS=2 python refine_coarse_to_fine.py -> results/coarse_to_fine.md"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
import json, itertools
from pathlib import Path
import cv2, numpy as np
cv2.setNumThreads(2)
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; ABL = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"; VA = ABL / "results/video_assets"
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; DATA = METH / "data/cir1_fused"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json")); bad = set(json.load(open(ABL / "results/oracle_unreliable_frames.json"))["frames"])
sj = json.load(open(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/scene_data.json")); intr, frames = sj["intrinsics"], sj["frames"]; N = len(frames); ds = float((METH / "depth_scale.txt").read_text())
coarse = json.load(open(VA / "fused_temporal_guard_per_frame.json")); ridge = json.load(open(VA / "ridge2d_per_frame.json"))
sc = [i for i in range(N) if audit[i]["oracle"]["in_fov"] and i not in bad]; scs = set(sc); gt = lambda i: audit[i]["oracle"]["err_mm"]
k = next(i for i in range(N) if abs(0.5 * (ridge[i]["p1"][0] + ridge[i]["p2"][0]) - intr["cx"]) > 20)
z_nom = ridge[k]["err_mm"] * ds * intr["fx"] / ((0.5 * (ridge[k]["p1"][0] + ridge[k]["p2"][0]) - intr["cx"]) * 1000)
mm = lambda ut, ub: (0.5 * (ut + ub) - intr["cx"]) / intr["fx"] * z_nom * 1000.0 / ds
mask = cv2.imread(str(DATA / "mask_robot_undistorted.png"), 0) > 128; er = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
ys = np.linspace(0, 479, 120).astype(int)
def rows(sig):
    f = VA / f"ridge_rows_sigma{sig}.npy"
    if f.exists(): return np.load(f)
    RR = np.zeros((N, 120, 640), np.float16)
    for i, fr in enumerate(frames):
        g = cv2.imread(str(DATA / "images" / fr["file_name"]), 0).astype(np.float32) / 255.0; b = cv2.GaussianBlur(g, (0, 0), sig)
        ixx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3); iyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3); ixy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
        tr, de = ixx + iyy, np.sqrt(((ixx - iyy) / 2) ** 2 + ixy ** 2); r = sig * sig * np.maximum(np.abs(tr / 2 + de), np.abs(tr / 2 - de)); r[~er] = 0
        RR[i] = (r / (np.percentile(r[er], 99) + 1e-6))[ys].astype(np.float16)
    np.save(f, RR); return RR
def refine(RR, W):
    out = []
    for i in range(N):
        c = coarse[i]; xt, xb = c["p1"][0], c["p2"][0]
        uts = np.arange(int(round(xt)) - W, int(round(xt)) + W + 1); ubs = np.arange(int(round(xb)) - W, int(round(xb)) + W + 1)
        U = np.clip((uts[:, None, None] + (ubs[None, :, None] - uts[:, None, None]) * ys[None, None, :] / 479.0).astype(int), 0, 639)
        s = RR[i].astype(np.float32)[np.arange(120)[None, None, :], U].mean(2); a, b = np.unravel_index(int(np.argmax(s)), s.shape)
        out.append({"err_mm": mm(uts[a], ubs[b]), "p1": [int(uts[a]), 0], "p2": [int(ubs[b]), 479]})
    return out
ang = lambda q: np.degrees(np.arctan2(q["p2"][0] - q["p1"][0], q["p2"][1] - q["p1"][1])) % 180
def adiff(a, b): d = abs(a - b) % 180; return min(d, 180 - d)
def metrics(d):
    sg = np.array([d[i]["err_mm"] - gt(i) for i in sc]); e = np.abs(sg); pr = [i for i in sc if i + 1 in scs]
    dl = [abs((d[i + 1]["err_mm"] - gt(i + 1)) - (d[i]["err_mm"] - gt(i))) for i in pr]; aj = [adiff(ang(d[i]), ang(d[i + 1])) for i in pr]
    return dict(recall=round(100 * float((e <= 5).mean()), 1), med=round(float(np.median(e)), 2), p95=round(float(np.percentile(e, 95)), 2), bias=round(float(np.median(sg)), 2), near_5_10=int(((e > 5) & (e <= 10)).sum()), gt30=int((e > 30).sum()), jumps=round(100 * float(np.mean([x > 5 for x in dl])), 1), ang_med=round(float(np.median(aj)), 2), ang_p90=round(float(np.percentile(aj, 90)), 2))
res = {"coarse (edge-gated + temporal guard)": metrics(coarse)}
for sig in (4, 6, 8, 10):
    RR = rows(sig)
    for W in (10, 20, 30): res[f"refined sigma={sig}px window=+/-{W}px"] = metrics(refine(RR, W))
    del RR
json.dump(res, open(HERE / "results/coarse_to_fine.json", "w"), indent=1)
L = ["| Variant | Recall % | Med mm | P95 mm | median signed bias mm | frames 5-10 mm off | frames > 30 mm off | jumps > 5 mm % | angle jitter med / p90 deg |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for n, m in res.items(): L.append(f"| {n} | {m['recall']} | {m['med']} | {m['p95']} | {m['bias']} | {m['near_5_10']} | {m['gt30']} | {m['jumps']} | {m['ang_med']} / {m['ang_p90']} |")
open(HERE / "results/coarse_to_fine.md", "w").write("\n".join(L)); print("\n".join(L))
