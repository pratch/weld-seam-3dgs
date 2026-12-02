"""Fusion: 2D ridge line (smooth) guided by our PGSR+LiDAR+normal detection (knows depth).
  * ours and ridge agree (offset within TOL mm)      -> output the ridge line (smooth, no flicker from ours)
  * they disagree (ridge likely on a non-weld line)  -> re-run the ridge search restricted to a +/-BAND px window around OUR line
  * ours has no detection                            -> unconstrained ridge, or (TRACK) ridge in a +/-TBAND px window around the previous fused line
The pseudo GT is used only for scoring. Grid is small and fully reported (settings were not selected for the table; default = TOL 5, BAND 20, no tracking).
Run: OMP_NUM_THREADS=2 python fuse_ridge_with_ours.py -> results/fusion_grid.json, results/fusion_grid.md"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
import json, itertools
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
ABL = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"; VA = ABL / "results/video_assets"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json"))
bad = set(json.load(open(ABL / "results/oracle_unreliable_frames.json"))["frames"])
sj = json.load(open(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/scene_data.json")); intr, frames = sj["intrinsics"], sj["frames"]; N = len(frames)
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; DATA = METH / "data/cir1_fused"; ds = float((METH / "depth_scale.txt").read_text())
mask = cv2.imread(str(DATA / "mask_robot_undistorted.png"), 0) > 128
ours = json.load(open(VA / "pgsr_lidar_simple_yoso/seams_v4.json")); ridge = json.load(open(VA / "ridge2d_per_frame.json"))
sc = [i for i in range(N) if audit[i]["oracle"]["in_fov"] and i not in bad]; scs = set(sc); gt = lambda i: audit[i]["oracle"]["err_mm"]
# z_nom as in baseline_2d_hough.py
zw = []
for f in frames:
    d = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED).astype(np.float32) * 1e-4 * ds
    v = d[mask & (d > 0.05) & (d < 0.11)]; zw.append(float(np.median(v)) if v.size > 500 else np.nan)
z_nom = float(np.nanmedian(zw)); mm = lambda ut, ub: (0.5 * (ut + ub) - intr["cx"]) / intr["fx"] * z_nom * 1000.0 / ds
# ridge strength at the 120 sampled rows (cached): sigma 14, as the baseline
ys = np.linspace(0, 479, 120).astype(int); cache = VA / "ridge_rows_sigma14.npy"
if cache.exists(): RR = np.load(cache)
else:
    er = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0; RR = np.zeros((N, 120, 640), np.float16)
    for i, f in enumerate(frames):
        g = cv2.imread(str(DATA / "images" / f["file_name"]), 0).astype(np.float32) / 255.0; b = cv2.GaussianBlur(g, (0, 0), 14)
        ixx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3); iyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3); ixy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
        tr, de = ixx + iyy, np.sqrt(((ixx - iyy) / 2) ** 2 + ixy ** 2)
        r = 196 * np.maximum(np.abs(tr / 2 + de), np.abs(tr / 2 - de)); r[~er] = 0; r = r / (np.percentile(r[er], 99) + 1e-6); RR[i] = r[ys].astype(np.float16)
    np.save(cache, RR)
def line_at(p, y):  # x of a detection's line at row y (extrapolated)
    (x1, y1), (x2, y2) = p["p1"], p["p2"]
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1) if abs(y2 - y1) > 1 else 0.5 * (x1 + x2)
def constrained(i, xt, xb, w):
    uts = np.arange(int(round(xt)) - w, int(round(xt)) + w + 1, 2); ubs = np.arange(int(round(xb)) - w, int(round(xb)) + w + 1, 2)
    U = np.clip((uts[:, None, None] + (ubs[None, :, None] - uts[:, None, None]) * ys[None, None, :] / 479.0).astype(int), 0, 639)
    s = RR[i].astype(np.float32)[np.arange(120)[None, None, :], U].mean(2); a, b = np.unravel_index(int(np.argmax(s)), s.shape)
    return int(uts[a]), int(ubs[b])
def mk(ut, ub): return {"err_mm": mm(ut, ub), "p1": [ut, 0], "p2": [ub, 479]}
def fuse(tol, band, track, tband=30):
    out, nconst = [], 0
    for i in range(N):
        r, o = ridge[i], ours[i]
        if o is not None:
            if abs(r["err_mm"] - o["err_mm"]) <= tol: out.append(r)
            else: out.append(mk(*constrained(i, line_at(o, 0), line_at(o, 479), band))); nconst += 1
        elif track and out and out[-1] is not None: out.append(mk(*constrained(i, line_at(out[-1], 0), line_at(out[-1], 479), tband)))
        else: out.append(r)
    return out, nconst
ang = lambda q: np.degrees(np.arctan2(q["p2"][0] - q["p1"][0], q["p2"][1] - q["p1"][1])) % 180
def adiff(a, b): d = abs(a - b) % 180; return min(d, 180 - d)
def metrics(d):
    e = [abs(d[i]["err_mm"] - gt(i)) for i in sc if d[i] is not None]; pairs = [i for i in sc if i + 1 in scs and d[i] is not None and d[i + 1] is not None]
    dl = [abs((d[i + 1]["err_mm"] - gt(i + 1)) - (d[i]["err_mm"] - gt(i))) for i in pairs]; aj = [adiff(ang(d[i]), ang(d[i + 1])) for i in pairs]
    return dict(recall=round(100 * sum(d[i] is not None and abs(d[i]["err_mm"] - gt(i)) <= 5 for i in sc) / len(sc), 1), med=round(float(np.median(e)), 2), p95=round(float(np.percentile(e, 95)), 2),
                detected=round(100 * len(e) / len(sc), 1), jumps_gt5=round(100 * np.mean([x > 5 for x in dl]), 1), ang_med=round(float(np.median(aj)), 2), ang_p90=round(float(np.percentile(aj, 90)), 2))
rows = {"2D ridge alone": (metrics(ridge), 0), "Ours alone": (metrics(ours), 0)}
for tol, band, track in itertools.product((3, 5, 8), (10, 20, 40), (False, True)):
    d, n = fuse(tol, band, track); rows[f"fused tol={tol}mm band={band}px track={'on' if track else 'off'}"] = (metrics(d), n)
    if (tol, band, track) == (5, 20, False): json.dump(d, open(VA / "fused_ridge_ours_per_frame.json", "w"))
    if (tol, band, track) == (5, 20, True): json.dump(d, open(VA / "fused_ridge_ours_track_per_frame.json", "w"))
json.dump({k: dict(v[0], n_constrained=v[1]) for k, v in rows.items()}, open(HERE / "results/fusion_grid.json", "w"), indent=1)
L = ["| Variant | Recall % | Med mm | P95 mm | Detected % | frames re-guided by ours | jumps >5 mm % | angle jitter med / p90 deg |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
for k, (m, n) in rows.items(): L.append(f"| {k} | {m['recall']} | {m['med']} | {m['p95']} | {m['detected']} | {n} | {m['jumps_gt5']} | {m['ang_med']} / {m['ang_p90']} |")
open(HERE / "results/fusion_grid.md", "w").write("\n".join(L)); print("\n".join(L))

# ---- edge-gated fusion: trust ridge in the middle of the image, follow ours when OUR seam is near the image edge (u_mid >= U_HI or <= U_LO) ----
def gated(u_hi, u_lo, band):
    out = []
    for i in range(N):
        o = ours[i]
        if o is not None and (0.5 * (line_at(o, 0) + line_at(o, 479)) >= u_hi or 0.5 * (line_at(o, 0) + line_at(o, 479)) <= u_lo): out.append(mk(*constrained(i, line_at(o, 0), line_at(o, 479), band)))
        else: out.append(ridge[i])
    return out
G = {}
for u_hi, u_lo, band in itertools.product((480, 520, 560), (-1, 110), (10, 20)):
    d = gated(u_hi, u_lo, band); G[f"edge-gated u>={u_hi}" + (f" or u<={u_lo}" if u_lo > 0 else "") + f" band={band}px"] = metrics(d)
    if (u_hi, u_lo, band) == (520, -1, 10): json.dump(d, open(VA / "fused_edge_gated_per_frame.json", "w"))
L2 = ["", "| Edge-gated variant (ridge in the middle, ours-guided ridge at the edge) | Recall % | Med mm | P95 mm | jumps >5 mm % | angle jitter med / p90 deg |", "|---|---:|---:|---:|---:|---:|"]
for k, m in G.items(): L2.append(f"| {k} | {m['recall']} | {m['med']} | {m['p95']} | {m['jumps_gt5']} | {m['ang_med']} / {m['ang_p90']} |")
open(HERE / "results/fusion_grid.md", "a").write("\n".join(L2)); print("\n".join(L2))
