"""2D baseline: detect the weld seam on the RGB image only (Canny + probabilistic Hough), then convert to the lateral offset in mm and score with the same metric as the depth detectors.
mm conversion: x = (u - cx)/fx * z, z = nominal standoff (median raw depth over the sequence)  [variant 'rgb'],  or the frame's median raw RGB-D wall depth [variant 'rgb+depth'].
Run: OMP_NUM_THREADS=4 python baseline_2d_hough.py -> results/baseline_2d.json, baseline_2d.md"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "4"
import json, itertools
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
TAX = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"; METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; DATA = METH / "data/cir1_fused"
audit = json.loads((TAX / "per_frame_audit.json").read_text())
scene = json.loads((ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/scene_data.json").read_text())
intr, frames = scene["intrinsics"], scene["frames"]
fx, cx = intr["fx"], intr["cx"]
ds = float((METH / "depth_scale.txt").read_text().strip())
mask = cv2.imread(str(DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
bad = set(json.loads((HERE / "results/oracle_unreliable_frames.json").read_text())["frames"])
imgs, zwall = [], []
for f in frames:
    g = cv2.imread(str(DATA / "images" / f["file_name"]), cv2.IMREAD_GRAYSCALE); imgs.append(g)
    u16 = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED); d = u16.astype(np.float32) * 1e-4 * ds
    v = d[mask & (d > 0.05) & (d < 0.11)]; zwall.append(float(np.median(v)) if v.size > 500 else np.nan)
z_nom = float(np.nanmedian(zwall)); print("nominal standoff (scaled m):", round(z_nom, 4))
zwall = [z_nom if np.isnan(z) else z for z in zwall]
er = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
def detect(g, c_lo, c_hi, minlen, maxang):
    b = cv2.GaussianBlur(g, (5, 5), 1.5); e = cv2.Canny(b, c_lo, c_hi); e[~er] = 0
    L = cv2.HoughLinesP(e, 1, np.pi / 180, 40, minLineLength=minlen, maxLineGap=12)
    if L is None: return None
    best, bl = None, 0
    for x1, y1, x2, y2 in L[:, 0]:
        ang = np.degrees(np.arctan2(abs(x2 - x1), abs(y2 - y1)))   # 0 = vertical
        ln = np.hypot(x2 - x1, y2 - y1)
        if ang <= maxang and ln > bl: best, bl = (x1, y1, x2, y2), ln
    return best
def score(errs, excl):
    fov = [i for i, a in enumerate(audit) if a["oracle"]["in_fov"] and (not excl or i not in bad)]
    val = [i for i in fov if audit[i].get("is_val", i % 16 == 0)]
    d = lambda i: abs(errs[i] - audit[i]["oracle"]["err_mm"]) if errs[i] is not None else None
    ok = lambda i: d(i) is not None and d(i) <= 5.0
    e = [d(i) for i in fov if d(i) is not None]
    return dict(recall=round(100 * sum(map(ok, fov)) / len(fov), 1), heldout=round(100 * sum(map(ok, val)) / len(val), 1), detected=round(100 * len(e) / len(fov), 1), med=round(float(np.median(e)), 2) if e else None, p95=round(float(np.percentile(e, 95)), 2) if e else None)
results = {}
grid = [] if os.environ.get('RIDGE_ONLY') else list(itertools.product((10, 20, 40), (40, 80, 120), (40, 70, 100), (25, 45)))
for (lo, hi, ml, ma) in grid:
    errs = {"rgb": [], "rgb+depth": []}
    for i, g in enumerate(imgs):
        r = detect(g, lo, hi, ml, ma)
        if r is None: errs["rgb"].append(None); errs["rgb+depth"].append(None); continue
        um = 0.5 * (r[0] + r[2])           # mean horizontal position of the segment
        for k, z in (("rgb", z_nom), ("rgb+depth", zwall[i])):
            errs[k].append((um - cx) / fx * z * 1000.0 / ds)
    for k in errs: results[f"{k} canny{lo}/{hi} len{ml} ang{ma}"] = {"excl": score(errs[k], True), "all": score(errs[k], False)}
# ---- ridge + Radon (line integral over a Sato ridge map): a stronger 2D baseline ----
def ridge_map(g, sigmas):
    # multi-scale Hessian ridge strength (largest absolute eigenvalue, sigma^2-normalised), bright and dark ridges
    f = g.astype(np.float32) / 255.0; out = np.zeros_like(f)
    for sg in sigmas:
        b = cv2.GaussianBlur(f, (0, 0), sg)
        ixx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3); iyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3); ixy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
        tr, de = ixx + iyy, np.sqrt(((ixx - iyy) / 2) ** 2 + ixy ** 2)
        out = np.maximum(out, sg * sg * np.maximum(np.abs(tr / 2 + de), np.abs(tr / 2 - de)))
    return out
def ridge_detect(g, sig, band):
    r = ridge_map(g, sig)
    r[~er] = 0; r = r / (np.percentile(r[er], 99) + 1e-6)
    ys = np.linspace(0, 479, 120).astype(int)
    best, bs = None, -1
    for ut in range(0, 640, 4):
        for du in range(-band, band + 1, 8):
            u = np.clip((ut + du * ys / 479.0).astype(int), 0, 639)
            sc = r[ys, u].mean()
            if sc > bs: bs, best = sc, (ut, ut + du)
    return best
for sig, band in ([(14, 120), (16, 120), (20, 120), (24, 120), (16, 60), (16, 200)] if os.environ.get('RIDGE_ONLY') else [(2, 120), (3, 120), (4, 120), ((2, 4), 120)]):
    errs = {"rgb": [], "rgb+depth": []}
    for i, g in enumerate(imgs):
        ut, ub = ridge_detect(g, sig if isinstance(sig, tuple) else (sig,), band); um = 0.5 * (ut + ub)
        for k, z in (("rgb", z_nom), ("rgb+depth", zwall[i])): errs[k].append((um - cx) / fx * z * 1000.0 / ds)
    for k in errs: results[f"{k} ridge sigma{sig} band{band}"] = {"excl": score(errs[k], True), "all": score(errs[k], False)}
json.dump(results, open(HERE / ("results/baseline_2d_ridge_more.json" if os.environ.get("RIDGE_ONLY") else "results/baseline_2d.json"), "w"), indent=1)
best = {f"{k} {m}": max((n for n in results if n.startswith(k + " " + m)), key=lambda n: results[n]["excl"]["recall"]) for k in ("rgb", "rgb+depth") for m in (("ridge",) if os.environ.get("RIDGE_ONLY") else ("canny", "ridge"))}
for k, n in best.items(): print(k, n, results[n])
