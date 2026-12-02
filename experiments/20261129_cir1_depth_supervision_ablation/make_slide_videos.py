"""Slide videos (-> report/presentation/):
  1. hero2_method_pipeline.mp4      inputs (RGB, LiDAR depth, RGB-D, YOSO normal) -> ours (PGSR + LiDAR + normal prior): render, depth, detected seam vs pseudo GT
  2. hero2_seam_method_comparison.mp4  detected seam, same frames: RGB-D depth (IROS pipeline) | 2D ridge detector | PGSR + RGB-D sup | ours
Fail = in view, pseudo GT reliable, and (no detection or |err - GT| > 5 mm), as in the paper tables.
Needs: export_video_assets.py (rendered depth + seams with endpoints), yoso_heldout_frames.py.  Run: OMP_NUM_THREADS=2 python make_slide_videos.py [main|compare|both]"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "2"
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
cv2.setNumThreads(2)
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; DATA = METH / "data/cir1_fused"
VE = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"; OUT = ROOT / "report/presentation"
RES = HERE / "results"; VA = RES / "video_assets"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json"))
bad = set(json.load(open(RES / "oracle_unreliable_frames.json"))["frames"])
sj = json.load(open(VE / "scene_data.json")); frames, intr = sj["frames"], sj["intrinsics"]; N = len(frames)
ds = float((METH / "depth_scale.txt").read_text().strip())
mask = cv2.imread(str(DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
stems = [Path(f["file_name"]).stem for f in frames]
test = set(json.load(open(DATA / "split.json"))["test"])
OKC, FAILC, NAC, WARN = (80, 200, 40), (60, 60, 255), (160, 160, 160), (0, 165, 255)
GTC, DETC = (255, 90, 120), (80, 200, 40)
F = cv2.FONT_HERSHEY_SIMPLEX
raw = json.load(open(RES / "raw_v4_per_frame.json"))
ours = json.load(open(VA / "pgsr_lidar_simple_yoso/seams_v4.json")); rgbd_sup = json.load(open(VA / "pgsr_official_d405_l20/seams_v4.json"))

def status(i, det):
    o = audit[i]["oracle"]
    if not o["in_fov"]: return "not in view", NAC, None
    if i in bad: return "GT unreliable (not scored)", WARN, None
    if det is None: return "FAIL: no detection", FAILC, None
    d = det["err_mm"] - o["err_mm"]
    return (f"FAIL: {d:+.1f} mm", FAILC, d) if abs(d) > 5 else (f"OK: {d:+.1f} mm", OKC, d)
def recall(dets):
    sc = [i for i in range(N) if audit[i]["oracle"]["in_fov"] and i not in bad]
    return 100 * sum(status(i, dets[i])[2] is not None and abs(status(i, dets[i])[2]) <= 5 for i in sc) / len(sc)

# ---- 2D ridge baseline (rgb variant, sigma 14, band 120; same as baseline_2d_hough.py), cached
def ridge_dets():
    cache = VA / "ridge2d_per_frame.json"
    if cache.exists(): return json.load(open(cache))
    zw = []
    for f in frames:
        d = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED).astype(np.float32) * 1e-4 * ds
        v = d[mask & (d > 0.05) & (d < 0.11)]; zw.append(float(np.median(v)) if v.size > 500 else np.nan)
    z_nom = float(np.nanmedian(zw)); er = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ys = np.linspace(0, 479, 120).astype(int); uts = np.arange(0, 640, 4); dus = np.arange(-120, 121, 8)
    U = np.clip((uts[:, None, None] + dus[None, :, None] * ys[None, None, :] / 479.0).astype(int), 0, 639)
    outs = []
    for i, f in enumerate(frames):
        g = cv2.imread(str(DATA / "images" / f["file_name"]), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        b = cv2.GaussianBlur(g, (0, 0), 14)
        ixx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3); iyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3); ixy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
        tr, de = ixx + iyy, np.sqrt(((ixx - iyy) / 2) ** 2 + ixy ** 2)
        r = 14 * 14 * np.maximum(np.abs(tr / 2 + de), np.abs(tr / 2 - de)); r[~er] = 0; r = r / (np.percentile(r[er], 99) + 1e-6)
        sc = r[ys[None, None, :], U].mean(2); a, k = np.unravel_index(int(np.argmax(sc)), sc.shape)
        ut, ub = int(uts[a]), int(uts[a] + dus[k]); um = 0.5 * (ut + ub)
        outs.append({"err_mm": (um - intr["cx"]) / intr["fx"] * z_nom * 1000.0 / ds, "p1": [ut, 0], "p2": [ub, 479]})
    json.dump(outs, open(cache, "w")); return outs

def put(im, txt, org, scale, col, th=1, bg=None):
    if bg is not None:
        (w, h), b = cv2.getTextSize(txt, F, scale, th); cv2.rectangle(im, (org[0] - 4, org[1] - h - 4), (org[0] + w + 4, org[1] + b), bg, -1)
    cv2.putText(im, txt, org, F, scale, col, th, cv2.LINE_AA)
def line(im, p, col, th=3):
    cv2.line(im, tuple(int(x) for x in p["p1"]), tuple(int(x) for x in p["p2"]), col, th, cv2.LINE_AA)
def band(im, p, col, w_px=None):
    pass
def depth_img(mm):
    im = cv2.applyColorMap(np.clip((mm - 55) / 40 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); im[~(mm > 5)] = (24, 16, 12); return im
def gt_rgb(i): return cv2.resize(cv2.imread(str(VE / "gt_images" / f"{stems[i]}.png")), (640, 480))
def seam_overlay(im, i, det, gt=True):
    im = im.copy(); o = audit[i]["oracle"]
    if gt and o["in_fov"]: cv2.line(im, (int(o["u_top"]), 0), (int(o["u_bot"]), 476), GTC, 3, cv2.LINE_AA)
    if det is not None: line(im, det, DETC)
    return im
def enc(path, w, h):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
def timeline(sts, i, w, h=16, label=None):
    t = np.full((h, w, 3), (30, 22, 18), np.uint8)
    for k, s in enumerate(sts):
        x0 = int(k / N * w); x1 = max(int((k + 1) / N * w), x0 + 1); t[:, x0:x1] = s[1] if s[0].startswith(("FAIL", "OK")) else (60, 60, 60)
    x = int(i / N * w); cv2.rectangle(t, (x - 1, 0), (x + 2, h - 1), (255, 255, 255), -1)
    if label: put(t, label, (6, h - 4), 0.4, (255, 255, 255))
    return t

def tile(im, chip, w=480, h=360):
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA); put(im, chip, (8, 22), 0.55, (255, 255, 255), 1, (0, 0, 0)); return im

def main_video():
    st = [status(i, ours[i]) for i in range(N)]; sr = [status(i, raw[i]) for i in range(N)]; rec = recall(ours)
    out = OUT / "hero2_method_pipeline.mp4"; ff = enc(out, 1920, 784)
    for i in range(N):
        s = stems[i]; rgb = gt_rgb(i)
        ld = cv2.imread(str(DATA.parent.parent.parent / "20261129_cir1_depth_supervision_ablation/data/cir1_lidar/depth" / f"{s}.png"), cv2.IMREAD_UNCHANGED)
        lid = np.full((480, 640, 3), (24, 16, 12), np.uint8)
        if ld is not None:
            vv, uu = np.where(ld > 50)
            cols = depth_img(ld[vv, uu].astype(np.float32) * 0.1)[:, 0] if False else None
            mm = ld.astype(np.float32) * 0.1
            for v, u in zip(vv, uu): cv2.circle(lid, (int(u), int(v)), 3, tuple(int(c) for c in depth_img(np.array([[mm[v, u]]], np.float32))[0, 0]), -1)
        d405 = cv2.imread(str(DATA / "depth" / frames[i]["file_name"]), cv2.IMREAD_UNCHANGED).astype(np.float32) * 1e-4 * ds * 1000
        dd = depth_img(d405); dd = (0.45 * dd + 0.55 * 255).astype(np.uint8)
        npath = VA / "yoso_heldout" / f"{s}.png"
        if s in test and npath.exists(): nrm = cv2.cvtColor(cv2.imread(str(npath)), cv2.COLOR_RGB2BGR)
        else: nrm = 255 - cv2.imread(str(RES.parent / "data/cir1_lidar_x10/normals_yoso" / f"{s}.png"))
        nrm = cv2.resize(nrm, (640, 480)) if nrm.shape[:2] != (480, 640) else nrm
        rr = cv2.resize(cv2.imread(str(RES / "full_renders/pgsr_lidar_simple_yoso" / f"{s}.jpg")), (640, 480))
        dp = depth_img(cv2.imread(str(VA / "pgsr_lidar_simple_yoso/depth" / f"{s}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 100.0)
        dp_s = seam_overlay(dp, i, ours[i], gt=False)
        both = seam_overlay(rgb, i, ours[i])
        if st[i][0].startswith("FAIL"): cv2.rectangle(both, (0, 0), (639, 479), FAILC, 8)
        row1 = np.hstack([tile(rgb, "Input: RGB"), tile(lid, "Input: LiDAR depth (sparse)"), tile(dd, "RGB-D depth (not used by ours)"), tile(nrm, "Input: YOSO normal prior")])
        info = np.full((360, 480, 3), (30, 22, 18), np.uint8)
        put(info, "Ours: PGSR + LiDAR + normal prior", (12, 34), 0.6, (240, 240, 240), 1)
        put(info, st[i][0], (12, 90), 0.95, st[i][1], 2)
        put(info, "RGB-D camera (IROS pipeline):", (12, 140), 0.5, (200, 200, 200)); put(info, sr[i][0], (12, 168), 0.65, sr[i][1], 2)
        put(info, "purple = pseudo ground truth", (12, 235), 0.5, GTC); put(info, "green = detected seam (ours)", (12, 260), 0.5, DETC)
        put(info, f"seam recall (5 mm): {rec:.1f}%", (12, 310), 0.55, (240, 240, 240))
        if s in test: put(info, "held-out view (not trained on)", (12, 340), 0.5, WARN)
        row2 = np.hstack([tile(rr, "Ours: rendered RGB"), tile(dp_s, "Ours: rendered depth + seam"), tile(both, "Ours: detected seam on RGB"), info])
        bar = np.full((40, 1920, 3), (30, 22, 18), np.uint8); put(bar, f"frame {i}/{N-1}", (10, 28), 0.7, (240, 240, 240), 2)
        put(bar, "HERO 2.1 circumferential weld seam | depth supervision from sparse LiDAR + monocular normals, no RGB-D", (260, 28), 0.6, (200, 200, 200))
        ff.stdin.write(np.vstack([bar, row1, row2, timeline(st, i, 1920, 24, "ours: green = within 5 mm, red = fail")]).tobytes())
    ff.stdin.close(); ff.wait(); print(out, out.stat().st_size // 10**6, "MB", f"recall {rec:.1f}")

def compare_video():
    ridge = ridge_dets()
    M = [("RGB-D depth (IROS pipeline)", raw), ("2D ridge detector (RGB only)", ridge), ("PGSR + RGB-D supervision", rgbd_sup), ("Ours: PGSR + LiDAR + normal", ours)]
    sts = [[status(i, d[i]) for i in range(N)] for _, d in M]; recs = [recall(d) for _, d in M]; print("recalls", [round(r, 1) for r in recs])
    out = OUT / "hero2_seam_method_comparison.mp4"; ff = enc(out, 1280, 1080)
    for i in range(N):
        rgb = gt_rgb(i); tiles = []
        for k, (name, d) in enumerate(M):
            im = seam_overlay(rgb, i, d[i]); s = sts[k][i]
            if s[0].startswith("FAIL"): cv2.rectangle(im, (0, 0), (639, 479), FAILC, 8)
            put(im, f"{name}  |  recall {recs[k]:.1f}%", (8, 26), 0.62, (255, 255, 255), 1, (0, 0, 0)); put(im, s[0], (8, 466), 0.7, s[1], 2, (0, 0, 0)); tiles.append(im)
        bar = np.full((48, 1280, 3), (30, 22, 18), np.uint8); put(bar, f"frame {i}/{N-1}", (10, 32), 0.7, (240, 240, 240), 2)
        put(bar, "purple = pseudo ground truth", (850, 20), 0.45, GTC); put(bar, "green = detected seam", (850, 40), 0.45, DETC)
        tl = np.vstack([timeline(sts[k], i, 1280, 16, M[k][0]) for k in range(4)])
        ff.stdin.write(np.vstack([bar, np.hstack(tiles[:2]), np.hstack(tiles[2:]), tl, np.full((8, 1280, 3), (30, 22, 18), np.uint8)]).tobytes())
    ff.stdin.close(); ff.wait(); print(out, out.stat().st_size // 10**6, "MB")

def fusion_video():
    """4x2 comparison of the solutions tried for an RGB-D-free seam line (see experiments/20261202_seam_stability_and_hybrid_ridge). 7 panels + legend."""
    ridge = ridge_dets(); fb = [ours[i] if ours[i] is not None else ridge[i] for i in range(N)]
    fused = json.load(open(VA / "fused_ridge_ours_per_frame.json")); gated = json.load(open(VA / "fused_edge_gated_per_frame.json")); tguard = json.load(open(VA / "fused_temporal_guard_per_frame.json"))
    M = [("RGB-D depth (IROS, reference)", raw), ("2D ridge alone", ridge), ("Ours alone", ours), ("Ours + ridge if no detection", fb),
         ("Ridge guided by ours if disagree", fused), ("Ridge, ours-guided at edge", gated), ("Edge-guided + temporal guard", tguard)]
    sts = [[status(i, d[i]) for i in range(N)] for _, d in M]; recs = [recall(d) for _, d in M]; print("recalls", [round(r, 1) for r in recs])
    out = OUT / "hero2_seam_fusion_comparison.mp4"; ff = enc(out, 1920, 818)
    for i in range(N):
        rgb = gt_rgb(i); tiles = []
        for k, (name, d) in enumerate(M):
            im = seam_overlay(rgb, i, d[i]); s_ = sts[k][i]
            if s_[0].startswith("FAIL"): cv2.rectangle(im, (0, 0), (639, 479), FAILC, 8)
            im = cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA)
            put(im, f"{name} | {recs[k]:.1f}%", (6, 20), 0.48, (255, 255, 255), 1, (0, 0, 0)); put(im, s_[0], (6, 350), 0.6, s_[1], 2, (0, 0, 0)); tiles.append(im)
        leg = np.full((360, 480, 3), (30, 22, 18), np.uint8)
        put(leg, f"frame {i}/{N-1}", (14, 40), 0.8, (240, 240, 240), 2)
        put(leg, "purple = pseudo ground truth", (14, 100), 0.55, GTC); put(leg, "green = detected seam", (14, 130), 0.55, DETC)
        put(leg, "title % = seam recall (within 5 mm)", (14, 175), 0.5, (200, 200, 200)); put(leg, "red border = fail (> 5 mm / none)", (14, 205), 0.5, FAILC)
        put(leg, "timelines below: green ok, red fail", (14, 235), 0.5, (200, 200, 200)); put(leg, "only the 1st panel uses RGB-D", (14, 300), 0.55, (240, 240, 240))
        tiles.append(leg)
        tl = np.vstack([timeline(sts[k], i, 1920, 14, M[k][0]) for k in range(7)])
        ff.stdin.write(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:]), tl]).tobytes())
    ff.stdin.close(); ff.wait(); print(out, out.stat().st_size // 10**6, "MB")

if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "both"
    if w in ("main", "both"): main_video()
    if w in ("compare", "both"): compare_video()
    if w == "fusion": fusion_video()
