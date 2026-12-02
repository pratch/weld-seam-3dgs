"""1) per-frame gated detection on raw RGB-D (saved: results/raw_v4_per_frame.json)
2) flag stretches where the pseudo GT disagrees with a confident raw detection (n>=40, |diff|>5 mm) over >=4 near-consecutive frames
   -> results/oracle_unreliable_frames.json
3) video of the pseudo-GT line over all frames: videos/cir1_pseudo_gt_all_frames.mp4
Run: OMP_NUM_THREADS=4 python audit_oracle_and_video.py"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
import json, sys, subprocess
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAX = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"; METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; DATA = METH / "data/cir1_fused"
sys.path.insert(0, str(TAX))
from analyze_failures import ConfigurableSeamDetector
src = (HERE / "evaluate_ablation_matrix.py").read_text(); ns = {}
exec(src[src.index("def apply_v4_temporal_gate"):src.index("def score_seams_vs_oracle")], {"np": np}, ns); gate = ns["apply_v4_temporal_gate"]
audit = json.loads((TAX / "per_frame_audit.json").read_text())
VE = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
scene = json.loads((VE / "scene_data.json").read_text()); intr, frames = scene["intrinsics"], scene["frames"]
ds = float((METH / "depth_scale.txt").read_text().strip()); sc, zf = 1e-4 * ds, 10.0 / ds
mask = cv2.imread(str(DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
det = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480, z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20)
raw, depth_cache = [], {}
for f in frames:
    u16 = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED); d = u16.astype(np.float32) * sc
    z = np.where(mask & (u16 > 0) & (d > 0.0555) & (d < 0.0945), d * zf, np.nan)
    r, _ = det.detect_with_diag(z)
    raw.append({"err_mm": r["err_mm"], "n": r["n"], "p1": r["p1"], "p2": r["p2"]} if r else None)
raw = gate(raw, [f["timestamp"] for f in frames])
json.dump(raw, open(HERE / "results/raw_v4_per_frame.json", "w"))
n = len(frames)
dis = [i for i in range(n) if audit[i]["oracle"]["in_fov"] and raw[i] is not None and raw[i]["n"] >= 40 and abs(raw[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) > 5]
runs, cur = [], []
for i in dis:
    if cur and i - cur[-1] > 3: runs.append(cur); cur = []
    cur.append(i)
if cur: runs.append(cur)
flag_runs = [(r[0], r[-1]) for r in runs if len(r) >= 4]
flagged = sorted({i for a, b in flag_runs for i in range(a, b + 1)})
json.dump({"runs": flag_runs, "frames": flagged, "rule": "pseudo GT vs confident raw detection (n>=40) differ by >5 mm on >=4 near-consecutive frames"}, open(HERE / "results/oracle_unreliable_frames.json", "w"))
print("flagged runs", flag_runs, "frames", len(flagged))
# ---- video ----
(HERE / "videos").mkdir(exist_ok=True)
out = HERE / "videos/cir1_pseudo_gt_all_frames.mp4"
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x528", "-r", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)], stdin=subprocess.PIPE)
fl = set(flagged)
for i, f in enumerate(frames):
    stem = Path(f["file_name"]).stem
    rgb = cv2.imread(str(VE / "gt_images" / f"{stem}.png")); rgb = cv2.resize(rgb, (640, 480))
    u16 = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED); dm = u16.astype(np.float32) * sc * 1000
    dep = cv2.applyColorMap(np.clip((dm - 55) / 40 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); dep[u16 == 0] = (24, 16, 12)
    o = audit[i]["oracle"]
    tiles = []
    for im in (rgb, dep):
        im = im.copy()
        cv2.line(im, (int(o["u_top"]), 0), (int(o["u_bot"]), 476), (255, 90, 120), 2, cv2.LINE_AA)  # pseudo GT (purple-ish, BGR)
        if raw[i] is not None:
            cv2.line(im, tuple(int(x) for x in raw[i]["p1"]), tuple(int(x) for x in raw[i]["p2"]), (80, 200, 40), 2, cv2.LINE_AA)
        tiles.append(im)
    bar = np.full((48, 1280, 3), (30, 22, 18), np.uint8)
    t = f"frame {i:4d}/{n-1}  GT {o['err_mm']:+.1f} mm" + ("" if o["in_fov"] else " (out of view)")
    t += f"   raw RGB-D: {raw[i]['err_mm']:+.1f} mm (n={raw[i]['n']})" if raw[i] else "   raw RGB-D: none"
    cv2.putText(bar, t, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
    if i in fl:
        cv2.putText(bar, "GT UNRELIABLE", (1030, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, "purple=pseudo GT", (800, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 150), 1, cv2.LINE_AA)
    cv2.putText(bar, "green=raw RGB-D detection", (800, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 200, 40), 1, cv2.LINE_AA)
    ff.stdin.write(np.vstack([bar, np.hstack(tiles)]).tobytes())
ff.stdin.close(); ff.wait(); print("video", out, out.stat().st_size // 1e6, "MB")
