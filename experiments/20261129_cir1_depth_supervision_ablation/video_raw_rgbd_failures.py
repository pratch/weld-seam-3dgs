"""Diagnostic video: gated seam detection on raw RGB-D depth vs the pseudo GT, with per-frame status and a failure timeline.
Fail = in view, GT reliable, and (no detection or |detected - GT| > 5 mm).  -> videos/cir1_raw_rgbd_detection_failures.mp4
Run: python video_raw_rgbd_failures.py  (uses results/raw_v4_per_frame.json, no re-detection)"""
import json, subprocess
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; DATA = METH / "data/cir1_fused"
VE = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json"))
raw = json.load(open(HERE / "results/raw_v4_per_frame.json"))
bad = set(json.load(open(HERE / "results/oracle_unreliable_frames.json"))["frames"])
frames = json.load(open(VE / "scene_data.json"))["frames"]; n = len(frames)
sc = 1e-4 * float((METH / "depth_scale.txt").read_text().strip())
OK, FAIL, NA = (80, 200, 40), (60, 60, 255), (160, 160, 160)
status = []
for i in range(n):
    o = audit[i]["oracle"]
    if not o["in_fov"]: status.append(("OUT OF VIEW", NA, None)); continue
    if i in bad: status.append(("GT UNRELIABLE (excluded)", (0, 165, 255), None)); continue
    if raw[i] is None: status.append(("FAIL: NO DETECTION", FAIL, None)); continue
    d = raw[i]["err_mm"] - o["err_mm"]
    status.append((f"FAIL: {d:+.1f} mm off GT", FAIL, d) if abs(d) > 5 else (f"OK: {d:+.1f} mm", OK, d))
nf = sum(s[0].startswith("FAIL") for s in status); print("fails", nf, "scored", sum(not s[0].startswith(("OUT", "GT")) for s in status))
out = HERE / "videos/cir1_raw_rgbd_detection_failures.mp4"
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x552", "-r", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)], stdin=subprocess.PIPE)
# timeline strip (1280 x 24)
tl = np.full((24, 1280, 3), (30, 22, 18), np.uint8)
for i, s in enumerate(status):
    x0, x1 = int(i / n * 1280), max(int((i + 1) / n * 1280), int(i / n * 1280) + 1)
    tl[:, x0:x1] = s[1] if s[0].startswith(("FAIL", "OK")) else (60, 60, 60)
F = cv2.FONT_HERSHEY_SIMPLEX
for i, f in enumerate(frames):
    stem = Path(f["file_name"]).stem
    rgb = cv2.resize(cv2.imread(str(VE / "gt_images" / f"{stem}.png")), (640, 480))
    u16 = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED); dm = u16.astype(np.float32) * sc * 1000
    dep = cv2.applyColorMap(np.clip((dm - 55) / 40 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); dep[u16 == 0] = (24, 16, 12)
    o = audit[i]["oracle"]; txt, col, d = status[i]; tiles = []
    for im in (rgb, dep):
        im = im.copy()
        cv2.line(im, (int(o["u_top"]), 0), (int(o["u_bot"]), 476), (255, 90, 120), 2, cv2.LINE_AA)
        if raw[i] is not None: cv2.line(im, tuple(int(x) for x in raw[i]["p1"]), tuple(int(x) for x in raw[i]["p2"]), (80, 200, 40), 2, cv2.LINE_AA)
        if txt.startswith("FAIL"): cv2.rectangle(im, (0, 0), (639, 479), FAIL, 6)
        tiles.append(im)
    bar = np.full((48, 1280, 3), (30, 22, 18), np.uint8)
    cv2.putText(bar, f"frame {i}/{n-1}", (10, 31), F, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(bar, txt, (250, 31), F, 0.75, col, 2, cv2.LINE_AA)
    cv2.putText(bar, "purple = pseudo GT", (860, 20), F, 0.45, (255, 120, 150), 1, cv2.LINE_AA)
    cv2.putText(bar, "green = raw RGB-D detection (gated)", (860, 40), F, 0.45, (80, 200, 40), 1, cv2.LINE_AA)
    t = tl.copy(); x = int(i / n * 1280); cv2.rectangle(t, (x - 1, 0), (x + 2, 23), (255, 255, 255), -1)
    cv2.putText(t, f"red = fail ({nf})", (6, 17), F, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    ff.stdin.write(np.vstack([bar, np.hstack(tiles), t]).tobytes())
ff.stdin.close(); ff.wait(); print(out, out.stat().st_size // 1e6, "MB")
