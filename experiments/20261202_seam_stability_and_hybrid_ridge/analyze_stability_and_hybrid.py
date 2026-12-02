"""Seam-detection temporal stability + hybrid variants, on the cir1 sequence (982 scored in-view frames, pseudo-GT within 5 mm = hit).
Per-frame detections come from 20261129_cir1_depth_supervision_ablation (raw RGB-D, PGSR+RGB-D, ours = PGSR+LiDAR+normal via export_video_assets.py, 2D ridge via make_slide_videos.py cache).
Metrics: detection rate; detected<->none flips; frame-to-frame change of the residual (det - pseudo-GT, mm); line-angle jitter (deg, mod 180).
Hybrids: (a) ridge line unprojected with a model's rendered depth, (b) ours, falling back to ridge when ours has no detection, (c) ours with a 5-frame median filter on the offset (over detected neighbours).
Run: OMP_NUM_THREADS=2 python analyze_stability_and_hybrid.py -> results/stability_hybrid.json, results/stability_hybrid.md"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
import json
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
ABL = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"; VA = ABL / "results/video_assets"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json"))
bad = set(json.load(open(ABL / "results/oracle_unreliable_frames.json"))["frames"])
sj = json.load(open(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/scene_data.json")); intr, frames = sj["intrinsics"], sj["frames"]; N = len(frames)
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; ds = float((METH / "depth_scale.txt").read_text())
mask = cv2.imread(str(METH / "data/cir1_fused/mask_robot_undistorted.png"), 0) > 128
M = {"RGB-D depth (IROS pipeline)": json.load(open(ABL / "results/raw_v4_per_frame.json")),
     "2D ridge (nominal z)": json.load(open(VA / "ridge2d_per_frame.json")),
     "PGSR + RGB-D sup": json.load(open(VA / "pgsr_official_d405_l20/seams_v4.json")),
     "Ours (PGSR+LiDAR+normal)": json.load(open(VA / "pgsr_lidar_simple_yoso/seams_v4.json"))}
sc = [i for i in range(N) if audit[i]["oracle"]["in_fov"] and i not in bad]; scs = set(sc)
gt = lambda i: audit[i]["oracle"]["err_mm"]
ang = lambda q: np.degrees(np.arctan2(q["p2"][0] - q["p1"][0], q["p2"][1] - q["p1"][1])) % 180
def adiff(a, b): d = abs(a - b) % 180; return min(d, 180 - d)
def accuracy(d):
    e = [abs(d[i]["err_mm"] - gt(i)) for i in sc if d[i] is not None]
    return dict(recall=round(100 * sum(d[i] is not None and abs(d[i]["err_mm"] - gt(i)) <= 5 for i in sc) / len(sc), 1), med=round(float(np.median(e)), 2), p95=round(float(np.percentile(e, 95)), 2))
def stability(d):
    pairs = [i for i in sc if i + 1 in scs]
    dl = [abs((d[i + 1]["err_mm"] - gt(i + 1)) - (d[i]["err_mm"] - gt(i))) for i in pairs if d[i] is not None and d[i + 1] is not None]
    aj = [adiff(ang(d[i]), ang(d[i + 1])) for i in pairs if d[i] is not None and d[i + 1] is not None]
    return dict(detected=round(100 * sum(d[i] is not None for i in sc) / len(sc), 1), flips=sum((d[i] is None) != (d[i + 1] is None) for i in pairs),
                dres_med=round(float(np.median(dl)), 2), dres_p90=round(float(np.percentile(dl, 90)), 2), jumps_gt5=round(100 * np.mean([x > 5 for x in dl]), 1),
                ang_med=round(float(np.median(aj)), 2), ang_p90=round(float(np.percentile(aj, 90)), 2))
def hybrid_depth(cid):
    out = []
    for i, f in enumerate(frames):
        d = cv2.imread(str(VA / cid / "depth" / f"{Path(f['file_name']).stem}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1e5
        v = d[mask & (d > 0.05) & (d < 0.11)]; r = M["2D ridge (nominal z)"][i]
        out.append(None if v.size <= 500 else {"err_mm": (0.5 * (r["p1"][0] + r["p2"][0]) - intr["cx"]) / intr["fx"] * float(np.median(v)) * 1000 / ds, "p1": r["p1"], "p2": r["p2"]})
    return out
ours, ridge = M["Ours (PGSR+LiDAR+normal)"], M["2D ridge (nominal z)"]
V = dict(M)
V["Ridge line + our rendered depth"] = hybrid_depth("pgsr_lidar_simple_yoso")
V["Ridge line + PGSR(RGB-D) rendered depth"] = hybrid_depth("pgsr_official_d405_l20")
V["Ours, ridge fallback when no detection"] = [ours[i] if ours[i] is not None else ridge[i] for i in range(N)]
sm = []
for i in range(N):
    nb = [ours[j]["err_mm"] for j in range(max(0, i - 2), min(N, i + 3)) if ours[j] is not None]
    sm.append(None if ours[i] is None and len(nb) < 3 else dict(ours[i] or ridge[i], err_mm=float(np.median(nb))) if nb else None)
V["Ours, 5-frame median on offset (fills short gaps)"] = sm
res = {k: dict(accuracy(d), **stability(d)) for k, d in V.items()}
json.dump(res, open(HERE / "results/stability_hybrid.json", "w"), indent=1)
L = ["| Variant | Recall % | Med mm | P95 mm | Detected % | det/none flips | frame-to-frame d(residual) med / p90 mm | jumps >5 mm % | angle jitter med / p90 deg |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for k, r in res.items(): L.append(f"| {k} | {r['recall']} | {r['med']} | {r['p95']} | {r['detected']} | {r['flips']} | {r['dres_med']} / {r['dres_p90']} | {r['jumps_gt5']} | {r['ang_med']} / {r['ang_p90']} |")
open(HERE / "results/stability_hybrid.md", "w").write("\n".join(L)); print("\n".join(L))
