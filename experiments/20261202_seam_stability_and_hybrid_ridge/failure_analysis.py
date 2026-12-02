"""Where does the edge-gated fusion still fail, and why? Lists failing frames (> 5 mm), groups them into runs, and compares the detected vs pseudo-GT line position.
Run: python failure_analysis.py -> results/gated_failures.md"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; ABL = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"; VA = ABL / "results/video_assets"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json")); bad = set(json.load(open(ABL / "results/oracle_unreliable_frames.json"))["frames"])
g = json.load(open(VA / "fused_edge_gated_per_frame.json")); ridge = json.load(open(VA / "ridge2d_per_frame.json")); ours = json.load(open(VA / "pgsr_lidar_simple_yoso/seams_v4.json")); raw = json.load(open(ABL / "results/raw_v4_per_frame.json"))
N = len(audit); sc = [i for i in range(N) if audit[i]["oracle"]["in_fov"] and i not in bad]
um = lambda p: 0.5 * (p["p1"][0] + p["p2"][0]) if p else None
fails = [i for i in sc if g[i] is None or abs(g[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) > 5]
runs, cur = [], [fails[0]]
for i in fails[1:]:
    if i - cur[-1] <= 3: cur.append(i)
    else: runs.append(cur); cur = [i]
runs.append(cur)
L = [f"{len(fails)} failing frames in {len(runs)} runs", "run | n | GT u_mid | gated u_mid | ridge u_mid | ours u_mid | gated err mm | raw RGB-D ok", "---|---|---|---|---|---|---|---"]
big = 0
for r in runs:
    o = audit[r[0]]["oracle"]; gu = [um(g[i]) for i in r]; e = [abs(g[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) for i in r]
    gtu = np.mean([0.5 * (audit[i]["oracle"]["u_top"] + audit[i]["oracle"]["u_bot"]) for i in r])
    big += sum(x > 30 for x in e)
    rk = sum(raw[i] is not None and abs(raw[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) <= 5 for i in r)
    L.append(f"{r[0]}-{r[-1]} | {len(r)} | {gtu:.0f} | {np.mean(gu):.0f} | {np.mean([um(ridge[i]) for i in r]):.0f} | {np.nanmean([um(ours[i]) if ours[i] else np.nan for i in r]):.0f} | {np.mean(e):.0f} | {rk}/{len(r)}")
L.append(f"\nframes with error > 30 mm: {big}")
open(HERE / "results/gated_failures.md", "w").write("\n".join(L)); print("\n".join(L))
