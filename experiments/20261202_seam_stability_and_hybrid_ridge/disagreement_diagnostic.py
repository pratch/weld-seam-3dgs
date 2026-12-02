"""When ours and the 2D ridge disagree (> TOL mm), who is right (within 5 mm of the pseudo GT)? Also: how does the disagreement depend on where the seam is in the image?
Run: python disagreement_diagnostic.py -> results/disagreement.md"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; ABL = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"; VA = ABL / "results/video_assets"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json")); bad = set(json.load(open(ABL / "results/oracle_unreliable_frames.json"))["frames"])
ours = json.load(open(VA / "pgsr_lidar_simple_yoso/seams_v4.json")); ridge = json.load(open(VA / "ridge2d_per_frame.json")); raw = json.load(open(ABL / "results/raw_v4_per_frame.json"))
N = len(audit); sc = [i for i in range(N) if audit[i]["oracle"]["in_fov"] and i not in bad]; gt = lambda i: audit[i]["oracle"]["err_mm"]
ok = lambda d, i: d[i] is not None and abs(d[i]["err_mm"] - gt(i)) <= 5
L = []
for tol in (3, 5, 8):
    both = [i for i in sc if ours[i] is not None]; dis = [i for i in both if abs(ridge[i]["err_mm"] - ours[i]["err_mm"]) > tol]
    ag = [i for i in both if i not in set(dis)]
    c = lambda S: (sum(ok(ridge, i) and ok(ours, i) for i in S), sum(ok(ridge, i) and not ok(ours, i) for i in S), sum(ok(ours, i) and not ok(ridge, i) for i in S), sum(not ok(ridge, i) and not ok(ours, i) for i in S))
    L.append(f"tol {tol} mm: agree {len(ag)} frames (both right / only ridge / only ours / neither = {c(ag)}); disagree {len(dis)} (both right / only ridge / only ours / neither = {c(dis)})")
none = [i for i in sc if ours[i] is None]; L.append(f"ours has no detection on {len(none)} frames; ridge right on {sum(ok(ridge, i) for i in none)}, raw RGB-D right on {sum(ok(raw, i) for i in none)}")
# seam position in the image (pseudo-GT line, u at mid height) vs ridge / ours correctness
u = np.array([0.5 * (audit[i]["oracle"]["u_top"] + audit[i]["oracle"]["u_bot"]) for i in sc]); edges = [0, 110, 200, 440, 560, 641]
L.append("\nseam u (px, mid-height) bin | n | ridge right % | ours right % | ours detected %")
for a, b in zip(edges[:-1], edges[1:]):
    S = [i for i, uu in zip(sc, u) if a <= uu < b]
    if S: L.append(f"{a}-{b} | {len(S)} | {100 * np.mean([ok(ridge, i) for i in S]):.0f} | {100 * np.mean([ok(ours, i) for i in S]):.0f} | {100 * np.mean([ours[i] is not None for i in S]):.0f}")
open(HERE / "results/disagreement.md", "w").write("\n".join(L)); print("\n".join(L))
