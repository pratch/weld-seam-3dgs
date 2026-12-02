"""Guards for the edge-gated fusion, against our detection locking onto a spurious line at the right edge while the seam is at the left edge (frames ~209-221, ~662-685).
  evidence guard: accept our line only if the 2D ridge strength along it is >= TAU x the ridge strength along the best ridge line (image evidence for a line there)
  temporal guard: accept our line only if its position is within J px of the previous fused line (the seam moves smoothly while the robot drives)
Pseudo GT used only for scoring (settings are a small reported grid, tuned on this sequence).  Run: python gate_guards.py -> results/gate_guards.md"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
import json, itertools
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; ABL = ROOT / "experiments/20261129_cir1_depth_supervision_ablation"; VA = ABL / "results/video_assets"
audit = json.load(open(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json")); bad = set(json.load(open(ABL / "results/oracle_unreliable_frames.json"))["frames"])
ours = json.load(open(VA / "pgsr_lidar_simple_yoso/seams_v4.json")); ridge = json.load(open(VA / "ridge2d_per_frame.json")); RR = np.load(VA / "ridge_rows_sigma14.npy")
N = len(audit); ys = np.linspace(0, 479, 120).astype(int); sc = [i for i in range(N) if audit[i]["oracle"]["in_fov"] and i not in bad]; gt = lambda i: audit[i]["oracle"]["err_mm"]
sj = json.load(open(ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/scene_data.json")); intr = sj["intrinsics"]
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"; ds = float((METH / "depth_scale.txt").read_text())
z_nom = (ridge[0]["err_mm"] * ds * intr["fx"] / ((0.5 * (ridge[0]["p1"][0] + ridge[0]["p2"][0]) - intr["cx"]) * 1000)) if abs(0.5 * (ridge[0]["p1"][0] + ridge[0]["p2"][0]) - intr["cx"]) > 20 else None
if z_nom is None:
    k = next(i for i in range(N) if abs(0.5 * (ridge[i]["p1"][0] + ridge[i]["p2"][0]) - intr["cx"]) > 20); z_nom = ridge[k]["err_mm"] * ds * intr["fx"] / ((0.5 * (ridge[k]["p1"][0] + ridge[k]["p2"][0]) - intr["cx"]) * 1000)
mm = lambda ut, ub: (0.5 * (ut + ub) - intr["cx"]) / intr["fx"] * z_nom * 1000.0 / ds
def xat(p, y):
    (x1, y1), (x2, y2) = p["p1"], p["p2"]; return x1 + (x2 - x1) * (y - y1) / (y2 - y1) if abs(y2 - y1) > 1 else 0.5 * (x1 + x2)
def score(i, xt, xb): return float(RR[i].astype(np.float32)[np.arange(120), np.clip((xt + (xb - xt) * ys / 479.0).astype(int), 0, 639)].mean())
def constrained(i, xt, xb, w):
    uts = np.arange(int(round(xt)) - w, int(round(xt)) + w + 1, 2); ubs = np.arange(int(round(xb)) - w, int(round(xb)) + w + 1, 2)
    U = np.clip((uts[:, None, None] + (ubs[None, :, None] - uts[:, None, None]) * ys[None, None, :] / 479.0).astype(int), 0, 639)
    s = RR[i].astype(np.float32)[np.arange(120)[None, None, :], U].mean(2); a, b = np.unravel_index(int(np.argmax(s)), s.shape); return int(uts[a]), int(ubs[b])
def run(u_hi=520, band=10, tau=None, J=None):
    out = []; nrej = 0
    for i in range(N):
        o = ours[i]; r = ridge[i]; take = False
        if o is not None:
            xt, xb = xat(o, 0), xat(o, 479)
            if 0.5 * (xt + xb) >= u_hi: take = True
            if take and tau is not None and score(i, xt, xb) < tau * score(i, r["p1"][0], r["p2"][0]) : take = False
            if take and J is not None and out and abs(0.5 * (xt + xb) - 0.5 * (out[-1]["p1"][0] + out[-1]["p2"][0])) > J: take = False
            if not take and 0.5 * (xt + xb) >= u_hi: nrej += 1
        if take: ut, ub = constrained(i, xt, xb, band); out.append({"err_mm": mm(ut, ub), "p1": [ut, 0], "p2": [ub, 479]})
        else: out.append(r)
    return out, nrej
ang = lambda q: np.degrees(np.arctan2(q["p2"][0] - q["p1"][0], q["p2"][1] - q["p1"][1])) % 180
def metrics(d):
    e = np.array([abs(d[i]["err_mm"] - gt(i)) for i in sc]); return dict(recall=round(100 * float((e <= 5).mean()), 1), med=round(float(np.median(e)), 2), p95=round(float(np.percentile(e, 95)), 2), gt30=int((e > 30).sum()))
rows = [("edge-gated (no guard)", *run())]
json.dump(run(J=150)[0], open(VA / "fused_temporal_guard_per_frame.json", "w"))
for tau in (0.3, 0.5, 0.7): rows.append((f"+ evidence guard tau={tau}", *run(tau=tau)))
for J in (100, 150, 250): rows.append((f"+ temporal guard J={J}px", *run(J=J)))
for tau, J in itertools.product((0.3, 0.5), (150, 250)): rows.append((f"+ both tau={tau}, J={J}px", *run(tau=tau, J=J)))
L = ["| Variant | Recall % | Med mm | P95 mm | frames > 30 mm off | right-edge overrides rejected |", "|---|---:|---:|---:|---:|---:|"]
for n, d, nr in rows: m = metrics(d); L.append(f"| {n} | {m['recall']} | {m['med']} | {m['p95']} | {m['gt30']} | {nr} |")
open(HERE / "results/gate_guards.md", "w").write("\n".join(L)); print("\n".join(L))
