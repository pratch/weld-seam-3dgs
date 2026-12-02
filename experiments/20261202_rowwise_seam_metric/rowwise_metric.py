#!/usr/bin/env python3
"""Row-wise seam metric vs the original per-frame scalar (centroid-offset) metric, for every seam cell of the paper tables.

Old metric : |err_det - err_orc|  (one signed centroid offset in mm per frame, hit if <= 5 mm)
New metric : e_rw = mean over image rows r of |u_det(r) - u_orc(r)| * (standoff_mm / fx)
             rows = rows covered by the detected segment (p1..p2) where the oracle line is inside the image;
             angle = angle between detected and oracle line (deg); coverage = covered rows / oracle-visible rows.
Frames/scoring protocol identical to rescore_excluding_unreliable.py (in-view frames, 32 unreliable pseudo-GT frames removed).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ABL = HERE.parent / "20261129_cir1_depth_supervision_ablation"
audit = json.loads((ROOT / "experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json").read_text())
bad = set(json.loads((ABL / "results/oracle_unreliable_frames.json").read_text())["frames"])
scene = json.loads((ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/scene_data.json").read_text())
FX = scene["intrinsics"]["fx"]; W, H = 640, 480
published = json.loads((ABL / "results/rescored_excluding_unreliable.json").read_text())

lines = {"Raw RGB-D": json.loads((ABL / "results/raw_v4_per_frame.json").read_text())}
for f in ("lines_gsplat.json", "lines_pgsr.json"):
    p = HERE / "results" / f
    if p.exists():
        lines.update({"@" + k: v for k, v in json.loads(p.read_text()).items()})
NAMES = {"@3dgs_l20": "3DGS RGB-D", "@2dgs_l20": "2DGS RGB-D", "@pgsr_official_d405_l20": "PGSR RGB-D",
         "@3dgs_lidar_simple_yoso": "3DGS LiDAR+normal", "@2dgs_lidar_simple_yoso": "2DGS LiDAR+normal", "@pgsr_lidar_simple_yoso": "PGSR LiDAR+normal",
         "@3dgs_lidar_l5": "3DGS LiDAR", "@2dgs_lidar_l5": "2DGS LiDAR", "@pgsr_official_lidar_l5": "PGSR LiDAR",
         "@3dgs_l0": "3DGS none", "@2dgs_l0": "2DGS none", "@pgsr_official_no_depth": "PGSR none"}
cells = {NAMES.get(k, k): v for k, v in lines.items()}
ORDER = ["Raw RGB-D"] + [n for n in published if n != "Raw RGB-D"]
ORDER = [n for n in ORDER if n in cells]

rows_all = np.arange(H, dtype=float)


def frame_metrics(i, det):
    """-> dict(scalar, rw, ang, cov) for a detected frame, or None entries if the line is degenerate."""
    o = audit[i]["oracle"]
    scalar = abs(det["err_mm"] - o["err_mm"])
    (x1, y1), (x2, y2) = det["p1"], det["p2"]
    dy = y2 - y1
    u_orc = o["u_top"] + rows_all / (H - 1) * (o["u_bot"] - o["u_top"])
    vis = (u_orc >= 0) & (u_orc < W)
    if abs(dy) < 20 or vis.sum() == 0:
        return dict(scalar=scalar, rw=np.nan, ang=np.nan, cov=0.0)
    ya, yb = sorted((y1, y2))
    cov_rows = (rows_all >= ya) & (rows_all <= yb) & vis
    if cov_rows.sum() == 0:
        return dict(scalar=scalar, rw=np.nan, ang=np.nan, cov=0.0)
    u_det = x1 + (rows_all - y1) * (x2 - x1) / dy
    s = audit[i]["standoff_mm"] / FX
    rw = float(np.mean(np.abs(u_det[cov_rows] - u_orc[cov_rows])) * s)
    th_d = np.degrees(np.arctan2(x2 - x1, dy))
    th_o = np.degrees(np.arctan2(o["u_bot"] - o["u_top"], H - 1))
    ang = abs((th_d - th_o + 90) % 180 - 90)
    return dict(scalar=scalar, rw=rw, ang=float(ang), cov=float(cov_rows.sum() / vis.sum()))


fov = [i for i, a in enumerate(audit) if a["oracle"]["in_fov"] and i not in bad]
val = [i for i in fov if audit[i].get("is_val", i % 16 == 0)]

per = {}
for n in ORDER:
    per[n] = {i: (frame_metrics(i, cells[n][i]) if cells[n][i] is not None else None) for i in fov}


def hit(m, tau, key):
    return m is not None and not np.isnan(m[key]) and m[key] <= tau


def pct(x):
    return round(100 * float(x), 1)


def summarise(n, idx):
    P = per[n]; det = [P[i] for i in idx if P[i] is not None]
    rw = np.array([d["rw"] for d in det if not np.isnan(d["rw"])]); sc = np.array([d["scalar"] for d in det])
    an = np.array([d["ang"] for d in det if not np.isnan(d["ang"])]); cv = np.array([d["cov"] for d in det])
    N = len(idx)
    return dict(
        n=N, detected=pct(len(det) / N),
        old_recall5=pct(sum(hit(P[i], 5, "scalar") for i in idx) / N),
        rw_recall5=pct(sum(hit(P[i], 5, "rw") for i in idx) / N),
        rw_recall2=pct(sum(hit(P[i], 2, "rw") for i in idx) / N),
        rw_recall1=pct(sum(hit(P[i], 1, "rw") for i in idx) / N),
        old_med=round(float(np.median(sc)), 2), old_p95=round(float(np.percentile(sc, 95)), 2),
        rw_med=round(float(np.median(rw)), 2), rw_p95=round(float(np.percentile(rw, 95)), 2), rw_mean=round(float(rw.mean()), 2),
        ang_med=round(float(np.median(an)), 2), ang_p95=round(float(np.percentile(an, 95)), 2),
        coverage=pct(cv.mean()),
        masked_hits=int(sum(hit(P[i], 5, "scalar") and not hit(P[i], 5, "rw") for i in idx)),   # scalar hit but row-wise miss
        recovered=int(sum(hit(P[i], 5, "rw") and not hit(P[i], 5, "scalar") for i in idx)),
    )


res = {n: {"all": summarise(n, fov), "heldout": summarise(n, val)} for n in ORDER}

# reproduction check against the published (Overleaf) numbers
repro = {}
for n in ORDER:
    pub = published[n]["excl"]; mine = res[n]["all"]
    repro[n] = dict(pub_recall=pub["recall"], mine_recall=mine["old_recall5"], pub_med=pub["med"], mine_med=mine["old_med"], pub_p95=pub["p95"], mine_p95=mine["old_p95"])

# rank agreement
def ranks(v):
    return np.argsort(np.argsort(-np.array(v)))
def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])
old_rec = [res[n]["all"]["old_recall5"] for n in ORDER]
new_rec = [res[n]["all"]["rw_recall5"] for n in ORDER]
new_rec2 = [res[n]["all"]["rw_recall2"] for n in ORDER]
rank = dict(spearman_old_vs_rw5=spearman(old_rec, new_rec), spearman_old_vs_rw2=spearman(old_rec, new_rec2),
            spearman_oldmed_vs_rwmed=spearman([-res[n]["all"]["old_med"] for n in ORDER], [-res[n]["all"]["rw_med"] for n in ORDER]),
            spearman_oldp95_vs_rwp95=spearman([-res[n]["all"]["old_p95"] for n in ORDER], [-res[n]["all"]["rw_p95"] for n in ORDER]))

# paired bootstrap over frames for the claims the paper makes
rng = np.random.default_rng(0)
def hits(n, key, tau):
    return np.array([1.0 if hit(per[n][i], tau, key) else 0.0 for i in fov])
def paired(a, b, key, tau, B=4000):
    x, y = hits(a, key, tau), hits(b, key, tau)
    d = x - y; idx = rng.integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1) * 100
    return dict(diff=round(float(d.mean() * 100), 1), lo=round(float(np.percentile(bs, 2.5)), 1), hi=round(float(np.percentile(bs, 97.5)), 1))
CLAIMS = [("PGSR LiDAR+normal", "3DGS LiDAR+normal"), ("PGSR LiDAR+normal", "2DGS LiDAR+normal"),
          ("PGSR LiDAR+normal", "PGSR LiDAR"), ("2DGS LiDAR+normal", "2DGS LiDAR"), ("3DGS LiDAR+normal", "3DGS LiDAR"),
          ("PGSR RGB-D", "PGSR LiDAR+normal"), ("Raw RGB-D", "PGSR RGB-D"), ("Raw RGB-D", "PGSR LiDAR+normal"),
          ("PGSR RGB-D", "3DGS RGB-D"), ("PGSR RGB-D", "2DGS RGB-D"), ("PGSR LiDAR", "PGSR none")]
claims = {}
for a, b in CLAIMS:
    if a in per and b in per:
        claims[f"{a} - {b}"] = {"old@5": paired(a, b, "scalar", 5), "rw@5": paired(a, b, "rw", 5), "rw@2": paired(a, b, "rw", 2)}

json.dump(dict(results=res, reproduction=repro, rank=rank, claims=claims, n_frames=len(fov), n_heldout=len(val)),
          open(HERE / "results/rowwise_metrics.json", "w"), indent=1)

L = ["| Cell | Old recall@5 | **RW recall@5** | RW recall@2 | RW recall@1 | Old med/P95 | **RW med/P95** | Angle med/P95 (°) | Cov % | scalar-hit, RW-miss |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for n in ORDER:
    r = res[n]["all"]
    L.append(f"| {n} | {r['old_recall5']} | **{r['rw_recall5']}** | {r['rw_recall2']} | {r['rw_recall1']} | {r['old_med']} / {r['old_p95']} | **{r['rw_med']} / {r['rw_p95']}** | {r['ang_med']} / {r['ang_p95']} | {r['coverage']} | {r['masked_hits']} |")
L.append(f"\nAll = {len(fov)} in-view frames after removing {len(bad)} unreliable pseudo-GT frames.\n")
L += ["| Cell (held-out, 64 views) | Old recall@5 | RW recall@5 | RW recall@2 | RW med/P95 |", "|---|---:|---:|---:|---:|"]
for n in ORDER:
    r = res[n]["heldout"]
    L.append(f"| {n} | {r['old_recall5']} | {r['rw_recall5']} | {r['rw_recall2']} | {r['rw_med']} / {r['rw_p95']} |")
L.append(f"\nHeld-out n = {len(val)}.\n\n**Reproduction of published scalar numbers (should match):**\n")
L += ["| Cell | recall pub / mine | med pub / mine | P95 pub / mine |", "|---|---:|---:|---:|"]
for n in ORDER:
    r = repro[n]
    L.append(f"| {n} | {r['pub_recall']} / {r['mine_recall']} | {r['pub_med']} / {r['mine_med']} | {r['pub_p95']} / {r['mine_p95']} |")
L.append(f"\n**Rank agreement (Spearman over {len(ORDER)} cells):** {json.dumps({k: round(v, 3) for k, v in rank.items()})}\n")
L += ["**Paired bootstrap (A − B, percentage points, 95% CI over frames):**\n", "| Claim A − B | Old @5 | RW @5 | RW @2 |", "|---|---:|---:|---:|"]
for k, v in claims.items():
    f = lambda d: f"{d['diff']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]"
    L.append(f"| {k} | {f(v['old@5'])} | {f(v['rw@5'])} | {f(v['rw@2'])} |")
(HERE / "results_table.md").write_text("\n".join(L))
print("\n".join(L))
