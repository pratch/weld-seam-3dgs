"""Re-score the seam tables (gated detector) with and without the frames whose pseudo GT is unreliable.
-> results/rescored_excluding_unreliable.json and rescored_excluding_unreliable.md"""
import json
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
audit = json.loads((HERE.parents[0] / "20261127_cir1_seam_failure_taxonomy/per_frame_audit.json").read_text())
bad = set(json.loads((HERE / "results/oracle_unreliable_frames.json").read_text())["frames"])
ev = json.loads((HERE / "results/pgsr_official_and_lidar_eval.json").read_text())
gs = json.loads((HERE / "results/gsplat_v4_per_frame.json").read_text())
cells = {"Raw RGB-D": json.loads((HERE / "results/raw_v4_per_frame.json").read_text())}
for k, n in (("3dgs_l20", "3DGS RGB-D"), ("2dgs_l20", "2DGS RGB-D"), ("3dgs_lidar_simple_yoso", "3DGS LiDAR+normal"), ("2dgs_lidar_simple_yoso", "2DGS LiDAR+normal"), ("3dgs_l0", "3DGS none"), ("2dgs_l0", "2DGS none"), ("3dgs_lidar_l5", "3DGS LiDAR"), ("2dgs_lidar_l5", "2DGS LiDAR")):
    if k in gs: cells[n] = gs[k]
for k, n in (("pgsr_official_d405_l20", "PGSR RGB-D"), ("pgsr_lidar_simple_yoso", "PGSR LiDAR+normal"), ("pgsr_official_lidar_l5", "PGSR LiDAR"), ("pgsr_official_no_depth", "PGSR none")):
    cells[n] = ev[k]["v4"]
def score(d, excl):
    fov = [i for i, a in enumerate(audit) if a["oracle"]["in_fov"] and (not excl or i not in bad)]
    val = [i for i in fov if audit[i].get("is_val", i % 16 == 0)]
    e = lambda i: abs(d[i]["err_mm"] - audit[i]["oracle"]["err_mm"])
    ok = lambda i: d[i] is not None and e(i) <= 5
    errs = [e(i) for i in fov if d[i] is not None]
    return dict(recall=round(100 * sum(map(ok, fov)) / len(fov), 1), heldout=round(100 * sum(map(ok, val)) / len(val), 1), med=round(float(np.median(errs)), 2), p95=round(float(np.percentile(errs, 95)), 2), n=len(fov))
res = {n: {"all": score(d, False), "excl": score(d, True)} for n, d in cells.items()}
json.dump(res, open(HERE / "results/rescored_excluding_unreliable.json", "w"), indent=1)
L = ["| Cell | Recall all | Recall excl. | Held-out all | Held-out excl. | Med/P95 all | Med/P95 excl. |", "|---|---:|---:|---:|---:|---:|---:|"]
for n, r in res.items():
    a, b = r["all"], r["excl"]
    L.append(f"| {n} | {a['recall']} | {b['recall']} | {a['heldout']} | {b['heldout']} | {a['med']} / {a['p95']} | {b['med']} / {b['p95']} |")
L.append(f"\nAll = {res['Raw RGB-D']['all']['n']} in-view frames; excl. = {res['Raw RGB-D']['excl']['n']} after removing {len(bad)} frames with unreliable pseudo GT.")
open(HERE / "rescored_excluding_unreliable.md", "w").write("\n".join(L)); print("\n".join(L))
