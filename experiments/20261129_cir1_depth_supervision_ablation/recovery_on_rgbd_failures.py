"""Recovery of the seam on frames where the gated detector on raw RGB-D depth fails (missing or >5 mm off the pseudo GT).
Uses per-frame gated detections saved by export_pgsr_new_eval.py; raw RGB-D is recomputed on CPU. Writes results/recovery_on_rgbd_failures.json."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
import json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
TAX = ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"
sys.path.insert(0, str(TAX))
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods"
DATA = METH / "data/cir1_fused"
from analyze_failures import ConfigurableSeamDetector
src = (HERE / "evaluate_ablation_matrix.py").read_text()
ns = {}
exec(src[src.index("def apply_v4_temporal_gate"):src.index("def score_seams_vs_oracle")], {"np": np}, ns)
gate = ns["apply_v4_temporal_gate"]
audit = json.loads((TAX / "per_frame_audit.json").read_text())
scene = json.loads((ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export/scene_data.json").read_text())
intr, frames = scene["intrinsics"], scene["frames"]
depth_scale = float((METH / "depth_scale.txt").read_text().strip())
sc, zf = 1e-4 * depth_scale, 10.0 / depth_scale
mask = cv2.imread(str(DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
det = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480, z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20)
raw = []
for f in frames:
    u16 = cv2.imread(str(DATA / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED)
    d = u16.astype(np.float32) * sc
    z = np.where(mask & (u16 > 0) & (d > 0.0555) & (d < 0.0945), d * zf, np.nan)
    r, _ = det.detect_with_diag(z)
    raw.append({"err_mm": r["err_mm"], "w_mm": r["w_mm"], "n": r["n"]} if r else None)
raw = gate(raw, [f["timestamp"] for f in frames])
ev = json.loads((HERE / "results/pgsr_official_and_lidar_eval.json").read_text())
cells = {"PGSR RGB-D": ev["pgsr_official_d405_l20"]["v4"], "PGSR LiDAR+normal": ev["pgsr_lidar_simple_yoso"]["v4"], "PGSR LiDAR": ev["pgsr_official_lidar_l5"]["v4"], "PGSR RGB only": ev["pgsr_official_no_depth"]["v4"]}
ok = lambda dets, i: dets[i] is not None and abs(dets[i]["err_mm"] - audit[i]["oracle"]["err_mm"]) <= 5.0
fov = [i for i, a in enumerate(audit) if a["oracle"]["in_fov"]]
fail = [i for i in fov if not ok(raw, i)]
miss = [i for i in fail if raw[i] is None]
out = {"n_fov": len(fov), "raw_ok": len(fov) - len(fail), "raw_fail": len(fail), "raw_no_detection": len(miss)}
for name, d in cells.items():
    out[name] = {"recovered_of_fail": sum(ok(d, i) for i in fail), "recovered_of_no_detection": sum(ok(d, i) for i in miss),
                 "lost_where_raw_ok": sum(not ok(d, i) for i in fov if ok(raw, i))}
(HERE / "results/recovery_on_rgbd_failures.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
