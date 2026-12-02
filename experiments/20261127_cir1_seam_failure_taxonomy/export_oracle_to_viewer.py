#!/usr/bin/env python3
"""
export_oracle_to_viewer.py

Exports the 3D Circumferential Weld-Plane Oracle from `20261127_cir1_seam_failure_taxonomy`
to `experiments/20261125_cir1_fused_pose_3dgs/viewer_export/oracle_seam.json` (`cir1/oracle_seam.json`
in `visualizer/`) for interactive 2D comparison overlay and 3D Three.js viewport rendering.
"""

import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT_JSON = HERE / "per_frame_audit.json"
SUMMARY_JSON = HERE / "failure_taxonomy_summary.json"
VIEWER_DIR = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
DATA_DIR = METHODS_EXP / "data/cir1_fused"
OUT_JSON = VIEWER_DIR / "oracle_seam.json"


def build_3d_oracle_curve(scene: dict, gt: list, ms: dict, depth_scale: float) -> tuple[list, dict]:
    """Reconstruct the continuous 3D world-space weld-plane oracle curve along the vessel wall."""
    frames = scene["frames"]
    intr = scene["intrinsics"]
    fx, fy, cx, cy, W, H = intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["w"], intr["h"]

    world_seam_pts = []
    for i, f in enumerate(frames):
        g, p, m = gt[i], ms["pgsr"][i], ms["2dgs_mcmc"][i]
        if "error_center_mm" not in g or p is None or m is None:
            continue
        if (
            abs(g["error_center_mm"] - p["err_mm"]) < 2.5
            and abs(g["error_center_mm"] - m["err_mm"]) < 2.5
            and g["n_inliers"] >= 60
            and p["n"] >= 40
        ):
            c2w = np.array(f["c2w"], dtype=np.float64)
            raw = cv2.imread(str(DATA_DIR / "depth" / f["file_name"]), cv2.IMREAD_UNCHANGED)
            for u_pt, v_pt in p["pts"]:
                iu, iv = int(round(u_pt)), int(round(v_pt))
                if 0 <= iu < W and 0 <= iv < H and raw[iv, iu] > 0:
                    d_m = raw[iv, iu] * 1e-4 * depth_scale
                    p_cam = np.array([(u_pt - cx) / fx * d_m, (v_pt - cy) / fy * d_m, d_m, 1.0])
                    world_seam_pts.append((c2w @ p_cam)[:3])

    pts = np.asarray(world_seam_pts, dtype=np.float64)
    mean_p = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - mean_p, full_matrices=False)
    e1, e2, plane_n = vh[0], vh[1], vh[2]

    u2 = (pts - mean_p) @ e1
    v2 = (pts - mean_p) @ e2
    w2 = (pts - mean_p) @ plane_n
    A = np.column_stack([2.0 * u2, 2.0 * v2, np.ones_like(u2)])
    uc, vc, c0 = np.linalg.lstsq(A, u2 ** 2 + v2 ** 2, rcond=None)[0]
    r_cir = float(np.sqrt(c0 + uc ** 2 + vc ** 2))

    ang = np.arctan2(v2 - vc, u2 - uc)
    rad = np.hypot(u2 - uc, v2 - vc)

    # Bin median radius & out-of-plane offset across 140 angular bins, then linearly interpolate
    # onto a uniform 320-point arc so the 3D seam curve is continuous across turnaround / blind zones.
    n_bins = 140
    bins = np.linspace(float(ang.min()), float(ang.max()), n_bins + 1)
    bin_a, bin_r, bin_w = [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        sel = (ang >= b0) & (ang < b1)
        if int(np.sum(sel)) >= 5:
            bin_a.append(float(np.median(ang[sel])))
            bin_r.append(float(np.median(rad[sel])))
            bin_w.append(float(np.median(w2[sel])))

    bin_a = np.asarray(bin_a, dtype=np.float64)
    bin_r = np.asarray(bin_r, dtype=np.float64)
    bin_w = np.asarray(bin_w, dtype=np.float64)

    # Extend slightly (1.5 deg) to cover the extreme turnaround apex FOV edge
    ang_grid = np.linspace(float(ang.min()) - np.radians(1.5), float(ang.max()) + np.radians(1.5), 320)
    r_interp = np.interp(ang_grid, bin_a, bin_r)
    w_interp = np.interp(ang_grid, bin_a, bin_w)

    # Offset 0.6 mm radially inward toward the interior crawler camera so the 3D curve sits cleanly
    # atop the PGSR mesh / 3DGS surface without z-fighting.
    r_vis = r_interp - 0.0006
    uu = uc + r_vis * np.cos(ang_grid)
    vv = vc + r_vis * np.sin(ang_grid)
    curve_3d = mean_p[None, :] + uu[:, None] * e1[None, :] + vv[:, None] * e2[None, :] + w_interp[:, None] * plane_n[None, :]
    arc_len_m = float(np.sum(np.linalg.norm(np.diff(curve_3d, axis=0), axis=1)))

    curve_list = [[round(float(x), 5), round(float(y), 5), round(float(z), 5)] for x, y, z in curve_3d]
    info = {
        "cylinder_radius_m": round(r_cir, 4),
        "arc_length_m": round(arc_len_m, 3),
        "num_curve_points": len(curve_list),
    }
    return curve_list, info


def main():
    audit = json.loads(AUDIT_JSON.read_text())
    summary = json.loads(SUMMARY_JSON.read_text())
    scene = json.loads((VIEWER_DIR / "scene_data.json").read_text())
    gt = json.loads((VIEWER_DIR / "paper_seam_detections.json").read_text())
    ms = json.loads((VIEWER_DIR / "method_seams.json").read_text())
    depth_scale = float((METHODS_EXP / "depth_scale.txt").read_text())

    assert len(audit) == len(scene["frames"]), "Frame count mismatch between per_frame_audit.json and scene_data.json"

    curve_3d, curve_info = build_3d_oracle_curve(scene, gt, ms, depth_scale)

    frames_out = []
    for i, rec in enumerate(audit):
        assert rec["file_name"] == scene["frames"][i]["file_name"], f"Frame mismatch at {i}"
        orc = rec["oracle"]
        frames_out.append({
            "in_fov": bool(orc.get("in_fov", False)),
            "in_roi46": bool(orc.get("in_roi46", False)),
            "u_top": round(float(orc["u_top"]), 2),
            "u_bot": round(float(orc["u_bot"]), 2),
            "u_mean": round(float(orc["u_mean"]), 1),
            "err_mm": round(float(orc["err_mm"]), 2),
            "d405_err_mm": round(float(rec["d405_err_mm"]), 2) if rec.get("d405_err_mm") is not None else None,
        })

    payload = {
        "source_experiment": "20261127_cir1_seam_failure_taxonomy",
        "meta": {
            **(summary.get("oracle_validation") or {}),
            **curve_info,
        },
        "curve_3d": curve_3d,
        "frames": frames_out,
    }
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")))
    print(
        f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1e3:.1f} KB) | "
        f"{len(frames_out)} frames ({sum(f['in_fov'] for f in frames_out)} in FOV) | "
        f"3D curve: {len(curve_3d)} pts ({curve_info['arc_length_m']} m)"
    )


if __name__ == "__main__":
    main()
