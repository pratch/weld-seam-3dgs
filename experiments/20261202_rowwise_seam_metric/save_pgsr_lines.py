"""Re-run the gated (V4) detector on 4 PGSR cells and SAVE the detected line. No renders/depths are written.
Run: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 nice -n 10 /ist-nas/users/pratchp/conda_envs/gsprior/bin/python save_pgsr_lines.py"""
import json
import sys
from argparse import ArgumentParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABL = HERE.parent / "20261129_cir1_depth_supervision_ablation"
ROOT = HERE.parents[1]
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
VIEWER_OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"
sys.path.insert(0, str(HERE))
sys.path.insert(0, PGSR_ROOT)
import capture  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402
from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.app_model import AppModel  # noqa: E402

ConfigurableSeamDetector = capture.AF.ConfigurableSeamDetector


@torch.no_grad()
def run(cid, src_dir, model_dir, frames, intr, z_from_m, robot_mask):
    S = 10.0
    ap = ArgumentParser(); lp = ModelParams(ap); pp = PipelineParams(ap)
    args = ap.parse_args(["-s", str(src_dir), "-m", str(model_dir), "--data_device", "cpu", "--multi_view_min_dis", str(0.001 * S)])
    dataset, pipe = lp.extract(args), pp.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=15000, shuffle=False)
    app = AppModel()
    w = model_dir / "app_model" / "iteration_15000" / "app.pth"
    if w.exists():
        app.load_state_dict(torch.load(str(w)))
    app.eval().cuda()
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    cams = {Path(c.image_name).stem: c for c in list(scene.getTrainCameras()) + list(scene.getTestCameras())}
    capture.reset()
    det_v0 = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480)
    det_v4 = ConfigurableSeamDetector(intr["fx"], intr["fy"], intr["cx"], intr["cy"], 640, 480,
                                      z_min=0.60, fixed_edge_ignore=20, max_sigma=14.0, trim_nan_borders=True, min_inliers=20)
    for f in tqdm(frames, desc=cid):
        cam = cams[Path(f["file_name"]).stem]
        pkg = render(cam, gaussians, pipe, bg, app_model=app, return_plane=True, return_depth_normal=False)
        d_m = pkg["plane_depth"].squeeze(0).cpu().numpy() / S
        z_raw = np.where(d_m > 0.005, d_m * z_from_m, np.nan)
        z_v4 = np.where(robot_mask & (d_m > 0.0555) & (d_m < 0.0945), d_m * z_from_m, np.nan)
        det_v0.detect_with_diag(z_raw)
        det_v4.detect_with_diag(z_v4)
    lines = capture.gate(list(det_v4.records), [f["timestamp"] for f in frames])
    del gaussians, scene, app
    torch.cuda.empty_cache()
    return lines


def main():
    sc = json.loads((VIEWER_OUT / "scene_data.json").read_text())
    intr, frames = sc["intrinsics"], sc["frames"]
    zf = 10.0 / float((METHODS_EXP / "depth_scale.txt").read_text().strip())
    mask = cv2.imread(str(METHODS_EXP / "data/cir1_fused/mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
    old = json.loads((ABL / "results/pgsr_official_and_lidar_eval.json").read_text())
    jobs = [("pgsr_official_no_depth", METHODS_EXP / "data/cir1_fused_x10"),
            ("pgsr_official_lidar_l5", ABL / "data/cir1_lidar_x10"),
            ("pgsr_lidar_simple_yoso", ABL / "data/cir1_lidar_x10"),
            ("pgsr_official_d405_l20", METHODS_EXP / "data/cir1_fused_x10")]
    out = {}
    for cid, sdir in jobs:
        lines = run(cid, sdir, ABL / "results" / cid, frames, intr, zf, mask)
        o = old[cid]["v4"]
        mism = sum(1 for a, b in zip(lines, o) if (a is None) != (b is None) or (a is not None and abs(a["err_mm"] - b["err_mm"]) > 0.011))
        print(f"done {cid}: detected {sum(l is not None for l in lines)}  mismatches vs stored: {mism}", flush=True)
        out[cid] = [capture.slim(l) for l in lines]
        json.dump(out, open(HERE / "results/lines_pgsr.json", "w"))


if __name__ == "__main__":
    main()
