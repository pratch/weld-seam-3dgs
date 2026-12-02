#!/usr/bin/env python3
"""
evaluate_all.py — one protocol for every method re-run on the fused cir1 poses.

Views  : the 64 held-out frames of data/cir1_fused/split.json (every 16th sorted frame; never trained on).
Pixels : full robot mask (mask_robot_undistorted.png, eroded 9 px) on undistorted images.
Metrics: PSNR, SSIM (11x11 Gaussian window, averaged inside the mask), LPIPS (AlexNet; pixels outside the mask are
         copied from GT so they contribute nothing), sharpness = p95 |grad| render / GT, texture = high-pass std
         render / GT. Depth MAE (mm) vs D405 x depth scale on valid masked pixels: computed here for the gsplat
         models (3DGS, SunFaded) from their checkpoints; taken from each surface method's own held-out eval
         (2DGS, PGSR; same definition, same mask and depth scale).
Writes results_summary.json, results_table.md, figures/heldout_montage.jpg.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data/cir1_fused"
GSPLAT_ROOT = "/ist-nas/users/pratchp/projects/gsplat"
sys.path.insert(0, f"{GSPLAT_ROOT}/examples")
sys.path.insert(0, GSPLAT_ROOT)
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
os.environ["PATH"] = f"/usr/local/cuda-11.8/bin:/ist-nas/users/pratchp/conda_envs/gsplat/bin:{os.environ.get('PATH', '')}"

REF3DGS = ROOT / "experiments/20261125_cir1_fused_pose_3dgs"
METHODS = [
    # id, label, kind, location
    ("3dgs", "3DGS (vanilla, SH3, MCMC)", "canvas", REF3DGS / "results/D2_fused_und_robotmask"),
    ("2dgs_gsplat", "2DGS, gsplat official (depth 2, compact 744k)", "named", HERE / "methods/2dgs_gsplat/results_compact/eval_iter_30000/renders"),
    ("2dgs_gsplat_dense", "2DGS, gsplat official (depth 2, default 4.6M)", "named", HERE / "methods/2dgs_gsplat/results/eval_iter_30000/renders"),
    ("2dgs_gsplat_rgb", "2DGS, gsplat official (no depth sup., 4.4M)", "named", HERE / "methods/2dgs_gsplat/results_pure_rgb/eval_iter_30000/renders"),
    ("pgsr", "PGSR (planar, depth 20, multi-view)", "named", HERE / "methods/pgsr/results/eval_iter_15000/renders"),
    ("2dgs_mcmc", "2DGS, legacy MCMC cap 300k (buggy 11mm init)", "named", HERE / "methods/2dgs_mcmc/results/eval_iter_15000/renders"),
    ("2dgs", "2DGS, legacy recipe (buggy init + unbounded)", "named", HERE / "methods/2dgs/results/eval_iter_15000/renders"),
    ("sunfaded", "SunFaded (neural active-light shading)", "canvas", HERE / "methods/sunfaded/results"),
]
DEPTH_JSON = {
    "2dgs_gsplat": HERE / "methods/2dgs_gsplat/results_compact/eval_iter_30000/metrics_summary.json",
    "2dgs_gsplat_dense": HERE / "methods/2dgs_gsplat/results/eval_iter_30000/metrics_summary.json",
    "2dgs_gsplat_rgb": HERE / "methods/2dgs_gsplat/results_pure_rgb/eval_iter_30000/metrics_summary.json",
    "2dgs": HERE / "methods/2dgs/results/eval_iter_15000/metrics_summary.json",
    "2dgs_mcmc": HERE / "methods/2dgs_mcmc/results/eval_iter_15000/metrics_summary.json",
    "pgsr": HERE / "methods/pgsr/results/eval_iter_15000/metrics_summary.json",
}


def ssim_map(a, b):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    f = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    m1, m2 = f(a), f(b)
    s1, s2, s12 = f(a * a) - m1 ** 2, f(b * b) - m2 ** 2, f(a * b) - m1 * m2
    return ((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))


def grad95(g, m):
    return np.percentile(np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))[m], 95)


def hp_std(g, m):
    return (g - cv2.GaussianBlur(g, (0, 0), 3))[m].std()


@torch.no_grad()
def gsplat_depth_mae(result_dir, names, m, scale_m_per_unit):
    """Expected depth of a gsplat checkpoint on the held-out views, metric, vs D405."""
    from datasets.colmap import Parser
    from gsplat.rendering import rasterization
    ck = sorted((result_dir / "ckpts").glob("ckpt_*_rank0.pt"), key=lambda p: int(p.stem.split("_")[1]))[-1]
    s = torch.load(ck, map_location="cuda")["splats"]
    p = Parser(data_dir=str(DATA), factor=1, normalize=True, test_every=16)
    metric = np.cbrt(np.linalg.det(np.linalg.inv(p.transform)[:3, :3]))  # metres per normalised unit
    colors = torch.cat([s["sh0"], s["shN"]], 1) if "shN" in s else s["sh0"]
    sh = int(np.sqrt(colors.shape[1]) - 1)
    idx = {n: i for i, n in enumerate(p.image_names)}
    errs = []
    for n in names:
        i = idx[n]
        c2w = torch.from_numpy(p.camtoworlds[i]).float().cuda()[None]
        K = torch.from_numpy(p.Ks_dict[p.camera_ids[i]]).float().cuda()[None]
        r, a, _ = rasterization(s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"]), colors,
                                torch.linalg.inv(c2w), K, 640, 480, sh_degree=sh, render_mode="ED",
                                near_plane=0.01, far_plane=10.0)
        d = r[0, ..., 0].cpu().numpy() * metric
        gt = cv2.imread(str(DATA / "depth" / n), cv2.IMREAD_UNCHANGED).astype(np.float64) * scale_m_per_unit
        ok = m & (gt > 0.04) & (gt < 0.18)
        errs.append(np.abs(d[ok] - gt[ok]).mean() * 1000)
    return float(np.mean(errs))


def main():
    split = json.loads((DATA / "split.json").read_text())
    names = [f"{s}.png" for s in split["test"]]
    m = cv2.erode((cv2.imread(str(DATA / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128).astype(np.uint8),
                  np.ones((9, 9), np.uint8)) > 0
    scale = 1e-4 * float((HERE / "depth_scale.txt").read_text())
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda()

    report, preds = {}, {}
    for mid, label, kind, loc in METHODS:
        if not loc.exists():
            print(f"[skip] {mid}: {loc} missing")
            continue
        P, S, L, G, T, gt_check = [], [], [], [], [], []
        preds[mid] = []
        for k, n in enumerate(names):
            gt = cv2.imread(str(DATA / "images" / n)).astype(np.float64) / 255
            if kind == "canvas":
                c = cv2.imread(str(loc / "renders" / f"val_step14999_{k:04d}.png")).astype(np.float64) / 255
                gt_check.append(np.abs(c[:, :640] - gt).mean())
                pr = c[:, 640:1280]
            else:
                pr = cv2.imread(str(loc / n)).astype(np.float64) / 255
            preds[mid].append(pr)
            P.append(10 * np.log10(1 / np.mean((gt - pr)[m] ** 2)))
            S.append(np.mean([ssim_map(gt[..., c], pr[..., c])[m].mean() for c in range(3)]))
            pr_l = np.where(m[..., None], pr, gt)
            t = lambda x: torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float().cuda()
            L.append(lp(t(pr_l), t(gt)).item())
            gg, gp = gt.mean(-1), pr.mean(-1)
            G.append(grad95(gp, m) / grad95(gg, m))
            T.append(hp_std(gp, m) / hp_std(gg, m))
        r = dict(label=label, n_views=len(names), psnr=float(np.mean(P)), ssim=float(np.mean(S)),
                 lpips=float(np.mean(L)), sharpness=float(np.median(G)), texture=float(np.median(T)))
        if gt_check:
            r["canvas_gt_alignment_check"] = float(np.max(gt_check))  # ~0 => canvas index k == split name k
        if mid in DEPTH_JSON and DEPTH_JSON[mid].exists():
            dj = json.loads(DEPTH_JSON[mid].read_text())
            r["depth_mae_mm"] = float(dj.get("mean_depth_error_mm", dj.get("mean_depth_err_mm", float("nan"))))
            r["num_primitives"] = int(dj.get("num_surfels", dj.get("num_gaussians", 0)))
        elif kind == "canvas":
            r["depth_mae_mm"] = gsplat_depth_mae(loc, names, m, scale)
        report[mid] = r
        print(f"{mid:9s} PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.4f}  LPIPS {r['lpips']:.3f}  sharp {r['sharpness']:.2f}  "
              f"tex {r['texture']:.2f}  depth {r.get('depth_mae_mm', float('nan')):.2f} mm")
    (HERE / "results_summary.json").write_text(json.dumps(report, indent=2))

    rows = ["| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Sharpness vs GT ↑ | Texture vs GT ↑ | Depth MAE (mm) ↓ |",
            "|---|---|---|---|---|---|---|"]
    for mid, r in report.items():
        rows.append(f"| {r['label']} | {r['psnr']:.2f} | {r['ssim']:.3f} | {r['lpips']:.3f} | {r['sharpness']:.2f} | "
                    f"{r['texture']:.2f} | {r.get('depth_mae_mm', float('nan')):.2f} |")
    (HERE / "results_table.md").write_text("\n".join(rows) + "\n")

    # Montage: rows = 3 held-out views, cols = GT + each method
    ids = [10, 30, 50]
    tiles = []
    for k in ids:
        gt = cv2.imread(str(DATA / "images" / names[k]))
        row = [cv2.putText(gt.copy(), f"GT held-out {k}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)]
        for mid in report:
            im = (preds[mid][k] * 255).astype(np.uint8).copy()
            cv2.putText(im, mid, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            row.append(im)
        tiles.append(np.hstack(row))
    (HERE / "figures").mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "figures/heldout_montage.jpg"),
                cv2.resize(np.vstack(tiles), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote results_summary.json, results_table.md, figures/heldout_montage.jpg")


if __name__ == "__main__":
    main()
