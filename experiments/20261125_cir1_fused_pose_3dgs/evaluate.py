#!/usr/bin/env python3
"""
evaluate.py — compare the four pose conditions on identical held-out views (test_every=16, 64 views).

Per condition: trainer metrics (PSNR / SSIM / LPIPS, chassis-masked PSNR / SSIM) at the last eval step,
plus blur metrics from the saved val renders (canvas = [GT | render | albedo | shading]):
  grad95 ratio   = p95 |Sobel gradient| of render / of GT      (1.0 = as sharp as the photo)
  texture ratio  = std of high-pass (I - Gaussian blur s=3) of render / of GT
Computed inside the condition's mask. Also writes figures/val_montage.jpg.
"""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONDS = [("A_orig", "A: original poses (identity X, header stamps)"),
         ("B_prevRz", "B: previous agent R_z matrix"),
         ("C_fused_raw", "C: fused poses, raw images"),
         ("D_fused_und", "D: fused poses, undistorted"),
         ("E_und_cap1M", "E: D + 1M Gaussian cap"),
         ("F_und_poseopt", "F: D + pose-opt lr 1e-5")]
W = 640


def mask_for(cond):
    p = HERE / "mask_undistorted.png" if cond in ("D_fused_und", "E_und_cap1M", "F_und_poseopt") else \
        ROOT / "experiments/20261124_cir1_sunfaded_3dgs/static_chassis_mask.png"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 128
    return cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def blur_stats(gt, rd, m):
    g1 = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(rd, cv2.COLOR_RGB2GRAY).astype(np.float32)
    def grad(g):
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    def hp(g):
        return g - cv2.GaussianBlur(g, (0, 0), 3)
    return (np.percentile(grad(g2)[m], 95) / np.percentile(grad(g1)[m], 95),
            hp(g2)[m].std() / hp(g1)[m].std())


def last_step(cond):
    st = sorted((HERE / "results" / cond / "stats").glob("val_step*.json"),
                key=lambda p: int(p.stem.split("step")[1]))
    return int(st[-1].stem.split("step")[1]), json.loads(st[-1].read_text())


def main(montage_ids=(10, 30, 50)):
    rows, report = {}, {}
    for cond, _ in CONDS:
        if not (HERE / "results" / cond / "stats").exists():
            continue
        step, met = last_step(cond)
        m = mask_for(cond)
        g95, tex = [], []
        renders = sorted((HERE / "results" / cond / "renders").glob(f"val_step{step}_*.png"))
        for p in renders:
            c = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            a, b = blur_stats(c[:, :W], c[:, W:2 * W], m)
            g95.append(a)
            tex.append(b)
        report[cond] = dict(step=step, n_views=len(renders), psnr=met["psnr"], ssim=met["ssim"], lpips=met["lpips"],
                            masked_psnr=met.get("masked_psnr"), masked_ssim=met.get("masked_ssim"),
                            grad95_ratio=float(np.median(g95)), texture_ratio=float(np.median(tex)),
                            num_GS=met["num_GS"])
        rows[cond] = renders
    (HERE / "results" / "summary.json").write_text(json.dumps(report, indent=2))
    hdr = f"{'condition':14s} {'PSNR':>6s} {'mPSNR':>6s} {'SSIM':>6s} {'mSSIM':>6s} {'LPIPS':>6s} {'grad95':>7s} {'texture':>7s}"
    print(hdr)
    for c, r in report.items():
        print(f"{c:14s} {r['psnr']:6.2f} {r['masked_psnr']:6.2f} {r['ssim']:6.4f} {r['masked_ssim']:6.4f} "
              f"{r['lpips']:6.3f} {r['grad95_ratio']:7.3f} {r['texture_ratio']:7.3f}")

    # Montage: rows = val views; cols = GT (undistorted, from D) + render of each condition
    if "D_fused_und" in rows:
        tiles_rows = []
        for i in montage_ids:
            row = []
            gt = cv2.imread(str(rows["D_fused_und"][i]))[:, :W]
            row.append(cv2.putText(gt.copy(), f"GT (val {i})", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2))
            for cond, label in CONDS[:4]:
                if cond in rows:
                    rd = cv2.imread(str(rows[cond][i]))[:, W:2 * W].copy()
                    cv2.putText(rd, label.split(":")[0] + ":" + label.split(":")[1][:26], (8, 26),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                    row.append(rd)
            tiles_rows.append(np.hstack(row))
        out = cv2.resize(np.vstack(tiles_rows), None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA)
        (HERE / "figures").mkdir(exist_ok=True)
        cv2.imwrite(str(HERE / "figures" / "val_montage.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote figures/val_montage.jpg")


if __name__ == "__main__":
    main()
