#!/usr/bin/env python3
import json
import os
import glob
import re
from pathlib import Path

def get_step_num(filename):
    match = re.search(r'step(\d+)', Path(filename).name)
    return int(match.group(1)) if match else 0

def inspect_run(run_dir):
    run_path = Path(run_dir)
    if not run_path.exists():
        return None
    stats_files = sorted(glob.glob(str(run_path / "stats" / "val_step*.json")), key=get_step_num)
    if not stats_files:
        return None
    last_stats = stats_files[-1]
    with open(last_stats, "r") as f:
        data = json.load(f)

    return {
        "run": run_path.name,
        "eval_file": Path(last_stats).name,
        "metrics": data,
    }

if __name__ == "__main__":
    base_dir = Path(__file__).parent.resolve()
    runs = sorted(list(base_dir.glob("results_*")))
    
    print("\n" + "=" * 90)
    print(" SUNFADED EVALUATION SUMMARY (HERO 2.1 FORWARD INSPECTION PASS)")
    print("=" * 90)
    print(f"{'Run Configuration':<36} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'LPIPS':<8} | {'CC_PSNR':<10} | {'# Gaussians':<10}")
    print("-" * 90)
    
    # Previous reference runs for comparison
    prev_baseline = ("Baseline (No PoseOpt, SH=3)", 16.76, 0.7410, 0.692, 15.65, 5228)
    prev_poseopt = ("PoseOpt (Continuous Se(3))", 20.89, 0.7932, 0.548, 19.42, 5228)
    prev_best = ("MCMC + Continuous App32 (Prev Best)", 23.50, 0.8251, 0.481, 21.84, 184512)
    
    for name, psnr, ssim, lpips, cc_psnr, gs in [prev_baseline, prev_poseopt, prev_best]:
        print(f"{name:<36} | {psnr:<10.2f} | {ssim:<8.4f} | {lpips:<8.3f} | {cc_psnr:<10.2f} | {gs:<10}")
    print("-" * 90)

    for r in runs:
        res = inspect_run(r)
        if not res:
            print(f"{r.name:<36} | (Training in progress...)")
            continue
        m = res["metrics"]
        psnr = m.get("psnr", 0.0)
        ssim = m.get("ssim", 0.0)
        lpips = m.get("lpips", 0.0)
        cc_psnr = m.get("cc_psnr", 0.0)
        num_gs = m.get("num_GS", 0)
        print(f"{res['run']:<36} | {psnr:<10.2f} | {ssim:<8.4f} | {lpips:<8.3f} | {cc_psnr:<10.2f} | {num_gs:<10}")
    print("=" * 90 + "\n")
