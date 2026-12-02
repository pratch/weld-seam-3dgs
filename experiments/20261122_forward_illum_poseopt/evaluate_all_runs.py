#!/usr/bin/env python3
import json
import os
import glob
import re
from pathlib import Path
try:
    import torch
except ImportError:
    torch = None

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
    
    # Check for ckpt to inspect pose_opt if present
    pose_info = None
    ckpts = sorted(glob.glob(str(run_path / "ckpts" / "ckpt_*.pt")), key=get_step_num)
    if ckpts and torch is not None:
        try:
            ckpt_data = torch.load(ckpts[-1], map_location="cpu")
            if "pose_adjust" in ckpt_data and ckpt_data["pose_adjust"] is not None:
                weights = ckpt_data["pose_adjust"]["embeds.weight"]
                trans = weights[:, :3]
                trans_mags = torch.norm(trans, dim=-1) * 1000.0 # in mm
                pose_info = {
                    "mean_trans_mm": float(trans_mags.mean()),
                    "max_trans_mm": float(trans_mags.max()),
                    "mean_tx_mm": float(trans[:, 0].mean() * 1000.0),
                    "mean_ty_mm": float(trans[:, 1].mean() * 1000.0),
                    "mean_tz_mm": float(trans[:, 2].mean() * 1000.0),
                }
        except Exception as e:
            pose_info = {"error": str(e)}

    return {
        "run": run_path.name,
        "eval_file": Path(last_stats).name,
        "metrics": data,
        "pose_info": pose_info,
    }

if __name__ == "__main__":
    base_dir = Path(__file__).parent.resolve()
    runs = sorted(list(base_dir.glob("results_*")))
    print(f"{'Run Name':<32} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'LPIPS':<8} | {'CC_PSNR':<10} | {'# GS':<10}")
    print("-" * 88)
    for r in runs:
        res = inspect_run(r)
        if res and "metrics" in res:
            m = res["metrics"]
            psnr = m.get("psnr", 0.0)
            ssim = m.get("ssim", 0.0)
            lpips = m.get("lpips", 0.0)
            cc_psnr = m.get("cc_psnr", 0.0)
            num_gs = m.get("num_GS", 0)
            print(f"{res['run']:<32} | {psnr:<10.3f} | {ssim:<8.4f} | {lpips:<8.4f} | {cc_psnr:<10.3f} | {num_gs:<10}")
            if res.get("pose_info") and "mean_trans_mm" in res["pose_info"]:
                pi = res["pose_info"]
                print(f"   -> Pose Opt: mean|t|={pi['mean_trans_mm']:.2f}mm, max|t|={pi['max_trans_mm']:.2f}mm, mean[tx,ty,tz]=[{pi['mean_tx_mm']:.2f}, {pi['mean_ty_mm']:.2f}, {pi['mean_tz_mm']:.2f}] mm")
