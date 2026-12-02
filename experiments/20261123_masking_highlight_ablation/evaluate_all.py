#!/usr/bin/env python3
"""Evaluate and compile results across all masking and highlight handling experiments."""
import json
import glob
from pathlib import Path
import numpy as np

def main():
    exp_dir = Path("experiments/20261123_masking_highlight_ablation")
    
    # Historical baselines
    results = [
        {
            "name": "Raw Baseline (No PoseOpt, SH=3)",
            "psnr": 16.76, "ssim": 0.7410, "lpips": 0.692, "cc_psnr": 15.65,
            "masked_psnr": 16.50, "num_gs": 5228,
            "chassis_mask": "No", "highlight_method": "None", "de_lit": "No"
        },
        {
            "name": "PoseOpt Continuous se(3)",
            "psnr": 20.89, "ssim": 0.7932, "lpips": 0.548, "cc_psnr": 19.42,
            "masked_psnr": 20.75, "num_gs": 5228,
            "chassis_mask": "No", "highlight_method": "None", "de_lit": "No"
        },
        {
            "name": "MCMC + App32 (Unmasked Baseline)",
            "psnr": 23.50, "ssim": 0.8251, "lpips": 0.481, "cc_psnr": 21.84,
            "masked_psnr": 23.42, "num_gs": 184512,
            "chassis_mask": "No", "highlight_method": "App MLP", "de_lit": "No"
        },
        {
            "name": "SunFaded Tuned (Unmasked Baseline)",
            "psnr": 22.98, "ssim": 0.7965, "lpips": 0.671, "cc_psnr": 22.40,
            "masked_psnr": 22.89, "num_gs": 300000,
            "chassis_mask": "No", "highlight_method": "SunFaded Active Shading", "de_lit": "Yes"
        },
    ]

    runs = [
        ("MCMC + App32 + Chassis Mask", exp_dir / "results_mcmc_chassis_mask", "Yes", "App MLP", "No"),
        ("MCMC + App32 + Chassis + Specular Mask", exp_dir / "results_mcmc_chassis_specular", "Yes", "Loss Mask (I>220)", "No"),
        ("Pure 3DGS (SH=1) + Chassis Mask", exp_dir / "results_mcmc_chassis_pure3dgs", "Yes", "None", "No"),
        ("Retinex Illum-Flattened + Chassis Mask", exp_dir / "results_retinex_chassis", "Yes", "2D Retinex Division", "Approx"),
        ("SunFaded Active Lighting + Chassis Mask", exp_dir / "results_sunfaded_chassis", "Yes", "SunFaded Active Shading", "Yes"),
        ("SunFaded + Chassis + Specular Mask", exp_dir / "results_sunfaded_chassis_specular", "Yes", "SunFaded + Loss Mask", "Yes"),
    ]

    for name, run_dir, c_mask, h_method, de_lit in runs:
        stat_files = sorted(
            glob.glob(str(run_dir / "stats" / "val_step*.json")),
            key=lambda p: int(Path(p).stem.split("step")[-1])
        )
        if stat_files:
            with open(stat_files[-1]) as f:
                d = json.load(f)
            results.append({
                "name": name,
                "psnr": d.get("psnr", 0.0),
                "ssim": d.get("ssim", 0.0),
                "lpips": d.get("lpips", 0.0),
                "cc_psnr": d.get("cc_psnr", 0.0),
                "masked_psnr": d.get("masked_psnr", d.get("psnr", 0.0)),
                "num_gs": d.get("num_GS", 0),
                "chassis_mask": c_mask,
                "highlight_method": h_method,
                "de_lit": de_lit,
            })
        else:
            print(f"Stats not yet available for: {name}")

    print("\n" + "=" * 115)
    print(f"{'Method / Configuration':<45} | {'PSNR':<6} | {'SSIM':<6} | {'LPIPS':<6} | {'CC_PSNR':<7} | {'MaskedPSNR':<10} | {'GS Count':<8}")
    print("=" * 115)
    for r in results:
        print(f"{r['name']:<45} | {r['psnr']:<6.2f} | {r['ssim']:<6.4f} | {r['lpips']:<6.3f} | {r['cc_psnr']:<7.2f} | {r['masked_psnr']:<10.2f} | {r['num_gs']:<8,}")
    print("=" * 115 + "\n")

if __name__ == "__main__":
    main()
