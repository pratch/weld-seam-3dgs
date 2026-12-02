| Method | Depth Input | Build Time (s) ↓ | Render FPS ↑ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE (mm) ↓ | Oracle-Aligned MAE (mm) ↓ | Seam Det. (%) ↑ | Seam Med. `|Δ|` (mm) ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple SHARP (1-view, native zero-shot metric) | No (RGB) | 4.016 | 648.0 | 17.79 | 0.620 | 0.398 | **954.55** | 2.09 | 0.0% | — |
| Apple SHARP (2-view straddling + RGB-Pose scale) | No (RGB) | 5.690 | 858.3 | 20.03 | 0.700 | 0.351 | **135.38** | 1.86 | 14.1% | 30.92 |
| Apple SHARP (1-view + 75.3mm Standoff Prior) | 73.4mm CAD Prior | 4.016 | 648.0 | 17.79 | 0.620 | 0.398 | **2.47** | 2.09 | 92.2% | 35.17 |
| VGGT-1B -> 2DGS (k=4 RGB, naive baseline Sim3) | No (RGB) | 0.207 | 299.9 | 21.90 | 0.756 | 0.406 | **994.31** | 4.51 | 12.5% | 26.91 |
| VGGT-1B -> 2DGS (k=4 RGB, focal+pose calibrated) | No (RGB) | 0.207 | 350.3 | 22.02 | 0.774 | 0.400 | **621.45** | 4.54 | 26.6% | 34.16 |
| VGGT-1B -> 2DGS (k=8 RGB ±6f, focal+pose calibrated) | No (RGB) | 0.397 | 359.4 | 21.28 | 0.756 | 0.479 | **1382.72** | 5.80 | 9.4% | 50.40 |
| VGGT-1B -> 2DGS (k=4 + 75.3mm Standoff Prior) | 73.4mm CAD Prior | 0.207 | 350.3 | 22.02 | 0.774 | 0.400 | **5.02** | 4.54 | 85.9% | 27.46 |
| 0-Step Online RGB-D 2DGS (k=2 raw neighbors) | Yes (D405) | 0.011 | 475.0 | 16.57 | 0.646 | 0.524 | **0.43** | 0.32 | 96.9% | 0.38 |
| 0-Step Online RGB-D 2DGS (k=4 bilateral-denoised) | Yes (D405) | 0.016 | 494.0 | 16.44 | 0.624 | 0.565 | **0.50** | 0.36 | 96.9% | 0.32 |
| 0-Step Global RGB-D 2DGS Map (952 train views, 300k cap) | Yes (D405) | 1.518 | 522.7 | 14.28 | 0.637 | 0.718 | **1.25** | 0.91 | 95.3% | 0.48 |
| Warm-Started 2DGS (0-Step Normal Init + 300 steps) | Yes (D405) | 4.845 | 638.1 | 15.37 | 0.703 | 0.669 | **0.86** | 0.69 | 98.4% | 0.54 |
| Warm-Started 2DGS (0-Step Normal Init + 750 steps) | Yes (D405) | 8.340 | 628.3 | 16.27 | 0.750 | 0.633 | **0.71** | 0.58 | 96.9% | 0.69 |
| Hybrid Warm-Start + MCMC 2DGS (500 steps) | Yes (D405) | 7.363 | 616.1 | 15.80 | 0.725 | 0.655 | **0.70** | 0.59 | 98.4% | 0.67 |
| Fast 2DGS-MCMC (100 steps) | Yes (D405) | 2.696 | 151.6 | 16.15 | 0.781 | 0.603 | **2.79** | 1.09 | 90.6% | 3.35 |
| Fast 2DGS-MCMC (300 steps) | Yes (D405) | 5.881 | 140.6 | 17.48 | 0.791 | 0.587 | **1.53** | 0.84 | 96.9% | 2.96 |
| Fast 2DGS-MCMC (750 steps) | Yes (D405) | 14.995 | 138.8 | 19.14 | 0.800 | 0.568 | **1.03** | 0.74 | 96.9% | 1.72 |
| Fast 2DGS-MCMC (1500 steps) | Yes (D405) | 31.183 | 106.6 | 20.14 | 0.803 | 0.556 | **0.97** | 0.76 | 96.9% | 1.38 |
| Fast 2DGS-MCMC (3000 steps) | Yes (D405) | 74.613 | 102.4 | 21.36 | 0.809 | 0.544 | **0.79** | 0.69 | 100.0% | 1.43 |
| 2DGS-MCMC Reference (15,000 steps) | Yes (D405) | 328.268 | 98.6 | 23.08 | 0.817 | 0.523 | **0.52** | 0.50 | 96.9% | 0.58 |
| PGSR Reference (15,000 steps, x10 scene) | Yes (D405) | 1140.000 | 85.0 | 21.30 | 0.803 | 0.468 | **1.45** | 1.45 | 98.4% | 0.61 |
| Vanilla 3DGS Reference (15,000 steps, no depth sup.) | No (RGB) | 310.000 | 220.0 | 25.05 | 0.869 | 0.341 | **18.69** | — | 68.8% | 15.93 |
