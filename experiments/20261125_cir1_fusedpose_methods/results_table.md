| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Sharpness vs GT ↑ | Texture vs GT ↑ | Depth MAE (mm) ↓ |
|---|---|---|---|---|---|---|
| 3DGS (vanilla, SH3, MCMC) | 25.05 | 0.868 | 0.341 | 0.51 | 0.45 | 18.69 |
| 2DGS, gsplat official (depth 2, compact 744k) | 24.88 | 0.876 | 0.293 | 0.55 | 0.53 | 0.91 |
| 2DGS, gsplat official (depth 2, default 4.6M) | 24.72 | 0.875 | 0.258 | 0.59 | 0.54 | 2.75 |
| 2DGS, gsplat official (no depth sup., 4.4M) | 23.33 | 0.841 | 0.343 | 0.42 | 0.43 | 16.60 |
| PGSR (planar, depth 20, multi-view) | 21.30 | 0.803 | 0.468 | 0.42 | 0.39 | 1.45 |
| 2DGS, legacy MCMC cap 300k (buggy 11mm init) | 23.08 | 0.816 | 0.523 | 0.12 | 0.07 | 0.52 |
| 2DGS, legacy recipe (buggy init + unbounded) | 19.77 | 0.785 | 0.529 | 0.41 | 0.39 | 8.21 |
| SunFaded (neural active-light shading) | 22.18 | 0.813 | 0.536 | 0.08 | 0.03 | 60.26 |
