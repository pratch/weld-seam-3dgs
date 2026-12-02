# Seam detector: ungated (V0) vs gated (V4), all tables

Bold = better of V0 / V4 in each pair (higher recall, lower median / P95; median and P95 are judged separately).

Source: `results_summary.json` (cir1, held-out protocol, fused poses). Recall = share of the 1,014 in-view frames whose detected seam is within 5 mm of the pseudo ground truth; held-out = the 64 never-trained views; med / P95 = deviation over the detected frames only (so a detector that detects few frames can look good here).

- **V0 (ungated):** the IROS 1D detector unchanged, trusts every depth pixel and every detection.
- **V4 (gated):** same detector plus validity gates: depth window 55.5–94.5 mm (z_min 0.60), robot mask, 20 px border margin (NaN-border trim), >= 20 inliers, and a temporal jump check (> 12 mm from the median of neighbours with n < 65 -> discard). Thresholds were chosen on this run.

## Raw sensor

| Model / supervision | Recall V0 % | Recall V4 % | Δ (V4−V0) | Held-out V0 % | Held-out V4 % | V0 med / P95 mm | V4 med / P95 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw D405 RGB-D (Sensor Baseline) | 80.1 | **87.1** | +7.0 | 82.8 | **87.5** | 0.64 / 87.27 | **0.56** / **6.65** |

## 3DGS

| Model / supervision | Recall V0 % | Recall V4 % | Δ (V4−V0) | Held-out V0 % | Held-out V4 % | V0 med / P95 mm | V4 med / P95 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3DGS · RGB-only (λ=0) | **5.3** | 0.9 | -4.4 | **4.7** | 0.0 | **19.55** / 91.18 | 27.17 / **89.66** |
| 3DGS · +LiDAR Depth (λ=5, no RGB-D) | **41.7** | 35.5 | -6.2 | **46.9** | 34.4 | 5.8 / 75.02 | **4.8** / **62.44** |
| 3DGS · +LiDAR + Simple Normal (YOSO) | **49.6** | 40.3 | -9.3 | **43.8** | 39.1 | **4.86** / **81.01** | 5.03 / 88.3 |
| 3DGS · +D405 Depth (λ=2) | **58.4** | 44.8 | -13.6 | **56.2** | 42.2 | **2.07** / 102.31 | 3.63 / **101.96** |
| 3DGS · +D405 Depth (λ=20) | **79.8** | 69.9 | -9.9 | **79.7** | 70.3 | **0.72** / 111.09 | 0.73 / **81.35** |

## 2DGS

| Model / supervision | Recall V0 % | Recall V4 % | Δ (V4−V0) | Held-out V0 % | Held-out V4 % | V0 med / P95 mm | V4 med / P95 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2DGS · RGB-only (λ=0) | **7.7** | 6.8 | -0.9 | **10.9** | 7.8 | **31.23** / 85.59 | 41.96 / **68.3** |
| 2DGS · +LiDAR Depth (λ=5, no RGB-D) | **49.4** | 42.0 | -7.4 | **53.1** | 46.9 | 4.94 / 66.94 | **4.55** / **45.81** |
| 2DGS · +LiDAR + Simple Normal (YOSO) | **55.5** | 51.8 | -3.7 | **59.4** | 53.1 | 4.18 / 66.76 | **4.09** / **57.0** |
| 2DGS · +D405 Depth (λ=2) | **59.0** | 39.6 | -19.4 | **57.8** | 40.6 | **1.66** / **82.37** | 15.86 / 109.06 |
| 2DGS · +D405 Depth (λ=20) | **74.1** | 68.4 | -5.7 | **76.6** | 67.2 | **0.85** / 78.52 | 0.93 / **71.17** |

## PGSR (official trainer)

| Model / supervision | Recall V0 % | Recall V4 % | Δ (V4−V0) | Held-out V0 % | Held-out V4 % | V0 med / P95 mm | V4 med / P95 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| PGSR (Official) · RGB-only (λ=0) | **41.5** | 37.8 | -3.7 | **48.4** | 39.1 | **2.14** / **68.9** | 2.17 / 98.68 |
| PGSR (Official) · +LiDAR Depth (λ=5, Baseline) | **68.0** | 67.5 | -0.5 | **71.9** | 65.6 | 1.6 / 76.55 | **1.54** / **53.42** |
| PGSR + LiDAR + Simple Raw Cosine Normal (YOSO) | 69.7 | **70.5** | +0.8 | 73.4 | **79.7** | 1.71 / 80.44 | **1.5** / **38.26** |
| PGSR + LiDAR + Simple Raw Cosine Normal (StableNormal) | 67.4 | **70.3** | +2.9 | 67.2 | 67.2 | 1.77 / 80.85 | **1.46** / **53.94** |
| PGSR + LiDAR + Idea 2 (YOSO-Normal Prior) | 67.6 | **73.4** | +5.8 | 70.3 | **78.1** | 1.67 / 71.04 | **1.4** / **16.8** |
| PGSR (Official) · +D405 Depth (λ=20) | 82.6 | **83.0** | +0.4 | **82.8** | 81.2 | **0.62** / 69.53 | 0.63 / **29.67** |

## PGSR other variants

| Model / supervision | Recall V0 % | Recall V4 % | Δ (V4−V0) | Held-out V0 % | Held-out V4 % | V0 med / P95 mm | V4 med / P95 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| PGSR + LiDAR + Idea 1 (Glare-Masked LNCC) | 67.0 | **69.6** | +2.6 | **67.2** | 65.6 | 1.78 / 74.6 | **1.47** / **32.3** |
| PGSR + LiDAR + Idea 3 (Near-Field LED PS) | **68.2** | 67.8 | -0.4 | 67.2 | **70.3** | 1.62 / 70.76 | **1.58** / **36.6** |
| PGSR + LiDAR + Ideas 1+2+3 Combined | 65.7 | **70.1** | +4.4 | 68.8 | **71.9** | 1.77 / 69.19 | **1.63** / **41.15** |

## Legacy buggy PGSR (not for paper)

| Model / supervision | Recall V0 % | Recall V4 % | Δ (V4−V0) | Held-out V0 % | Held-out V4 % | V0 med / P95 mm | V4 med / P95 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| PGSR · RGB-only (λ=0) | 0.0 | 0.0 | +0.0 | 0.0 | 0.0 | None / None | None / None |
| PGSR · +D405 Depth (λ=20) | 78.4 | **81.9** | +3.5 | **85.9** | 82.8 | 0.62 / 92.88 | **0.42** / **4.09** |

## Summary

- Cells where V4 > V0: 3, V4 < V0: 10 (of 13 paper cells).
- V4 helps: raw RGB-D (+7.0), PGSR LiDAR + normal (+0.8), PGSR RGB-D (+0.4). V4 hurts: every no-depth and sparse-LiDAR 3DGS/2DGS cell, and 3DGS/2DGS with RGB-D (−9.9, −5.7).
- **Ranking changes:** under V0, official PGSR + RGB-D (82.6%) beats raw RGB-D (80.1%); under V4 raw RGB-D (87.1%) beats it (83.0%). The 'PGSR is close to raw' vs 'PGSR beats raw' message depends on the detector.
- Under V4, 3DGS/2DGS with RGB-D have recall ~69% but P95 of 71–81 mm; under V0 they have 74–80% recall. The gates remove some true detections of 3DGS/2DGS together with their false ones.
- Gates were developed by inspecting failures on this run; no second bag has been tested.

## Which to put in the paper

- **V4 only:** higher numbers for the sensor baseline and PGSR, but needs a paragraph defending the thresholds, and lowers the 3DGS/2DGS rows.
- **V0 only:** no tuned thresholds, simplest to explain, but the raw RGB-D baseline is penalized by detector failures (left-border cliffs, background) unrelated to reconstruction.
- **Both (two recall columns):** most honest; shows the conclusion that PGSR is competitive with raw depth holds under either detector, while 3DGS/2DGS are consistently weaker. Costs one extra column per table.