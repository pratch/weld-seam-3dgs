# Rendered-Depth Seam Detection, 3D Oracle & Evaluation

This document covers **Stage 5** of the pipeline: extracting weld-seam centerlines from rendered Gaussian depth maps using the **V4** detector, building the **3D weld-plane pseudo-GT oracle**, evaluating with the **row-wise seam metric**, and stabilizing RGB-D-free detections via **edge-gated 2D-ridge fusion**.

---

## 1. Seam Detector on Rendered Depth (`V0 → V4`)

We run the depth-based 1D seam detector from the original IROS 2026 paper (`doc/iros_paper/PAPER_1D_SEAM_DETECTION_PIPELINE.md`) directly on rendered depth maps:
1. RANSAC dominant-plane fit + Rodrigues tilt alignment,
2. Row-wise 2nd-order polynomial detrending (stride 2 rows),
3. Adaptive Gaussian matched filter + sub-pixel peak refinement,
4. 2D RANSAC + Total Least Squares (SVD) centerline fit.

### Why `V4`? (Failure Taxonomy Audit)
Auditing all 1,016 `cir1` frames (`experiments/20261127_cir1_seam_failure_taxonomy/`) showed that **81.8% of missed frames** and nearly all large error spikes (`P95 = 78–94 mm`) were caused by overly loose/rigid detector gates rather than missing 3D geometry. Changing **only five gates** (`V0 → V4`, zero GS retraining) slashes P95 error by up to **20×**:

| Gate | Original (`V0`) | Updated (`V4`) | Why |
| :--- | :---: | :---: | :--- |
| Min depth clip `z_min` | `70 mm` | `58–60 mm` | Prevents clipping 45–82% of pixels when camera pitches to `65 mm` standoff. |
| Border margin `edge_ignore` | `46–70 px` | `20 px` | Recovers seams near image edges. |
| Detrending span | Full row | Valid depth span (D405/PGSR) | Stops left stereo blind-zone cliffs (`u < 85 px`) from warping the polynomial fit. |
| Min RANSAC inliers | `2` | `≥ 20` | Eliminates 96% (`22/23`) of out-of-ROI background-noise hallucinations. |
| Temporal jump gate | None | Reject `> 12 mm` vs. 5-frame median | Suppresses isolated single-frame outlier spikes. |

---

## 2. 3D Weld-Plane Pseudo-GT Oracle

Single-frame raw D405 depth cannot serve as ground truth on its own because it drops out in the left stereo blind zone (`u < 85 px`, 90% of D405's misses) and jumps onto LED glare. Instead, we build a physical 3D reference (`experiments/20261127_cir1_seam_failure_taxonomy/analyze_failures.py`):

1. Select seam inliers where **Raw D405**, **PGSR**, and **2DGS-MCMC** all agree within **2.5 mm** (15,770 inliers across 615 consensus frames).
2. Lift these consensus inliers into 3D world space using the fused poses and fit a **circumferential weld plane and circle** (`R = 1.224 m`, `0.69 mm` out-of-plane SVD residual, `0.39 mm` median accuracy).
3. Project this 3D circle back into every camera frame to obtain a continuous expected seam line and offset—even on frames where individual detectors fail. Frames where the oracle is out of view or unreliable are excluded, leaving **982 scored in-view frames** (62 held-out).

---

## 3. Row-Wise Seam Metric & Benchmark Results

In `experiments/20261202_rowwise_seam_metric/`, each detected line is scored by the **mean row-wise lateral error** over all image rows covered by the detected segment:
$$e_{\mathrm{row}} = \frac{1}{|R|} \sum_{r \in R} \big|u_{\mathrm{det}}(r) - u_{\mathrm{oracle}}(r)\big| \cdot \frac{d_{\mathrm{standoff}}}{f_x}$$
A frame is counted as a hit (**Recall**) if $e_{\mathrm{row}} \le 5\text{ mm}$.

### Full `3 × 4` Supervision Matrix (V4 Detector, Row-Wise Metric, 982 Scored Frames)

| Method & Supervision | Recall % ↑ | Held-Out % ↑ | Median (mm) ↓ | P95 (mm) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Raw RGB-D (Hardware D405 baseline) | 90.6 | 91.9 | 0.48 | 3.23 |
| 2D Ridge Detector (RGB-only, nominal $z$) | 77.3* | 77.4* | 2.91* | 60.95* |
| *RGB-D depth supervision (`λ_d = 20`)* | | | | |
| 3DGS + RGB-D | 71.6 | 72.6 | 0.67 | 91.98 |
| 2DGS + RGB-D | 69.0 | 72.6 | 0.82 | 73.88 |
| **PGSR + RGB-D** | **85.1** | **82.3** | **0.56** | **28.41** |
| *LiDAR + YOSO Normal Prior (no RGB-D)* | | | | |
| 3DGS + LiDAR + Normal | 41.3 | 38.7 | 4.88 | 85.35 |
| 2DGS + LiDAR + Normal | 51.6 | 58.1 | 3.99 | 58.39 |
| **PGSR + LiDAR + Normal (ours)** | **69.2** | **82.3** | **1.62** | **37.70** |

*(\*2D ridge row is per-frame scalar offset; row-wise scores shift all other cells by ≤ 2 points with identical rankings. Under RGB-only `λ=0`, recall is 0.2% / 8.1% / 39.8% for 3DGS / 2DGS / PGSR.)*

---

## 4. Stability Analysis & Hybrid 2D-Ridge Fusion

In `experiments/20261202_seam_stability_and_hybrid_ridge/`, auditing frame-to-frame stability revealed complementary failure modes between RGB-only **2D ridge** and **RGB-D-free PGSR**:
* **2D ridge** is always detected (100%) and smooth in the middle of the image (`92%` accurate for `u ∈ [200, 440] px`), but collapses near the **right edge** (`18%` accurate for `u ≥ 560 px`, `61 mm` P95).
* **PGSR + LiDAR + Normal** is strong near the right edge (`91–100%` accurate for `u ≥ 440 px`), but has `11.6%` no-detection frames and noisier line orientation (`11.4°` P90 angle jitter).
* **Edge-gated fusion** (use 2D ridge in the middle, re-search ridge around PGSR only when PGSR detects the seam near the right edge `u ≥ 480–560 px`, zero RGB-D): reaches **82.8–84.3% recall**, **2.3–2.6 mm median**, **11.5–14.8 mm P95**, **100% detected**, and ridge-smooth orientation (`2.8°` P90). *(Note: threshold chosen on `cir1`; needs validation on a second bag before reporting as a main result.)*

---

## 5. Code Reference

| Script | Role |
| :--- | :--- |
| `experiments/20261127_cir1_seam_failure_taxonomy/analyze_failures.py` | Builds the 3D weld-plane oracle & runs V0–V4 taxonomy audit |
| `experiments/20261202_rowwise_seam_metric/rowwise_metric.py` | Computes row-wise seam error, recall, angle error, and paper tables |
| `experiments/20261202_seam_stability_and_hybrid_ridge/analyze_stability_and_hybrid.py` | Temporal stability, angle jitter, and hybrid 2D-ridge fusion analysis |
| `experiments/20261202_seam_stability_and_hybrid_ridge/fuse_ridge_with_ours.py` | Edge-gated fusion grid & disagreement diagnostics |
