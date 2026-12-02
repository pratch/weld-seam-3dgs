# Experiment: `20261127_cir1_seam_failure_taxonomy` — 1D Weld Seam Failure & Disagreement Taxonomy

## 1. Objective & Hypothesis
* **Objective:** Audit all **1,016** `cir1` frames to determine why the unmodified IROS 2026 1D weld seam detector ([seam_signal_processor.py](file:///ist-nas/users/pratchp/projects/robotics/doc/papers/seam_tracking_system/seam_signal_processor.py)) occasionally misses or disagrees (`P95 = 40.95 mm`) across **GT D405**, **PGSR (Ray-Plane)**, and **2DGS-MCMC (Mean)**.
* **Hypothesis:** Most misses and large spikes stem from **FOV border / detector gates** (`edge_ignore = 46–70 px`, `z_min = 70 mm`, `min_inliers = 2`) and **raw D405 stereo blind zones (`u < 85 px`)**, rather than missing 3D Gaussian geometry.

---

## 2. Dataset & 3D Weld-Plane Oracle
* **Dataset:** `data/hero_map_bags/livox_record_cir119700101_002240` (`1,016` undistorted `640×480` frames, `depth_scale = 0.972456`, 64 held-out views).
* **3D Weld-Plane Oracle (`0.39 mm` median accuracy):** Lifted 15,770 3-way consensus seam inliers (`615` frames) into 3D world space (`R = 1.224 m` cylinder, `0.69 mm` out-of-plane SVD residual) to arbitrate every frame independently of single-frame sensor noise.
* **Full Video (1,016 frames):** [cir1_oracle_seam.mp4](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_seam_failure_taxonomy/cir1_oracle_seam.mp4)

![3D Weld-Plane Oracle Strip](figures/fig0_oracle_seam_strip.jpg)

---

## 3. Configuration, Code & Execution
* **Scripts:** [analyze_failures.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_seam_failure_taxonomy/analyze_failures.py) · [generate_figures.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_seam_failure_taxonomy/generate_figures.py) · [render_oracle_video.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_seam_failure_taxonomy/render_oracle_video.py) · [export_oracle_to_viewer.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_seam_failure_taxonomy/export_oracle_to_viewer.py)
* **Data Outputs:** [failure_taxonomy_summary.json](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_seam_failure_taxonomy/failure_taxonomy_summary.json) · [per_frame_audit.json](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_seam_failure_taxonomy/per_frame_audit.json) · [oracle_seam.json](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261125_cir1_fused_pose_3dgs/viewer_export/oracle_seam.json)

```bash
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261127_cir1_seam_failure_taxonomy/analyze_failures.py
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261127_cir1_seam_failure_taxonomy/generate_figures.py
python3 experiments/20261127_cir1_seam_failure_taxonomy/render_oracle_video.py
```

---

## 4. Key Results & Visual Diagnostics

### 4.1 Why PGSR Missed 33 Frames (`pgsr is None`)
**81.8% (`27 / 33`)** of PGSR's missed frames are caused by detector gates or left-border cliff detrending — not missing seam geometry:

| Root Cause | Frames (`/33`) | Representative Indices | Mechanism | Recovered by Detector Fix? |
|---|---:|---|---|---:|
| **A1: Border `edge_ignore` (`46–70 px`)** | **4 (12%)** | `182, 466, 558, 672` | Seam near border (`u < 60` or `> 580 px`); ignored by matched filter | **3 / 4** |
| **A2: Hard `z_min = 70 mm` Clip** | **11 (33%)** | `401..405, 651..659, 808..815` | Camera pitches closer (`64.6–69.4 mm`), clipping 45–82% of pixels | **11 / 11 (100%)** |
| **A3: Left Stereo Blind-Zone Cliff** | **13 (39%)** | `161..162, 183..191, 241..243` | Unsupervised `u < 85 px` forms `< 58 mm` cliff that warps full-row `polyfit` | **10 / 13 (77%)** |
| **A4: True PGSR Tear / Glare Floater** | **5 (15%)** | `267` (tear), `399` (glare) | Mid-plate tear (`idx 267`) or intense LED glare floater (`2DGS` stays clean on `267`) | **3 / 5** |

![PGSR Missed Frames Taxonomy](figures/fig1_pgsr_missed_frames.jpg)

---

### 4.2 Disagreements (`> 5 mm`) & D405 Dropout Recovery (`50` Frames)
* **D405's 50 missed frames:** **90% (`45/50`)** occur when the weld enters D405's permanent left stereo baseline blind zone (`u < 85 px`, `raw == 0`). Multi-view **2DGS-MCMC bridges this blind zone to track the true seam on `42/50 (84%)`** (`PGSR`: `30/50 = 60%`).
* **Large Disagreements (`|Δ| > 5 mm`):** **48%** happen when the seam exits the paper's `[46, 594] px` ROI (chiefly the 67-frame turnaround apex `[490..556]`, where `min_inliers = 2` forces every method to fit background noise). Inside the valid ROI, **2DGS-MCMC is closer to the true 3D seam than raw D405 on 36% of disagreement frames** (e.g., `[972..979]`, where D405 jumps `23 mm` onto central LED glare).
* **Genuine GS degradation windows:** Confined to **`5.4%`** of in-ROI frames for **2DGS-MCMC** (mainly ultra-close `65 mm` standoff + bag drops in `[626..661]`) and **`11.9%`** for **PGSR** (left border cliffs `[157..191]`, LED glare `[384..410, 794..824]`, and an unmasked dangling conduit hose in bottom-right `[680..687, 942..979]`).

![D405 vs PGSR vs 2DGS Disagreements](figures/fig2_d405_vs_pgsr_disagreements.jpg)

---

### 4.3 Training-Free Detector Fix (`V0 → V4` Across All 1,016 Frames)
Lowering `z_min` (`70 → 58 mm`), shrinking `edge_ignore` (`46–70 → 20 px`), trimming border cliffs, and adding `min_inliers ≥ 20` + a 5-frame jump gate (`V4`) eliminates **96% (`22/23`)** of out-of-ROI hallucinations without retraining any GS model:

| Depth Source & Variant | True Seam Recall (`/1014`, `≤5 mm`) ↑ | False Jumps ↓ | Out-of-ROI Hallucinations (`/23`) ↓ | Median `\|Err vs Oracle\|` ↓ | **P95 `\|Err vs Oracle\|` ↓** |
|---|---:|---:|---:|---:|---:|
| **GT D405 · `V0` (Original Paper)** | 80.0% | 154 | 21 / 23 | 0.61 mm | 85.79 mm |
| **GT D405 · `V4` (Fixed Detector)** | **87.2%** | **71** | **10 / 23** | **0.51 mm** | **7.33 mm** |
| **PGSR Ray-Plane · `V0` (Original)** | 78.0% | 191 | 23 / 23 | 0.64 mm | 93.60 mm |
| **PGSR Ray-Plane · `V3` (No Gate)** | **86.3%** | 138 | 23 / 23 | 0.53 mm | 53.98 mm |
| **PGSR Ray-Plane · `V4` (Fixed)** | 81.9% | **37** | **1 / 23** | **0.42 mm** | **4.09 mm** |
| **2DGS-MCMC · `V0` (Original)** | 82.9% | 152 | 23 / 23 | 0.91 mm | 77.97 mm |
| **2DGS-MCMC · `V4` (Fixed)** | **93.2%** *(V2: 94.3%)* | **15** | **1 / 23** | **0.75 mm** | **2.82 mm** |

![Trajectory Seam Timeline & V4 Improvement](figures/fig3_trajectory_timeline_seams.png)

---

## 5. Key Takeaways & Next Steps
1. **Detector fixes (`V4`) slash 3D P95 seam error `23×–28×`** (`93.6 → 4.09 mm` on PGSR; `78.0 → 2.82 mm` on 2DGS-MCMC) with zero GS retraining.
2. **2DGS-MCMC is more geometrically robust than PGSR at FOV boundaries** (`5.4%` vs. `11.9%` degraded frames), smoothly bridging D405's left stereo blind zone (`84%` recovery).
3. **Next GS fixes:** Mask the dynamic bottom-right umbilical conduit (`[942..979]`), prune low-support PGSR border floaters, or extract the seam crest directly in **3D world space** on the global mesh/surfel cloud to bypass 2D FOV limits entirely.
