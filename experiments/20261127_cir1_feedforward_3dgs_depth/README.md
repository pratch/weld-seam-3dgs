# Experiment: `20261127_cir1_feedforward_3dgs_depth` — Feedforward 3DGS vs. Fast Online 2DGS Depth Benchmark

## 1. Objective & Hypothesis
* **Objective:** Test whether recent CVPR/ECCV feedforward 3DGS / geometry foundation models (**Apple SHARP `ml-sharp`**, **Meta VGGT-1B**) can rapidly reconstruct **sub-millimeter weld depth** from `cir1` video, and map the speed-vs-depth Pareto frontier against **0-step online posed RGB-D surfels** and **warm-started 2DGS-MCMC**.
* **Hypothesis:** RGB-only feedforward networks will achieve sharp novel-view RGB in `< 0.5 s` but fail on millimeter weld geometry due to `7.3 cm` macro scale illusion and camera-locked LED glare (`0 px` disparity), whereas **0-step posed RGB-D surfel splatting (`< 20 ms`)** and **normal-warm-started 2DGS (`~5–7 s`)** will preserve sub-millimeter weld relief.

---

## 2. Dataset & Evaluation Protocol
* **Dataset:** `cir1` (`data/cir1_fused`: `952` training pool frames, **`64` held-out test views** every 16th frame, `mask_robot_undistorted.png`, `depth_scale = 0.972456`). Feedforward / local-window methods observe only adjacent training views (`t±1..t±6`), never held-out views.
* **Literature Context (2024–2026):**
  * *Monocular / Multi-View Feedforward RGB:* **MVSplat** (ECCV'24), **DepthSplat** (CVPR'25), **VGGT** (CVPR'25 Best Paper), **AnySplat** (TOG'25), **Apple SHARP** — fast (`0.2–4 s`), but rely on consumer-scale ViT priors (`0.5–50 m`) and photometric matching that locks onto stationary camera-mounted LED reflections.
  * *Online Posed RGB-D Surfel Splatting:* **SplaTAM / MonoGS** (CVPR'24), **GSPrior** (CVPR'26) — anchor directly to active depth + odometry, healing single-frame stereo dropouts across views.

---

## 3. Configuration, Code & Execution
* **Scripts (`scripts/`):** [run_feedforward_models.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_feedforward_3dgs_depth/scripts/run_feedforward_models.py) · [run_zero_step_rgbd_2dgs.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_feedforward_3dgs_depth/scripts/run_zero_step_rgbd_2dgs.py) · [run_fast_2dgs_sweep.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_feedforward_3dgs_depth/scripts/run_fast_2dgs_sweep.py) · [run_warmstart_2dgs.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_feedforward_3dgs_depth/scripts/run_warmstart_2dgs.py) · [evaluate_and_plot_all.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_feedforward_3dgs_depth/scripts/evaluate_and_plot_all.py)
* **Full 21-Row Metrics:** [results_table.md](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_feedforward_3dgs_depth/results_table.md) · [results_summary.json](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_feedforward_3dgs_depth/results_summary.json)

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 CUDA_HOME=/usr/local/cuda-11.8
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261127_cir1_feedforward_3dgs_depth/scripts/run_zero_step_rgbd_2dgs.py
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261127_cir1_feedforward_3dgs_depth/scripts/run_fast_2dgs_sweep.py
/ist-nas/users/pratchp/conda_envs/sharp/bin/python  experiments/20261127_cir1_feedforward_3dgs_depth/scripts/run_feedforward_models.py
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261127_cir1_feedforward_3dgs_depth/scripts/run_warmstart_2dgs.py
/ist-nas/users/pratchp/conda_envs/gsplat/bin/python experiments/20261127_cir1_feedforward_3dgs_depth/scripts/evaluate_and_plot_all.py
```

---

## 4. Key Results (`64` Held-Out Views)
*(GT D405 Seam Baseline on Held-Out 64: `96.9%` detected, `0.00 mm` ref.)*

| Method | Depth Input | Build Time ↓ | Render FPS ↑ | RGB PSNR ↑ | Depth MAE ↓ | Oracle-Scaled MAE ↓ | Seam Det. ↑ | Seam `\|Δ\|` ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **Apple SHARP (`ml-sharp`, zero-shot)** | RGB only | `4.02 s` | 648 | 17.79 dB | `954.6 mm` | 2.09 mm | 0.0% | — |
| **Meta VGGT-1B → 2DGS (`k=4` posed RGB)** | RGB only | **`0.21 s`** | 350 | **22.02 dB** | `621.5 mm` | 4.54 mm | 26.6% | `34.16 mm` |
| **Apple SHARP + `73.4 mm` Standoff Prior** | Prior | `4.02 s` | 648 | 17.79 dB | `2.47 mm` | 2.09 mm | 92.2% | `35.17 mm` |
| **Meta VGGT-1B + `73.4 mm` Standoff Prior** | Prior | **`0.21 s`** | 350 | **22.02 dB** | `5.02 mm` | 4.54 mm | 85.9% | `27.46 mm` |
| **0-Step Online RGB-D 2DGS (`k=4` local)** | D405 | **`0.016 s` (62 Hz)** | 494 | 16.44 dB | **`0.50 mm`** | **`0.36 mm`** | 96.9% | **`0.32 mm`** |
| **0-Step Global RGB-D 2DGS (`952` views)** | D405 | **`1.52 s`** | 523 | 14.28 dB | `1.25 mm` | 0.91 mm | 95.3% | **`0.48 mm`** |
| **Warm-Started 2DGS (`Normal Init, 300 st`)** | D405 | **`4.85 s`** | 638 | 15.37 dB | **`0.86 mm`** | 0.69 mm | **98.4%** | **`0.54 mm`** |
| **Hybrid Warm-Start + MCMC (`500 steps`)** | D405 | **`7.36 s`** | 616 | 15.80 dB | **`0.70 mm`** | 0.59 mm | **98.4%** | **`0.67 mm`** |
| **Fast 2DGS-MCMC (`1,500 steps`, rand init)** | D405 | `31.2 s` | 107 | 20.14 dB | `0.97 mm` | 0.76 mm | 96.9% | `1.38 mm` |
| **Offline 2DGS-MCMC (`15,000 steps`)** | D405 | `328 s` | 99 | **23.08 dB** | **`0.52 mm`** | 0.50 mm | 96.9% | `0.58 mm` |
| **Offline PGSR (`15,000 steps`, `×10`)** | D405 | `1,140 s` | 85 | 21.30 dB | `1.45 mm` | 1.45 mm | **98.4%** | `0.61 mm` |

![Speed vs Depth MAE & Seam Accuracy Pareto](figures/speed_vs_depth_pareto.png)

### Held-Out RGB & Metric Depth (`65–86 mm` Turbo) Render Concat
Notice how **VGGT-1B** and **SHARP** produce crisp RGB copies (`20–22 dB`) yet erase the weld bead (`SHARP`) or hallucinate an `8 mm` red bulge right over the LED glare (`VGGT`), whereas **0-Step (`16 ms`)** and **Warm-Started 2DGS (`7.4 s`)** recover the true sub-mm weld profile:

![Feedforward vs Fast 2DGS RGB & Depth Montage](figures/feedforward_vs_fast2dgs_montage.jpg)

---

## 5. Key Takeaways & Next Steps
1. **Feedforward RGB-only 3DGS (`SHARP`, `VGGT-1B`) fails on millimeter weld depth — even with oracle standoff scaling (`27–35 mm` seam error):** Macro steel triggers a `~1 m` depth illusion + 0-disparity LED glare lock, and ViT patch priors hallucinate depth steps on glare/rust rather than the `1.5 mm` weld crown.
2. **0-Step Online Posed RGB-D 2DGS (`16 ms`, `62 Hz`) hits `0.50 mm` Depth MAE & `0.32 mm` seam error** (`1.52 s` for a full 952-view global map at `1.25 mm` MAE — `750×` faster than PGSR).
3. **Analytical normal warm-starting speeds up global sub-mm 2DGS by `45×–68×`:** Reaches `0.70–0.86 mm` Depth MAE & `98.4%` seam detection in **`4.8–7.4 s`** (vs. `328 s` for 15k-step 2DGS-MCMC).
4. **Recommended Jetson Orin NX Pipeline:** Run a **4-keyframe 0-Step RGB-D 2DGS ring buffer (`30–60 Hz`)** for live seam tracking, feeding a background **500–1,500-step Warm-Started 2DGS-MCMC** thread (`5–30 s`) for the photorealistic digital twin.
