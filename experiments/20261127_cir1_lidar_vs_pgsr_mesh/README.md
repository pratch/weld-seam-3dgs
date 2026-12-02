# Experiment: `20261127_cir1_lidar_vs_pgsr_mesh` — FAST-LIO2 LiDAR vs. PGSR Surface Mesh & Viewer Integration

## 1. Objective & Hypothesis
* **Objectives:**
  1. Extract a photorealistic **3D triangle mesh** (`1.2 mm` TSDF) from our `cir1` **PGSR** model and render it interactively in `visualizer/` (`Vertex RGB`, `Surface Normals`, `Metallic Clay`, `Wireframe`).
  2. Add the **FAST-LIO2 Livox Mid-360 LiDAR point cloud** (`2.66M` raw pts → `280k` vessel ROI pts) to the same metric 3D viewer (**default: ON**) and measure exact 3D LiDAR-to-surface error along the weld corridor.

---

## 2. Dataset & Configuration
* **Inputs:** `preprocess/output/cloud_registered/cir1/cloud_registered.ply` (`2,656,327` FAST-LIO2 pts; `52,083` interior weld-corridor pts) + trained `cir1` PGSR (`iteration_15000`, `PGSR_SCENE_SCALE=10`, unscaled `÷10` to metric).
* **Script & Outputs:** [extract_pgsr_mesh_and_lidar_eval.py](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_lidar_vs_pgsr_mesh/extract_pgsr_mesh_and_lidar_eval.py) · [pgsr_mesh_1p2mm.ply](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_lidar_vs_pgsr_mesh/pgsr_mesh_1p2mm.ply) (`959k` tris, fused in `32.3 s`) · Web decimated `visualizer/cir1/pgsr_mesh.ply` (`220k` tris, `5.97 MB`) & `visualizer/cir1/lidar_cloud.ply` (`280k` pts, `4.20 MB`) · [results_summary.json](file:///ist-nas/users/pratchp/projects/robotics/experiments/20261127_cir1_lidar_vs_pgsr_mesh/results_summary.json).

```bash
CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-11.8 OMP_NUM_THREADS=4 \
/ist-nas/users/pratchp/conda_envs/gsprior/bin/python \
    experiments/20261127_cir1_lidar_vs_pgsr_mesh/extract_pgsr_mesh_and_lidar_eval.py
```

---

## 3. Results, Mesh Renders & LiDAR Metrology

### 3.1 Extracted PGSR Surface Mesh Renders (`959k` Triangles, `1.2 mm` TSDF)
While raw camera photos suffer from harsh LED glare, lighting the extracted PGSR mesh (`Surface Normals` / `Raking Clay`) exposes clean, continuous millimeter-scale weld bead crown and ripple geometry:

![PGSR Extracted Mesh Render Concat](figures/pgsr_mesh_render_concat.jpg)

---

### 3.2 Quantitative LiDAR ↔ PGSR Mesh Distance (`52,083` Interior Corridor Points)

| Metric | Raw Unshifted Frame | Bias-Corrected Shape (`−18.93 mm`) | Interpretation |
|---|---:|---:|---|
| **Livox Intrinsic Wall Noise ($\sigma_{\text{lidar}}$)** | `2.49 mm` | `2.49 mm` | Hardware single-surface laser scatter floor |
| **Signed Median (LiDAR → PGSR Mesh)** | **`+18.93 mm`** | `0.00 mm` | Constant outward radial offset along cylinder normal |
| **Unsigned Median Error (`medAE`)** | `19.31 mm` | **`3.11 mm`** | **Matches laser noise floor (`2.49 mm`) + local LIO jitter** |
| **Unsigned Mean Error (`MAE`)** | `19.34 mm` | **`5.61 mm`** | Tail driven by 3 FAST-LIO speed-spike segments |
| **Points Within `5 mm` / `10 mm`** | `0.3%` / `2.5%` | **`71.0%` / `90.6%`** | Tight cylindrical wall conformity over `2.45 m` arc |

![LiDAR vs PGSR Mesh Error & Cross-Section Analysis](figures/lidar_vs_pgsr_mesh_analysis.png)

* **Why is there a constant `+18.93 mm` radial offset? (Resolves Calibration Finding F6):**
  In `20261125_handeye_extrinsic_calib`, visual BA solved poses from `odometry.csv` + D405 matches **without** 3D LiDAR points (`cloud_registered.ply`), leaving a 1-DoF radial observability trade-off between `d405_depth_scale` (`0.972` vs. `1.07–1.16`) and radial lever arm `t_body_cam_z`. Overlaying `lidar_cloud.ply` directly pins down this exact `+18.93 mm` radial offset; once subtracted, the **3D cylindrical shape agrees to `3.11 mm` median** while Panel C above shows why cm-scatter LiDAR cannot resolve the `~1.5 mm` weld crown that PGSR captures cleanly.

---

## 4. Key Takeaways & Next Steps
1. **Viewer Ready (`http://localhost:8088/?scene=cir1_fused`):** **📡 FAST-LIO2 LiDAR** is enabled by default (`0–12 mm` shape-error heatmap on the seam strip + cyan vessel context), and **🧊 PGSR Surface Mesh** toggles between `Photoreal Vertex RGB`, `Surface Normals`, `Metallic Clay`, and `Wireframe`.
2. **Next Calibration Upgrade:** Add a single camera-depth-to-LiDAR-wall point-to-plane term in `fuse_poses_lc.py` to lock down the `+18.93 mm` radial scale/lever-arm degree of freedom automatically.
