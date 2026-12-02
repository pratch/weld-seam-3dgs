# Presentation Slide Assets: Original IROS 2026 vs. Proposed 3DGS Pipeline

## 1. Slide-Ready Comparison Diagram (`16:9`)

* **High-Res PNG (`300 DPI`):** [iros_vs_ours_comparison.png](file:///ist-nas/users/pratchp/projects/robotics/report/presentation/iros_vs_ours_comparison.png)
* **Vector PDF (Beamer / Keynote / PowerPoint):** [iros_vs_ours_comparison.pdf](file:///ist-nas/users/pratchp/projects/robotics/report/presentation/iros_vs_ours_comparison.pdf)
* **Editable Vector SVG (Figma / Google Slides / Inkscape):** [iros_vs_ours_comparison.svg](file:///ist-nas/users/pratchp/projects/robotics/report/presentation/iros_vs_ours_comparison.svg)
* **Generator Script:** [make_iros_vs_ours_slide.py](file:///ist-nas/users/pratchp/projects/robotics/report/presentation/make_iros_vs_ours_slide.py)

![Original IROS 2026 vs Proposed 3DGS Pipeline](iros_vs_ours_comparison.png)

---

## 2. Concise Slide Bullet Points

### How the Original IROS 2026 Paper Works
* **RGB-D Camera (RealSense D405 @ 8–10 cm):**
  * **Depth stream → 1D Seam Detection:** Fits a dominant plane (RANSAC), removes tilt/curvature, and runs a 1D Gaussian matched filter + 2D line fit to extract **only a 1D centerline $\bar{\mathbf{p}}^c_{\text{seam}}$ and scalar width $\Delta w$** per frame.
  * **RGB stream → Fault Detection:** Runs **YOLO** to detect target/defect markers and projects 2D boxes to metric offsets using standoff $d_w$.
* **3D LiDAR + IMU (Livox Mid-360) → FAST-LIO2:** Provides global 6-DoF robot poses $\mathbf{T}_b^W$ to chain per-frame 1D seam points into world coordinates *(LiDAR spot is cm-scale — too coarse to resolve welds directly)*.
* **Map Output & Limitations:**
  * Smooths the 1D seam path (PCA + Savitzky–Golay), snaps YOLO faults via KD-tree, and draws a **synthetic random-noise ribbon** ($\mathbf{p}_{\text{dense}} = \mathbf{p}_{\text{int}} + \boldsymbol{\epsilon}$) — **not real 3D weld geometry**.
  * Suffers from single-frame **D405 stereo blind zones**, **active-LED specular glare dropouts**, and uncalibrated mounting/timestamps (`63.6 px` multi-pass drift).

### What We Change (Replacing Raw RGB-D with 3DGS / 2DGS / PGSR)
* **1. LiDAR-Anchored Pose Fusion (Replaces COLMAP):** Fuse FAST-LIO2 with data-driven hand-eye extrinsic $\mathbf{T}_c^b$, exposure re-timing, and forward/return loop-closure BA (`63.6 px → 1.02 px` consistency on featureless shiny steel).
* **2. Multi-View Surface Splatting Replaces Raw Per-Frame RGB-D:**
  * Train **2DGS / PGSR** directly from **Monocular RGB + sparse Livox LiDAR depth + normal prior** *(zero RGB-D required; optional D405 depth reaches `0.52 mm` MAE, or `16 ms` 0-step online surfels @ `62 Hz`)*.
  * Multi-view fusion **heals stereo blind zones and single-frame LED glare dropouts** into one continuous sub-millimeter 3D surface.
* **3. Drop-In Rendered Depth + True 3D Digital Twin:**
  * Render clean metric depth $\hat{D}$ in D405 format → feeds **unchanged** into the IROS **1D Seam Detector & YOLO Fault Projector** (`93–98%` recall, `0.45 mm` med error, `P95: 85.8 → 2.8 mm`).
  * Simultaneously extracts a **959k-triangle (`1.2 mm` TSDF) 3D weld mesh** resolving real crown height, ripples, and toe geometry for virtual NDT inspection.

---

## 3. Editable Mermaid Diagram (For Markdown / Slidev / Marp)

```mermaid
flowchart LR
    subgraph IROS["A. Original IROS 2026 (Per-Frame Raw RGB-D -> 1D Synthetic Ribbon)"]
        direction LR
        D_RGB["D405 RGB"] --> YOLO1["YOLO Faults (2D -> d_w)"]
        D_DEP["Raw D405 Depth<br/>(Blind zone + glare holes)"] --> SEAM1["1D Depth Seam Detector<br/>(Centerline + Width only)"]
        LIO1["Livox LiDAR + IMU<br/>(FAST-LIO2 6-DoF Pose)"] --> FUSE1["Transform + PCA/SG Spline<br/>+ KD-Tree Fault Snapping"]
        YOLO1 --> FUSE1
        SEAM1 --> FUSE1
        FUSE1 --> OUT1["1D Path + Fault XYZ<br/>+ Fake Noise Ribbon (p + eps)<br/>(No real 3D bead surface)"]
    end

    subgraph OURS["B. Proposed Pipeline (Multi-View 3DGS Replaces Raw RGB-D -> True 3D Surface)"]
        direction LR
        O_RGB["Monocular RGB Video<br/>(+ optional Normal / D405)"] --> GS["2DGS / PGSR<br/>Surface Splatting"]
        LIO2["Livox LiDAR + IMU<br/>(FAST-LIO2 + Loop-Closure BA<br/>1.0 px Poses + Sparse Depth)"] --> GS
        GS --> RDEP["Rendered Metric Depth<br/>(Hole-free, D405 format)"]
        RDEP --> SEAM2["Same 1D Seam Detector (V4)<br/>+ YOLO 3D Fault Projection<br/>(P95: 85.8 -> 2.8 mm)"]
        GS --> MESH["True Sub-mm 3D Weld Mesh<br/>(959k tris, crown/ripples/toes<br/>+ Interactive WebGL Twin)"]
    end
```

---

## 3. Slide Videos (1016 frames @ 15 fps)

* `hero2_method_pipeline.mp4` (1920x784): inputs (RGB, sparse LiDAR depth, RGB-D depth tagged "not used by ours", YOSO normal) -> ours (PGSR + LiDAR + normal prior): rendered RGB, rendered depth + seam, detected seam vs pseudo GT on RGB, per-frame status (ours and raw RGB-D), held-out tag, status timeline.
* `hero2_seam_method_comparison.mp4` (1280x1080): same frames, detected seam of RGB-D depth (IROS pipeline, gated detector) | 2D ridge detector | PGSR + RGB-D supervision | ours, with per-method recall (89.9 / 77.3 / 84.1 / 70.4 %) and timelines. Fail = no detection or > 5 mm from pseudo GT; the 32 frames with unreliable pseudo GT are not scored.
* Generator: `experiments/20261129_cir1_depth_supervision_ablation/make_slide_videos.py` (needs `export_video_assets.py` and `yoso_heldout_frames.py` run first).
