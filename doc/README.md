# Documentation Index

The `doc/` folder is organized into three sections:

## 1. Current Method (`doc/method/`)
Up-to-date technical documentation for every stage of our active 3DGS / 2DGS / PGSR weld-seam reconstruction pipeline:

1. [`DATA_PREPROCESSING_AND_MASKING.md`](method/DATA_PREPROCESSING_AND_MASKING.md) — ROS 2 bag extraction, offline FAST-LIO2, `plumb_bob` undistortion, static robot masking, and RGB-D vs. 100% RGB-D-free LiDAR dataset preparation.
2. [`POSE_CALIBRATION_AND_VISUAL_BA.md`](method/POSE_CALIBRATION_AND_VISUAL_BA.md) — Hand-eye extrinsic calibration, Viterbi 15 Hz exposure re-timing, LiDAR-anchored visual bundle adjustment with forward/return loop closures, and frame filtering (`63.6 px → 1.02 px` held-out error).
3. [`GAUSSIAN_SURFACE_RECONSTRUCTION.md`](method/GAUSSIAN_SURFACE_RECONSTRUCTION.md) — Official PGSR (close-standoff fixes + `10×` scale + unbiased ray–plane depth), official `gsplat` 2DGS, LiDAR + `YOSO-Normal` supervision (no RGB-D) vs. RGB-D (`λ=20`), and TSDF surface meshing.
4. [`SEAM_DETECTION_AND_EVALUATION.md`](method/SEAM_DETECTION_AND_EVALUATION.md) — V4 seam detector on rendered depth, 3D weld-plane pseudo-GT oracle, row-wise seam metric, stability analysis, and edge-gated 2D-ridge hybrid fusion.

## 2. Original IROS 2026 Paper & Baseline (`doc/iros_paper/`)
Reference materials from the original HERO 2.1 IROS 2026 submission (1D depth-based weld-seam centerline detection & synthetic ribbon).

* [`Emailing 1142_IROS_2026_paper.pdf`](iros_paper/Emailing%201142_IROS_2026_paper.pdf) — Original IROS 2026 paper PDF.
* [`PAPER_SUMMARY.md`](iros_paper/PAPER_SUMMARY.md) — Technical summary of the IROS paper.
* [`PAPER_1D_SEAM_DETECTION_PIPELINE.md`](iros_paper/PAPER_1D_SEAM_DETECTION_PIPELINE.md) — Detailed breakdown of Module 1's 1D depth-profile seam detector (reused as the V0/V4 detector on our rendered depth maps).
* [`seam_tracking_system/`](iros_paper/seam_tracking_system/) — Reference ROS 2 / Python seam-tracking implementation from the paper.

## 3. Initial Project Bootstrap (`doc/bootstrap/`)
Early onboarding notes and initial project proposal from October 2026 (historical context; superseded by `doc/method/` and `experiments/`).

* [`PROJECT_ONBOARDING_GUIDE.md`](bootstrap/PROJECT_ONBOARDING_GUIDE.md) — ROS 2 bag inspection, Foxglove Studio usage, and topic lists.
* [`3DGS_INTEGRATION_AND_PROPOSAL.md`](bootstrap/3DGS_INTEGRATION_AND_PROPOSAL.md) — Early 3DGS integration proposal, math overview, and initial meeting talking points.
