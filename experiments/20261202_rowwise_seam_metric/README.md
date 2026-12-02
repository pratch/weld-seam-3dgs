# 20261202 — Row-wise seam metric: paper tables, old → new

**Objective & Hypothesis.** The paper scores each frame with one signed centroid offset (hit if ≤ 5 mm). Does a row-wise metric
(mean |x_det(r) − x_oracle(r)| over image rows) change the numbers or the conclusions? Hypothesis: numbers shift, ranking does not.

**Dataset.** `cir1`, 982 in-view frames with reliable pseudo-GT (held-out column: 62 of the 64 held-out views). Oracle = per-frame pseudo-GT line from `20261127_cir1_seam_failure_taxonomy/per_frame_audit.json`.

**Configuration & Code.** `capture.py` + `save_gsplat_lines.py` + `save_pgsr_lines.py` re-run the exact V4 detector on existing checkpoints and keep the detected line
(all 12 cells reproduce the stored detections, 0 mismatches). `rowwise_metric.py` scores; `make_paper_tables.py` builds the tables below.
Row-wise error = mean over rows covered by the detected segment of |u_det − u_oracle| × standoff_mm/fx.

**Execution.**
```bash
cd experiments/20261202_rowwise_seam_metric
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 /ist-nas/users/pratchp/conda_envs/gsplat/bin/python save_gsplat_lines.py
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 /ist-nas/users/pratchp/conda_envs/gsprior/bin/python save_pgsr_lines.py
python3 rowwise_metric.py && python3 make_paper_tables.py
```

# Results (same layout as the Overleaf tables; every recall is within 5 mm; each cell = old → new)

## Table `tab:seam` — Seam detection on rendered depth

Each cell: **old (per-frame scalar) → new (row-wise)**. Recall = share of in-view frames within 5 mm; Med/P95 over detected frames, in mm.

| Method | Recall % | Held-out % | Med. mm | P95 mm |
|---|---|---|---|---|
| Raw RGB-D | 89.9 → 90.6 | 90.3 → 91.9 | 0.53 → 0.48 | 4.19 → 3.23 |
| 2D ridge detector (RGB only) | 77.3 (not re-scored) | 77.4 (not re-scored) | 2.91 (not re-scored) | 60.95 (not re-scored) |
| *With RGB-D depth supervision (λd=20)* | | | | |
| 3DGS | 71.0 → 71.6 | 72.6 → 72.6 | 0.69 → 0.67 | 97.27 → 91.98 |
| 2DGS | 68.9 → 69.0 | 67.7 → 72.6 | 0.93 → 0.82 | 71.27 → 73.88 |
| PGSR | 84.1 → 85.1 | 82.3 → 82.3 | 0.62 → 0.56 | 26.41 → 28.41 |
| *With LiDAR depth + normal prior (no RGB-D)* | | | | |
| 3DGS | 39.3 → 41.3 | 38.7 → 38.7 | 5.26 → 4.88 | 88.89 → 85.35 |
| 2DGS | 51.8 → 51.6 | 54.8 → 58.1 | 4.10 → 3.99 | 58.65 → 58.39 |
| PGSR (ours) | 70.4 → 69.2 | 80.6 → 82.3 | 1.51 → 1.62 | 38.29 → 37.70 |

## Table `tab:sup` — Seam recall by depth supervision (Depth MAE unchanged, not repeated)

| Supervision | 3DGS | 2DGS | PGSR |
|---|---|---|---|
| None (RGB only) | 0.9 → 0.2 | 7.0 → 8.1 | 39.0 → 39.8 |
| Sparse LiDAR | 35.0 → 33.9 | 42.4 → 43.5 | 66.9 → 66.8 |
| **LiDAR + normal prior (ours)** | 39.3 → 41.3 | 51.8 → 51.6 | 70.4 → 69.2 |
| RGB-D (λd=20) | 71.0 → 71.6 | 68.9 → 69.0 | 84.1 → 85.1 |

Supplementary (stricter thresholds 2 mm / 1 mm, angle error, coverage, bootstrap CIs): [results_table.md](results_table.md). Not used in the paper tables.

# Takeaways
- **Recall at 5 mm barely moves** (≤ 2 points per cell) and the ranking of all 13 cells is identical. Paper conclusions on ordering stand.
- **Median/P95 change little**; PGSR (ours) median goes 1.51 → 1.62 mm (slightly worse), P95 38.3 → 37.7.
- **Caveats:** pseudo-GT is built from RGB-D + depth-supervised reconstructions; 2D-ridge row not re-scored (its script saves no line); single run per cell. At a stricter 2 mm threshold (supplementary) the RGB-D-free models fall much further behind RGB-D and the normal prior's gain over sparse LiDAR disappears for PGSR and 2DGS.
