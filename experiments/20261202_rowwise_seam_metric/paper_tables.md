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
