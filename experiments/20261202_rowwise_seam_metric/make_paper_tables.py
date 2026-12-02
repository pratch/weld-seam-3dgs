"""Builds the paper's tab:seam and tab:sup in the same layout, each cell as `old -> new`
(old = published per-frame scalar metric, new = row-wise metric). Writes paper_tables.md."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = json.loads((HERE / "results/rowwise_metrics.json").read_text())["results"]
pub = json.loads((HERE.parent / "20261129_cir1_depth_supervision_ablation/results/rescored_excluding_unreliable.json").read_text())


def cell(name, old_key, new_key, which="all", pk=None, fmt="{:.1f}"):
    o = pub[name]["excl"][pk]
    n = M[name][which][new_key]
    return f"{fmt.format(o)} → {fmt.format(n)}"


def seam_row(label, name):
    return (f"| {label} | {cell(name, None, 'rw_recall5', 'all', 'recall')} | {cell(name, None, 'rw_recall5', 'heldout', 'heldout')} | "
            f"{cell(name, None, 'rw_med', 'all', 'med', '{:.2f}')} | {cell(name, None, 'rw_p95', 'all', 'p95', '{:.2f}')} |")


L = ["## Table `tab:seam` — Seam detection on rendered depth", "",
     "Each cell: **old (per-frame scalar) → new (row-wise)**. Recall = share of in-view frames within 5 mm; Med/P95 over detected frames, in mm.", "",
     "| Method | Recall % | Held-out % | Med. mm | P95 mm |", "|---|---|---|---|---|",
     seam_row("Raw RGB-D", "Raw RGB-D"),
     "| 2D ridge detector (RGB only) | 77.3 (not re-scored) | 77.4 (not re-scored) | 2.91 (not re-scored) | 60.95 (not re-scored) |",
     "| *With RGB-D depth supervision (λd=20)* | | | | |"]
for m in ("3DGS", "2DGS", "PGSR"):
    L.append(seam_row(m, f"{m} RGB-D"))
L.append("| *With LiDAR depth + normal prior (no RGB-D)* | | | | |")
for m in ("3DGS", "2DGS", "PGSR"):
    L.append(seam_row(m if m != "PGSR" else "PGSR (ours)", f"{m} LiDAR+normal"))

L += ["", "## Table `tab:sup` — Seam recall by depth supervision (Depth MAE unchanged, not repeated)", "",
      "| Supervision | 3DGS | 2DGS | PGSR |", "|---|---|---|---|"]
for lab, suf in (("None (RGB only)", "none"), ("Sparse LiDAR", "LiDAR"), ("**LiDAR + normal prior (ours)**", "LiDAR+normal"), ("RGB-D (λd=20)", "RGB-D")):
    L.append(f"| {lab} | " + " | ".join(cell(f"{m} {suf}", None, "rw_recall5", "all", "recall") for m in ("3DGS", "2DGS", "PGSR")) + " |")

(HERE / "paper_tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
