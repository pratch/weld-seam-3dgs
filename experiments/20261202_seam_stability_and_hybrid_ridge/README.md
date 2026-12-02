# 20261202 Seam stability and hybrid 2D-ridge variants

## Objective & Hypothesis
The slide video `report/presentation/hero2_seam_method_comparison.mp4` shows our seam (PGSR + LiDAR + normal) looking visibly less stable than the 2D ridge and PGSR+RGB-D lines, although recall (offset within 5 mm of the pseudo GT) is competitive.
Hypothesis: the recall metric only scores the lateral **offset**, so it hides (i) frames with no detection and (ii) jitter of the line **orientation**. Second question: can the 2D ridge detector (RGB only) find the seam line and our rendered depth be used only to unproject it, replacing the RGB-D camera?

## Dataset / Bag
`cir1` sequence, 1016 undistorted frames; 982 scored (in view, pseudo GT reliable). Pseudo GT and unreliable-frame list as in `experiments/20261127_cir1_seam_failure_taxonomy` and `20261129_cir1_depth_supervision_ablation/results/oracle_unreliable_frames.json`.

## Configuration & Code
* `analyze_stability_and_hybrid.py` (this folder). Inputs: per-frame detections from `20261129_cir1_depth_supervision_ablation` (`results/raw_v4_per_frame.json`, `results/video_assets/*/seams_v4.json` from `export_video_assets.py`, `results/video_assets/ridge2d_per_frame.json` from `make_slide_videos.py`; ridge = sigma 14 px, band 120 px, nominal standoff).
* Stability: detection rate, detected<->none flips, frame-to-frame change of the residual (detection minus pseudo GT, mm), line-angle jitter (deg, mod 180).
* Hybrids: ridge line unprojected with our (or PGSR+RGB-D) rendered wall depth; ours with ridge fallback when ours has no detection; ours with a 5-frame median on the offset.

## Execution Command
```bash
OMP_NUM_THREADS=2 python experiments/20261202_seam_stability_and_hybrid_ridge/analyze_stability_and_hybrid.py
```

## Results & Metrics
(`results/stability_hybrid.md`)

| Variant | Recall % | Med mm | P95 mm | Detected % | det/none flips | frame-to-frame d(residual) med / p90 mm | jumps >5 mm % | angle jitter med / p90 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB-D depth (IROS pipeline) | 89.9 | 0.53 | 4.19 | 93.2 | 22 | 0.2 / 0.72 | 0.2 | 0.4 / 1.73 |
| 2D ridge (nominal z) | 77.3 | 2.91 | 60.95 | 100.0 | 0 | 0.36 / 2.76 | 7.4 | 0.95 / 2.84 |
| PGSR + RGB-D sup | 84.1 | 0.62 | 26.41 | 96.3 | 36 | 0.17 / 0.84 | 1.1 | 0.34 / 2.46 |
| Ours (PGSR+LiDAR+normal) | 70.4 | 1.51 | 38.29 | 88.4 | 95 | 0.32 / 2.19 | 3.7 | 0.75 / 11.36 |
| Ridge line + our rendered depth | 75.8 | 3.0 | 60.94 | 100.0 | 0 | 0.36 / 2.68 | 7.5 | 0.95 / 2.84 |
| Ridge line + PGSR(RGB-D) rendered depth | 79.0 | 2.87 | 60.94 | 100.0 | 0 | 0.36 / 2.73 | 7.4 | 0.95 / 2.84 |
| Ours, ridge fallback when no detection | 79.0 | 1.62 | 25.26 | 100.0 | 0 | 0.4 / 4.32 | 9.5 | 0.95 / 14.19 |
| Ours, 5-frame median on offset | 73.3 | 1.63 | 44.77 | 92.8 | 32 | 0.3 / 1.88 | 3.6 | 0.9 / 14.68 |

## Key Takeaways & Next Steps
* The visual impression is real and the metric hides it. Ours has no detection on 11.6% of scored frames (95 detected<->none flips vs 22 for raw RGB-D and 0 for ridge) and its line orientation is noisy (angle jitter p90 11.4 deg vs 1.7 to 2.8 deg for the others). The frame-to-frame offset jitter is similar to ridge (median 0.32 vs 0.36 mm). The recall metric scores only the offset, so neither effect shows up in it.
* The 2D ridge looks stable because it is a heavy-blur line fit that always returns a line (100% detected). It is wrong on about 23% of frames, with a 61 mm P95 tail and 7.4% frame-to-frame jumps over 5 mm; it never reports low confidence.
* Using our depth only to unproject the ridge line does not help: recall 75.8% vs 77.3% with a nominal standoff. The standoff is nearly constant (8 to 10 cm), so depth only rescales pixels to mm; the error is in where the ridge puts the line, not in the depth. Using PGSR+RGB-D depth gives 79.0%, the same story.
* The ridge fallback gives 79.0% recall, 100% detected and P95 25 mm (better than any single detector except the two RGB-D-based ones), but the orientation jitter stays high and 9.5% of frame-to-frame changes exceed 5 mm. A 5-frame median on the offset adds only +2.9 points of recall.
* Next steps: (1) fix the orientation, e.g. fit the line direction from more rows / constrain it with the circumferential-seam geometry or a temporal prior; (2) add a confidence gate so ours reports "unsure" instead of an arbitrary line; (3) fuse ridge and depth detections (accept the depth detection only when it agrees with the ridge line within a tolerance); (4) add orientation error and no-detection rate to the paper tables, and do not claim RGB-D-free seam detection until the numbers support it.

---

## Part 2: ridge guided by ours (fusion) and who is right when they disagree

Scripts: `fuse_ridge_with_ours.py` (grid, `results/fusion_grid.md`), `disagreement_diagnostic.py` (`results/disagreement.md`). The pseudo GT is used only for scoring.

**Who is right when ridge and ours disagree (> 5 mm, 328 frames):** both right 63, only ridge 109, only ours 120, neither 36. Ours has no detection on 114 frames, where the ridge is right on 85.

**By seam position in the image (u at mid-height, px):**

| u bin | n frames | ridge right % | ours right % | ours detected % |
|---|---:|---:|---:|---:|
| 0-110 | 102 | 51 | 43 | 76 |
| 110-200 | 116 | 82 | 59 | 83 |
| 200-440 | 586 | 92 | 70 | 89 |
| 440-560 | 68 | 76 | 100 | 100 |
| 560-641 | 105 | **18** | **91** | 96 |

The ridge fails when the seam is near the **right** image edge (it picks a non-weld line); ours is weakest in the middle and at the left blind-zone edge, where the ridge is better.

**Fusion variants** (full 18-setting grid in `results/fusion_grid.md`):
* "Use ridge if it agrees with ours, otherwise ridge re-searched in a +/- band around ours": recall 75-79%, but P95 only 61 -> 32 mm and 9-14% of frame-to-frame changes exceed 5 mm with orientation p90 up to 12 deg. Ridge and ours disagree on about 1/3 of frames, so re-guiding that often makes the line jumpy again.
* **Edge-gated** ("ridge in the middle, ridge re-searched around ours only when OUR seam is near the right edge, u >= 480-560 px"): **recall 82.8-84.3%, median 2.3-2.6 mm, P95 11.5-14.8 mm, 100% detected, 5-6% jumps > 5 mm, orientation jitter 0.95 / 2.8 deg** (ridge-smooth). Compare ridge alone 77.3% / P95 61 mm and ours alone 70.4% / P95 38 mm. No RGB-D is used (only the constant standoff used by the ridge baseline).
* Caveat: the gate was chosen after looking at this diagnostic on the same sequence, so it is tuned on the evaluation data. The result is stable across thresholds 480-560 px (82.8-84.3%), but needs a second sequence before it goes in the paper.

## Videos
`report/presentation/hero2_seam_fusion_comparison.mp4`: RGB-D (reference), ridge alone, ours alone, ours + ridge fallback, ridge guided by ours when they disagree, edge-gated fusion, edge-gated + temporal guard (generator: `20261129_cir1_depth_supervision_ablation/make_slide_videos.py fusion`).

---

## Part 3: remaining failures of the edge-gated fusion and guards

Scripts: `failure_analysis.py` (`results/gated_failures.md`), `gate_guards.py` (`results/gate_guards.md`).

**Where it still fails (161 of 982 frames, 24 runs):**
* **Gross errors (green on the opposite side of purple), 31 frames > 30 mm:** frames 209-221 and 662-685. The seam is at the far LEFT image edge (pseudo-GT u about 20-55 px), inside the RealSense left blind zone (raw RGB-D has no depth there and also fails). The ridge is right (u about 76), but our detection puts the line at the far RIGHT (u about 613 and 456) on a weak feature in an almost flat rendered depth map, and the edge gate trusts it. Both PGSR depth maps show only a faint ridge at the left edge, and ours is the less certain one (LiDAR + normals do not resolve the weld crown there; not proven). Nothing checks that the detection is plausible, so the detector returns a confident false line.
* **Seam almost out of view at the left (162-181, 958-967):** all detectors fail (raw RGB-D 0/n), the detected line sits at u about 80-120 while the seam is at u about 0-60.
* **Many near-threshold misses (5-7 mm), mid-image (runs 26-75, 131, 379-388, 647-654, 985-1010):** raw RGB-D is right on all of them; the ridge line is offset by 20-30 px, which is its localization limit with a 14 px blur.

**Guards (full table in `results/gate_guards.md`):**

| Variant | Recall % | Med mm | P95 mm | frames > 30 mm off |
|---|---:|---:|---:|---:|
| edge-gated, no guard | 83.6 | 2.44 | 14.75 | 31 |
| + evidence guard (ridge strength along our line >= 0.3 x best) | 83.6 | 2.44 | 11.58 | 19 |
| + **temporal guard** (our line within J px of the previous fused line, J = 100 / 150 / 250 identical) | **84.9** | 2.44 | **8.3** | **3** |

The temporal guard removes almost all gross errors (31 -> 3 frames > 30 mm, P95 14.75 -> 8.3 mm) because the seam moves smoothly while the robot drives and the bad detections jump across the whole image. Caveats: tuned on this sequence; a wrong previous line could block a correct override (did not happen here); the image-evidence guard is weaker and hurts at higher thresholds.

**Not yet tried:** coarse-to-fine ridge (finer sigma inside a band around the coarse line) for the 5-7 mm near-threshold misses; extending the guard to the left edge; a second sequence for validation.

---

## Part 4: coarse-to-fine ridge for the 5-7 mm mid-image misses (negative result)

Script: `refine_coarse_to_fine.py` (`results/coarse_to_fine.md`). The coarse line (edge-gated + temporal guard, sigma 14 px) is re-searched with a finer ridge scale (sigma 4/6/8/10 px) in a +/-10/20/30 px window around its end points.

| Variant | Recall % | Med mm | P95 mm | median signed bias mm | frames 5-10 mm off |
|---|---:|---:|---:|---:|---:|
| coarse (edge-gated + temporal guard) | **84.9** | 2.44 | 8.3 | -0.18 | **103** |
| refined sigma=10, +/-20 px (best refined) | 82.8 | 2.48 | 7.78 | -0.34 | 123 |
| refined sigma=8, +/-20 px | 82.0 | 2.62 | 8.01 | -0.54 | 132 |
| refined sigma=6, +/-10 px | 79.0 | 2.82 | 8.23 | -0.4 | 161 |
| refined sigma=4, +/-10 px | 76.3 | 3.18 | 9.3 | -0.45 | 188 |

Refining makes it worse: the finer the scale and the wider the window, the lower the recall (sigma 4, +/-30 px: 52.5%) and the more frames are 5-10 mm off. Finer scales lock onto weld-toe edges and surface texture instead of the weld centre, and the bias grows more negative. Orientation jitter does not improve either (p90 2.4 deg -> 2.6-4.8 deg).

**What the near-miss frames look like** (103 frames, 5-10 mm off): the error is one-sided, median -5.5 mm, 81% negative, so it is a systematic offset of the 14 px ridge line, not noise. On these frames our PGSR+LiDAR+normal detection is right on 58 and PGSR+RGB-D on 86.

**Quick probe (not a finished variant):** take our offset (keeping the coarse line's orientation) whenever it is within D mm of the coarse line: D = 5 mm gives recall 86.5%, median 1.48 mm, P95 9.3 mm (vs 84.9% / 2.44 / 8.3); D = 10 / 15 mm gives 82.2 / 81.4%. Offset flicker from switching sources was not measured.
