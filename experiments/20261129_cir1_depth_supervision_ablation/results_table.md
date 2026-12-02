### Table 1: Held-Out 64 Novel Views — Photometric Quality & Metric Depth Accuracy (`cir1_fused`)

| Method | Supervision Source | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Sharpness ↑ | Texture ↑ | Depth MAE (mm) ↓ | Primitives |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| 3DGS · RGB-only (`λ=0`) | None (RGB-only) | 25.05 | 0.869 | 0.341 | 0.51 | 0.45 | 18.69 | 300,000 |
| 3DGS · +LiDAR Depth (`λ=5`, no RGB-D) | Livox Mid-360 LiDAR | 24.75 | 0.853 | 0.402 | 0.42 | 0.34 | 1.83 | 300,000 |
| 3DGS · +LiDAR + Simple Normal (`YOSO`, no RGB-D) | LiDAR + RawNormal (`YOSO`) | 24.60 | 0.852 | 0.409 | 0.39 | 0.31 | 1.79 | 300,000 |
| 3DGS · +D405 Depth (`λ=2`) | D405 Stereo (`λ=2`) | **25.17** | 0.870 | 0.337 | 0.51 | 0.47 | 0.82 | 300,000 |
| 3DGS · +D405 Depth (`λ=20`) | D405 Stereo (`λ=20`) | 24.91 | 0.867 | 0.347 | 0.50 | 0.43 | 0.39 | 300,000 |
| 2DGS · RGB-only (`λ=0`) | None (RGB-only) | 23.33 | 0.841 | 0.343 | 0.42 | 0.43 | 16.59 | 4,417,995 |
| 2DGS · +LiDAR Depth (`λ=5`, no RGB-D) | Livox Mid-360 LiDAR | 24.88 | 0.872 | 0.306 | **0.55** | 0.50 | 1.77 | 651,619 |
| 2DGS · +LiDAR + Simple Normal (`YOSO`, no RGB-D) | LiDAR + RawNormal (`YOSO`) | 24.81 | 0.872 | 0.308 | 0.54 | 0.50 | 1.74 | 625,854 |
| 2DGS · +D405 Depth (`λ=2`) | D405 Stereo (`λ=2`) | 24.88 | 0.876 | 0.293 | **0.55** | **0.53** | 0.88 | 743,767 |
| **2DGS · +D405 Depth (`λ=20`)** | D405 Stereo (`λ=20`) | 24.84 | **0.878** | **0.286** | **0.55** | 0.51 | 0.43 | 804,412 |
| *PGSR (Legacy custom `train_pgsr.py`) · `λ=0`* | *None (buggy: no LNCC, `[::4]` trim)* | *22.69* | *0.811* | *0.527* | *0.11* | *0.07* | *740.29* | *128,253* |
| PGSR (Official) · RGB-only (`λ=0`) | None (RGB-only) | 23.17 | 0.844 | 0.405 | 0.34 | 0.31 | 21.40 | 1,191,158 |
| PGSR (Official) · +LiDAR (`λ=5`, Baseline) | Livox Mid-360 LiDAR | 23.47 | 0.865 | 0.321 | 0.44 | 0.41 | 1.44 | 1,196,605 |
| PGSR + LiDAR + Idea 1 (Glare-Masked LNCC) | LiDAR + GlareMask | 23.03 | 0.865 | 0.321 | 0.41 | 0.39 | 1.45 | 1,196,172 |
| **PGSR + LiDAR + Simple Raw Cosine (`YOSO`, no freq-split)** | **LiDAR + RawNormal (`YOSO`)** | 23.49 | 0.865 | 0.321 | 0.44 | 0.41 | 1.44 | 1,197,198 |
| PGSR + LiDAR + Simple Raw Cosine (`StableNormal` 4-step) | LiDAR + RawNormal (`StableNormal`) | 23.46 | 0.865 | 0.322 | 0.45 | 0.41 | 1.45 | 1,197,095 |
| **PGSR + LiDAR + Idea 2 (`YOSO` Freq-Split + Stopgrad)** | **LiDAR + FreqSplit-Normal** | 23.51 | 0.865 | 0.321 | 0.44 | 0.42 | 1.44 | 1,197,951 |
| PGSR + LiDAR + Idea 3 (Near-Field LED PS) | LiDAR + NearField-PS | 23.49 | 0.864 | 0.321 | 0.41 | 0.40 | 1.46 | 1,193,253 |
| PGSR + LiDAR + Ideas 1+2+3 Combined | LiDAR + All 3 | 23.09 | 0.867 | 0.309 | 0.41 | 0.39 | 1.44 | 1,197,052 |
| *PGSR (Legacy custom `train_pgsr.py`) · +D405 (`λ=20`)* | *D405 (`λ=20`, legacy buggy)* | *21.30* | *0.803* | *0.468* | *0.42* | *0.39* | *1.45* | *4,706,882* |
| **PGSR (Official) · +D405 Depth (`λ=20`)** | **D405 Stereo (`λ=20`)** | 22.92 | 0.861 | 0.323 | 0.44 | 0.40 | **0.35** | 1,198,753 |

---

### Table 2: Downstream 1D Weld Seam Localization vs. 3D Weld-Plane Oracle (`1,014` In-FOV & `64` Held-Out Views)

| Source | Supervision Source | `V0` Recall (`/1014`) ↑ | `V0` In-ROI (`/917`) ↑ | `V0` Held-Out (`/64`) ↑ | `V0` In-ROI Med `\|Err\|` ↓ | `V4` Recall (`/1014`) ↑ | `V4` Held-Out (`/64`) ↑ | `V4` Med / P95 `\|Err\|` (mm) ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| Raw D405 RGB-D (Sensor Baseline) | Hardware IR Stereo | 80.1% (`812/1014`) | 88.6% | 82.8% (`53/64`) | 0.54 mm | **87.1%** (`883/1014`) | **87.5%** (`56/64`) | 0.56 / 6.65 mm |
| 3DGS · RGB-only (`λ=0`) | None (RGB-only) | 5.3% (`54/1014`) | 5.6% | 4.7% (`3/64`) | 17.20 mm | 0.9% (`9/1014`) | 0.0% (`0/64`) | 27.17 / 89.66 mm |
| 3DGS · +LiDAR Depth (`λ=5`, no RGB-D) | Livox Mid-360 LiDAR | 41.7% (`423/1014`) | 46.2% | 46.9% (`30/64`) | 5.25 mm | 35.5% (`360/1014`) | 34.4% (`22/64`) | 4.80 / 62.44 mm |
| 3DGS · +LiDAR + Simple Normal (`YOSO`, no RGB-D) | LiDAR + RawNormal (`YOSO`) | 49.6% (`503/1014`) | 54.9% | 43.8% (`28/64`) | 4.27 mm | 40.3% (`409/1014`) | 39.1% (`25/64`) | 5.03 / 88.30 mm |
| 3DGS · +D405 Depth (`λ=2`) | D405 Stereo (`λ=2`) | 58.4% (`592/1014`) | 64.6% | 56.2% (`36/64`) | 1.64 mm | 44.8% (`454/1014`) | 42.2% (`27/64`) | 3.63 / 101.96 mm |
| 3DGS · +D405 Depth (`λ=20`) | D405 Stereo (`λ=20`) | 79.8% (`809/1014`) | 88.3% | 79.7% (`51/64`) | 0.62 mm | 69.9% (`709/1014`) | 70.3% (`45/64`) | 0.73 / 81.35 mm |
| 2DGS · RGB-only (`λ=0`) | None (RGB-only) | 7.7% (`78/1014`) | 8.5% | 10.9% (`7/64`) | 27.65 mm | 6.8% (`69/1014`) | 7.8% (`5/64`) | 41.96 / 68.30 mm |
| 2DGS · +LiDAR Depth (`λ=5`, no RGB-D) | Livox Mid-360 LiDAR | 49.4% (`501/1014`) | 54.7% | 53.1% (`34/64`) | 4.34 mm | 42.0% (`426/1014`) | 46.9% (`30/64`) | 4.55 / 45.81 mm |
| 2DGS · +LiDAR + Simple Normal (`YOSO`, no RGB-D) | LiDAR + RawNormal (`YOSO`) | 55.5% (`563/1014`) | 61.5% | 59.4% (`38/64`) | 3.67 mm | 51.8% (`525/1014`) | 53.1% (`34/64`) | 4.09 / 57.00 mm |
| 2DGS · +D405 Depth (`λ=2`) | D405 Stereo (`λ=2`) | 59.0% (`598/1014`) | 65.3% | 57.8% (`37/64`) | 1.28 mm | 39.6% (`402/1014`) | 40.6% (`26/64`) | 15.86 / 109.06 mm |
| 2DGS · +D405 Depth (`λ=20`) | D405 Stereo (`λ=20`) | 74.1% (`751/1014`) | 81.9% | 76.6% (`49/64`) | 0.74 mm | 68.4% (`694/1014`) | 67.2% (`43/64`) | 0.93 / 71.17 mm |
| *PGSR (Legacy buggy) · `λ=0`* | *None (buggy)* | *0.0% (`0/1014`)* | *0.0%* | *0.0% (`0/64`)* | *—* | *0.0% (`0/1014`)* | *0.0% (`0/64`)* | *—* |
| PGSR (Official) · RGB-only (`λ=0`) | None (RGB-only) | 41.5% (`421/1014`) | 46.0% | 48.4% (`31/64`) | 1.75 mm | 37.8% (`383/1014`) | 39.1% (`25/64`) | 2.17 / 98.68 mm |
| PGSR (Official) · +LiDAR (`λ=5`, Baseline) | Livox Mid-360 LiDAR | 68.0% (`690/1014`) | 75.3% | 71.9% (`46/64`) | 1.35 mm | 67.5% (`684/1014`) | 65.6% (`42/64`) | 1.54 / 53.42 mm |
| PGSR + LiDAR + Idea 1 (Glare-Masked LNCC) | LiDAR + GlareMask | 67.0% (`679/1014`) | 74.1% | 67.2% (`43/64`) | 1.44 mm | 69.6% (`706/1014`) | 65.6% (`42/64`) | 1.47 / 32.30 mm |
| **PGSR + LiDAR + Simple Raw Cosine (`YOSO`, no freq-split)** | **LiDAR + RawNormal (`YOSO`)** | **69.7%** (`707/1014`) | **77.2%** | **73.4%** (`47/64`) | **1.27 mm** | 70.5% (`715/1014`) | **79.7%** (`51/64`) | 1.50 / 38.26 mm |
| PGSR + LiDAR + Simple Raw Cosine (`StableNormal` 4-step) | LiDAR + RawNormal (`StableNormal`) | 67.4% (`683/1014`) | 74.5% | 67.2% (`43/64`) | 1.36 mm | 70.3% (`713/1014`) | 67.2% (`43/64`) | 1.46 / 53.94 mm |
| **PGSR + LiDAR + Idea 2 (`YOSO` Freq-Split + Stopgrad)** | **LiDAR + FreqSplit-Normal** | 67.6% (`685/1014`) | 74.7% | 70.3% (`45/64`) | 1.36 mm | **73.4%** (`744/1014`) | 78.1% (`50/64`) | **1.40 / 16.80 mm** |
| PGSR + LiDAR + Idea 3 (Near-Field LED PS) | LiDAR + NearField-PS | 68.2% (`692/1014`) | 75.4% | 67.2% (`43/64`) | 1.32 mm | 67.8% (`687/1014`) | 70.3% (`45/64`) | 1.58 / 36.60 mm |
| PGSR + LiDAR + Ideas 1+2+3 Combined | LiDAR + All 3 | 65.7% (`666/1014`) | 72.7% | 68.8% (`44/64`) | 1.31 mm | 70.1% (`711/1014`) | 71.9% (`46/64`) | 1.63 / 41.15 mm |
| *PGSR (Legacy custom `train_pgsr.py`) · +D405 (`λ=20`)* | *D405 (`λ=20`, legacy buggy)* | *78.4% (`795/1014`)* | *86.8%* | *85.9% (`55/64`)* | *0.50 mm* | *81.9% (`830/1014`)* | *82.8% (`53/64`)* | *0.42 / 4.09 mm* |
| **PGSR (Official) · +D405 Depth (`λ=20`)** | **D405 Stereo (`λ=20`)** | **82.6%** (`838/1014`) | **91.5%** | 82.8% (`53/64`) | **0.53 mm** | **83.0%** (`842/1014`) | 81.2% (`52/64`) | 0.63 / 29.67 mm |
