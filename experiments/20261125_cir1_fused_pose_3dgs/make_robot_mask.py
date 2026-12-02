#!/usr/bin/env python3
"""
make_robot_mask.py — static mask (undistorted image grid) for everything rigidly attached to the robot
that appears in the D405 view on cir1. The previous mask (x>=542, y>=381) covered only the wheel flange.

Regions (from a 16-frame bottom-strip montage over the whole run, see figures/robot_mask_check.jpg):
  * wheel flange + bracket, bottom-right: moves a few px between frames -> x >= 535, y >= 360
  * black chassis bar, bottom-left (frames ~300-1015): x <= ~165, y >= ~440 -> covered by the bottom band
  * corrugated tether cable, bottom-centre-right, sways: x 310-520, y >= 375
  * bottom band y >= 440 (all columns) for the bar and the cable's lowest extent
Masking the bottom costs ~nothing: travel is along image y, so every wall point crosses the full frame height.
Output: mask_robot_undistorted.png (255 = use pixel), figures/robot_mask_check.jpg
"""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W, H = 640, 480


def main():
    m = np.full((H, W), 255, np.uint8)
    m[440:, :] = 0                 # bottom band: chassis bar + cable lowest extent
    m[375:, 310:520] = 0           # swaying tether cable
    m[360:, 535:] = 0              # wheel flange + bracket
    m[:2, :] = m[-2:, :] = 0
    m[:, :2] = m[:, -2:] = 0
    cv2.imwrite(str(HERE / "mask_robot_undistorted.png"), m)
    print(f"masked fraction {1 - (m > 0).mean():.3f}")

    clean = json.loads((ROOT / "preprocess/output/odometry/cir1/transforms_fused_final_clean.json").read_text())
    names = [Path(f["file_path"]).name for f in clean["frames"]]
    U = ROOT / "preprocess/output/images/cir1_undistorted"
    old = cv2.imread(str(HERE / "mask_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
    tiles = []
    for k in (0, 67, 338, 541, 609, 744, 812, 947):
        im = cv2.imread(str(U / names[k]))
        o = im.copy()
        o[m == 0] = (0.45 * o[m == 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        cnt, _ = cv2.findContours((~old).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(o, cnt, -1, (0, 255, 255), 2)
        cv2.putText(o, f"frame {k}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(o)
    fig = np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4)])
    (HERE / "figures").mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "figures" / "robot_mask_check.jpg"), cv2.resize(fig, None, fx=0.5, fy=0.5))
    print("red = new mask, yellow outline = old mask")


if __name__ == "__main__":
    main()
