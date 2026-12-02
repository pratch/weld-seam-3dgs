#!/usr/bin/env python3
"""
build_matches.py — Stage 1 of the data-driven hand-eye calibration.

For every image pair (i, i+k), k in --gaps, detect SIFT features on the D405
colour stream, match them, and keep only geometrically consistent matches
(homography RANSAC: the plate is locally planar at 7-8 cm standoff, so a
homography rejects static chassis/cable features and moving specular glare).

For every surviving match we store:
  * undistorted pixel coords in frame i and frame j (plumb_bob from camera_info)
  * D405 metric depth at the frame-i keypoint (3x3 median, 0.1 mm units)
  * the two image timestamps

Output: matches_<run>.npz consumed by calibrate_handeye.py.

Usage:
  python build_matches.py --images preprocess/output/images/cir1 \
      --depth preprocess/output/depth/cir1 --out matches_cir1.npz --gaps 1 2 3
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# D405 intrinsics + plumb_bob distortion from /camera/depth/camera_info (cir1 bag).
K = np.array([[386.7073974609375, 0.0, 313.58709716796875],
              [0.0, 386.51055908203125, 241.17819213867188],
              [0.0, 0.0, 1.0]])
DIST = np.array([-0.05303468927741051, 0.058676622807979584,
                 0.0007057450129650533, 0.0012307841097936034, -0.01858850196003914])
DEPTH_SCALE = 1e-4  # raw uint16 -> metres
CHASSIS_MASK = ROOT / "experiments" / "20261124_cir1_sunfaded_3dgs" / "static_chassis_mask.png"


def ts_from_name(p: Path) -> float:
    return int(re.findall(r"_(\d{10,20})\.", p.name)[0]) * 1e-9


def undistort_px(uv: np.ndarray) -> np.ndarray:
    """Distorted pixel coords -> ideal pinhole pixel coords (same K)."""
    if len(uv) == 0:
        return uv.reshape(0, 2)
    return cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), K, DIST, P=K).reshape(-1, 2)


_G = {}


def _init(chassis_mask_path):
    _G["sift"] = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.01)
    _G["clahe"] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    m = cv2.imread(str(chassis_mask_path), cv2.IMREAD_GRAYSCALE)
    _G["chassis"] = (m > 128) if m is not None else None


def detect(img_path: str):
    img = cv2.imread(img_path)
    gray = _G["clahe"].apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    glare = (img.max(axis=-1) > 235).astype(np.uint8)
    glare = cv2.dilate(glare, np.ones((15, 15), np.uint8))
    mask = (glare == 0)
    if _G["chassis"] is not None:
        mask &= _G["chassis"]
    # border margin
    mask[:8], mask[-8:], mask[:, :8], mask[:, -8:] = False, False, False, False
    kps, desc = _G["sift"].detectAndCompute(gray, mask.astype(np.uint8) * 255)
    pts = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
    return pts, desc


def depth_at(depth: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    out = np.zeros(len(uv), dtype=np.float64)
    for n, (u, v) in enumerate(np.round(uv).astype(int)):
        if 1 <= u < w - 1 and 1 <= v < h - 1:
            patch = depth[v - 1:v + 2, u - 1:u + 2].astype(np.float64)
            patch = patch[patch > 0]
            if len(patch) >= 6 and (patch.max() - patch.min()) < 30:  # <3 mm spread
                out[n] = np.median(patch) * DEPTH_SCALE
    return out


def process_pair(args):
    i, j, img_i, img_j, dep_i, feats_i, feats_j = args
    (pi, di), (pj, dj) = feats_i, feats_j
    if di is None or dj is None or len(pi) < 20 or len(pj) < 20:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(di, dj, k=2)
    good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 20:
        return None
    a = pi[[m.queryIdx for m in good]]
    b = pj[[m.trainIdx for m in good]]
    flow = np.median(np.linalg.norm(b - a, axis=1))
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0, maxIters=5000, confidence=0.999)
    if H is None:
        return None
    inl = inl.ravel().astype(bool)
    a, b = a[inl], b[inl]
    # reject static (camera-attached) features: require real motion
    mv = np.linalg.norm(b - a, axis=1)
    if flow < 2.0:
        return None
    keep = mv > 0.3 * np.median(mv)
    a, b = a[keep], b[keep]
    if len(a) < 15:
        return None
    depth = cv2.imread(dep_i, cv2.IMREAD_UNCHANGED)
    z = depth_at(depth, a)
    ok = (z > 0.04) & (z < 0.20)
    a, b, z = a[ok], b[ok], z[ok]
    if len(a) < 15:
        return None
    return i, j, undistort_px(a), undistort_px(b), z, float(np.median(mv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "preprocess/output/images/cir1"))
    ap.add_argument("--depth", default=str(ROOT / "preprocess/output/depth/cir1"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "matches_cir1.npz"))
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--extra-pairs", default=None, help="optional .npy (N,2) of extra (i,j) pairs, e.g. cross-pass")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    imgs = sorted(Path(args.images).glob("*.png"))
    stamps = np.array([ts_from_name(p) for p in imgs])
    deps = [str(Path(args.depth) / p.name) for p in imgs]
    print(f"{len(imgs)} images")

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(CHASSIS_MASK,)) as ex:
        feats = list(ex.map(detect, [str(p) for p in imgs], chunksize=8))
    print("features: median", int(np.median([len(f[0]) for f in feats])))

    pairs = [(i, i + k) for k in args.gaps for i in range(len(imgs) - k)]
    if args.extra_pairs:
        pairs += [tuple(map(int, p)) for p in np.load(args.extra_pairs)]
    jobs = [(i, j, str(imgs[i]), str(imgs[j]), deps[i], feats[i], feats[j]) for i, j in pairs]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(CHASSIS_MASK,)) as ex:
        res = [r for r in ex.map(process_pair, jobs, chunksize=8) if r is not None]
    print(f"{len(res)}/{len(pairs)} pairs kept")

    pi, pj, ui, uj, z, flow = [], [], [], [], [], []
    for i, j, a, b, d, f in res:
        n = len(a)
        pi.append(np.full(n, i)); pj.append(np.full(n, j))
        ui.append(a); uj.append(b); z.append(d); flow.append(np.full(n, f))
    np.savez_compressed(
        args.out, pair_i=np.concatenate(pi), pair_j=np.concatenate(pj),
        uv_i=np.concatenate(ui), uv_j=np.concatenate(uj), z_i=np.concatenate(z),
        flow=np.concatenate(flow), stamps=stamps, names=np.array([p.name for p in imgs]))
    print(f"saved {sum(len(a) for a in ui)} matches -> {args.out}")


if __name__ == "__main__":
    main()
