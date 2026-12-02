"""Overview render of the whole trained splat model (PGSR, LiDAR + normal prior): Gaussian centres coloured by their base colour, seen from an oblique virtual camera.
-> results/qualitative/splat_overview.png.  Run: OMP_NUM_THREADS=4 python render_splat_overview.py"""
import numpy as np, cv2
from plyfile import PlyData
from pathlib import Path
HERE = Path(__file__).resolve().parent
v = PlyData.read(str(HERE / "results/pgsr_lidar_simple_yoso/point_cloud/iteration_15000/point_cloud.ply"))["vertex"]
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64) / 10.0
C = np.clip(0.5 + 0.28209479 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
keep = op > 0.3; P, C = P[keep], C[keep]
import sys
CROP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0   # fraction of the long axis kept (zoom on the path)
c = P.mean(0); _, s, vt = np.linalg.svd(P - c, full_matrices=False)
ex, ey, n = vt[0], vt[1], vt[2]                    # long axis, short axis, sheet normal
def render(az, el, W=2000, H=1500, zoom=1.0, pt=2):
    # camera looks along -n rotated by (az about ey, el about ex); orthographic-ish perspective
    def rot(a, ax):
        a = np.deg2rad(a); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    R = rot(el, ex) @ rot(az, ey)
    q = (P - c) @ np.stack([ex, ey, n], 1) @ R.T       # x: long, y: short, z: depth
    z = q[:, 2] + 4.0
    f = zoom * 0.5 * H / 1.7
    u = (W / 2 + f * q[:, 0] / z * 4.0).astype(int); w = (H / 2 + f * q[:, 1] / z * 4.0).astype(int)
    img = np.full((H, W, 3), (24, 16, 12), np.uint8); zb = np.full((H, W), np.inf)
    order = np.argsort(-z)
    for i in order:
        pass
    return u, w, z, img, zb
q0 = (P - c) @ ex; lo, hi = np.percentile(q0, [50 - 50 * CROP, 50 + 50 * CROP]); m = (q0 >= lo) & (q0 <= hi)
P, C = P[m], C[m]
u, w, z, img, zb = render(35, -25, zoom=1.0 / max(CROP, 0.05) * 0.8)
order = np.argsort(-z)                              # far to near, painter
col = (C[order][:, ::-1] * 255).astype(np.uint8)
for r in (0, 1, 2):
    for s_ in (0, 1, 2):
        uu = np.clip(u[order] + r, 0, img.shape[1] - 1); ww = np.clip(w[order] + s_, 0, img.shape[0] - 1)
        img[ww, uu] = col
ys, xs = np.where(img.sum(2) > 80); img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
(HERE / "results/qualitative").mkdir(exist_ok=True)
cv2.imwrite(str(HERE / "results/qualitative/splat_overview.png"), img); print(img.shape, "kept", keep.sum())
