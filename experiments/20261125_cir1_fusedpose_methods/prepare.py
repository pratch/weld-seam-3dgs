#!/usr/bin/env python3
"""
prepare.py — shared dataset for re-running SunFaded / 2DGS / PGSR on the corrected (fused) cir1 poses.

data/cir1_fused/
  images  -> preprocess/output/images/cir1_undistorted     (plumb_bob removed, same K)
  depth   -> preprocess/output/depth/cir1_undistorted
  sparse/0/{cameras,images,points3D}.bin                   gsplat Parser layout (fused poses, coloured D405 init)
  sparse/{cameras,images,points3D}.bin -> 0/*              PGSR reads sparse/ directly
  transforms.json                                          OpenCV c2w, sorted frame order (2DGS loader)
  init_points.ply                                          coloured D405 back-projection with fused poses
  split.json                                               PGSR explicit split = every 16th sorted frame
  mask_robot_undistorted.png                               wheel flange + chassis bar + tether cable
All copied from ../20261125_cir1_fused_pose_3dgs/data/D2_fused_und_robotmask, so every method sees exactly the
frames, poses, init and held-out views of the 3DGS reference (condition D2).
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "experiments/20261125_cir1_fused_pose_3dgs"
D2 = SRC / "data/D2_fused_und_robotmask"
OUT = HERE / "data/cir1_fused"
TEST_EVERY = 16


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, target in [("images", ROOT / "preprocess/output/images/cir1_undistorted"),
                         ("depth", ROOT / "preprocess/output/depth/cir1_undistorted")]:
        link = OUT / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
    (OUT / "sparse/0").mkdir(parents=True, exist_ok=True)
    for f in ("cameras.bin", "images.bin", "points3D.bin"):
        shutil.copy2(D2 / "sparse/0" / f, OUT / "sparse/0" / f)
        link = OUT / "sparse" / f
        if link.is_symlink() or link.exists():
            link.unlink()
        if f != "points3D.bin":
            link.symlink_to(Path("0") / f)
    # PGSR's COLMAP reader drops points with track_length < 3 (SfM filter) -> all depth-derived points vanish.
    # Give PGSR a points3D.txt with a placeholder 3-view track (no points3D.bin in sparse/, so it falls back to txt).
    import struct
    with open(OUT / "sparse/0/points3D.bin", "rb") as fb, open(OUT / "sparse/points3D.txt", "w") as ft:
        n, = struct.unpack("<Q", fb.read(8))
        ft.write("# 3D point list (placeholder tracks for PGSR's track_length >= 3 filter)\n")
        for _ in range(n):
            pid, x, y, z, r, g, b, err, tl = struct.unpack("<Q3d3BdQ", fb.read(51))
            fb.read(8 * tl)
            ft.write(f"{pid} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} 0.5 1 1 2 1 3 1\n")
    for stale in ("points3D.ply",):
        if (OUT / "sparse" / stale).exists():
            (OUT / "sparse" / stale).unlink()
    shutil.copy2(D2 / "init_points.ply", OUT / "init_points.ply")
    shutil.copy2(SRC / "mask_robot_undistorted.png", OUT / "mask_robot_undistorted.png")

    tj = json.loads((D2 / "transforms.json").read_text())
    tj["frames"] = sorted(tj["frames"], key=lambda f: Path(f["file_path"]).name)
    (OUT / "transforms.json").write_text(json.dumps(tj))
    names = [Path(f["file_path"]).name for f in tj["frames"]]
    test = [Path(n).stem for i, n in enumerate(names) if i % TEST_EVERY == 0]
    train = [Path(n).stem for i, n in enumerate(names) if i % TEST_EVERY != 0]
    (OUT / "split.json").write_text(json.dumps({"train": train, "test": test}))

    make_scaled(10.0)

    clean = json.loads((ROOT / "preprocess/output/odometry/cir1/transforms_fused_final_clean.json").read_text())
    s = float(clean["depth_scale_d405"])
    (HERE / "depth_scale.txt").write_text(f"{s:.6f}\n")
    print(f"{len(names)} frames, {len(test)} held-out, D405 depth scale {s:.4f} -> metres = raw * {1e-4 * s:.6e}")


def make_scaled(S):
    """data/cir1_fused_x{S}: same images/depth/split/mask, camera centres and points multiplied by S.
    Needed for PGSR: diff-plane-rasterization culls view-space z <= 0.2 and the wall is ~0.074 m away."""
    import struct
    dst = HERE / f"data/cir1_fused_x{int(S)}"
    (dst / "sparse").mkdir(parents=True, exist_ok=True)
    for name in ("images", "depth"):
        link = dst / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((OUT / name).resolve())
    for f in ("split.json", "mask_robot_undistorted.png"):
        shutil.copy2(OUT / f, dst / f)
    shutil.copy2(OUT / "sparse/0/cameras.bin", dst / "sparse/cameras.bin")
    # images.bin: rotation unchanged, translation (w2c) scaled -> camera centre scaled
    with open(OUT / "sparse/0/images.bin", "rb") as fi, open(dst / "sparse/images.bin", "wb") as fo:
        n, = struct.unpack("<Q", fi.read(8))
        fo.write(struct.pack("<Q", n))
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I4d3dI", fi.read(64))
            name = b""
            while (c := fi.read(1)) != b"\0":
                name += c
            n2d, = struct.unpack("<Q", fi.read(8))
            fi.read(24 * n2d)
            fo.write(struct.pack("<I4d3dI", iid, qw, qx, qy, qz, tx * S, ty * S, tz * S, cid))
            fo.write(name + b"\0" + struct.pack("<Q", 0))
    with open(OUT / "sparse/points3D.txt") as fi, open(dst / "sparse/points3D.txt", "w") as fo:
        for line in fi:
            if line.startswith("#"):
                fo.write(line)
                continue
            t = line.split()
            fo.write(" ".join([t[0]] + [f"{float(v) * S:.6f}" for v in t[1:4]] + t[4:]) + "\n")
    print(f"scaled copy x{S} -> {dst}")


if __name__ == "__main__":
    main()
