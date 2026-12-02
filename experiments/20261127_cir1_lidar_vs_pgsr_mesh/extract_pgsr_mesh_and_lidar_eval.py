#!/usr/bin/env python3
"""
extract_pgsr_mesh_and_lidar_eval.py

Experiment 3 (20261127_cir1_lidar_vs_pgsr_mesh):
1. Extracts a high-resolution colored triangle mesh from the trained cir1 PGSR model
   using Open3D ScalableTSDFVolume (1.0 mm metric voxel size, float32 unbiased ray-plane
   depth `plane_depth` + `AppModel` RGB, robot chassis & grazing-angle masked), then
   unscales ÷10 back to metric FAST-LIO2 world coordinates.
2. Exports a web-ready decimated binary PLY mesh (`visualizer/cir1/pgsr_mesh.ply`, ~220k tris
   with vertex colors & normals) for Three.js rendering.
3. Loads the FAST-LIO2 registered Livox Mid-360 LiDAR point cloud
   (`preprocess/output/cloud_registered/cir1/cloud_registered.ply`, 2.66M pts), quantifies:
     (a) Livox intrinsic single-wall range scatter (local PCA plane thickness, mm)
     (b) LiDAR -> PGSR Mesh signed & unsigned surface distance (mm) on interior mesh overlap
     (c) PGSR Mesh & 2DGS-MCMC Surfels -> LiDAR local plane distance (mm)
4. Exports `visualizer/cir1/lidar_cloud.ply` (vessel-corridor LiDAR point cloud colored by
   distance to PGSR surface inside the overlap strip + steel-cyan vessel context outside)
   and saves diagnostic plots + `results_summary.json`.
"""

import json
import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
VIEWER_OUT = ROOT / "experiments/20261125_cir1_fused_pose_3dgs/viewer_export"
DATA_X10 = METHODS_EXP / "data/cir1_fused_x10"
PGSR_MODEL_DIR = METHODS_EXP / "methods/pgsr/results"
TWODGS_CKPT = METHODS_EXP / "methods/2dgs_mcmc/results/ckpts/chkpnt15000.pt"
LIDAR_PLY = ROOT / "preprocess/output/cloud_registered/cir1/cloud_registered.ply"

PGSR_ROOT = "/ist-nas/users/pratchp/projects/PGSR"
sys.path.insert(0, PGSR_ROOT)
from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.app_model import AppModel  # noqa: E402

PGSR_SCALE = 10.0


def clean_small_clusters(mesh: o3d.geometry.TriangleMesh, min_triangles: int = 500) -> o3d.geometry.TriangleMesh:
    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    remove_mask = cluster_n_tris[tri_clusters] < min_triangles
    out = o3d.geometry.TriangleMesh(mesh)
    out.remove_triangles_by_mask(remove_mask)
    out.remove_unreferenced_vertices()
    out.remove_degenerate_triangles()
    return out


def find_boundary_vertices(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    """Return boolean mask (V,) of vertices lying on open boundary edges (used by only 1 triangle)."""
    tris = np.asarray(mesh.triangles)
    n_v = len(mesh.vertices)
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    edges_sorted = np.sort(edges, axis=1)
    # Encode undirected edges as 64-bit integers
    keys = edges_sorted[:, 0].astype(np.int64) * (n_v + 1) + edges_sorted[:, 1].astype(np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    b_keys = uniq[counts == 1]
    b_v0 = b_keys // (n_v + 1)
    b_v1 = b_keys % (n_v + 1)
    is_boundary = np.zeros(n_v, dtype=bool)
    is_boundary[b_v0] = True
    is_boundary[b_v1] = True
    return is_boundary


@torch.no_grad()
def extract_pgsr_tsdf_mesh(voxel_mm: float = 1.2, view_stride: int = 2) -> o3d.geometry.TriangleMesh:
    os.environ["PGSR_SCENE_SCALE"] = str(int(PGSR_SCALE))
    iteration = 15000

    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([
        "-s", str(DATA_X10),
        "-m", str(PGSR_MODEL_DIR),
        "--multi_view_min_dis", str(0.001 * PGSR_SCALE),
    ])
    dataset = lp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    app_model = AppModel()
    app_weights = PGSR_MODEL_DIR / "app_model" / f"iteration_{iteration}" / "app.pth"
    if app_weights.exists():
        app_model.load_state_dict(torch.load(str(app_weights), map_location="cuda"))
    app_model.eval().cuda()

    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    # Erode robot mask by 5 px so chassis boundary fringes never enter TSDF
    mask_raw = cv2.imread(str(DATA_X10 / "mask_robot_undistorted.png"), cv2.IMREAD_GRAYSCALE) > 128
    chassis_mask = cv2.erode(mask_raw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    voxel_x10 = (voxel_mm / 1000.0) * PGSR_SCALE  # e.g. 1.2 mm -> 0.012 in x10 units
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_x10,
        sdf_trunc=4.0 * voxel_x10,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    train_cams = list(scene.getTrainCameras())[::view_stride]
    print(f"[TSDF] Fusing {len(train_cams)} PGSR views at voxel={voxel_mm:.2f} mm (x10={voxel_x10:.4f})...")
    t0 = time.time()
    for view in tqdm(train_cams, desc="PGSR TSDF Fusion"):
        pkg = render(view, gaussians, pipe, bg, app_model=app_model, return_plane=True, return_depth_normal=True)
        rgb = (pkg["render"].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        depth_x10 = pkg["plane_depth"].squeeze(0)

        # Grazing angle filter (> 75 deg between ray and surface normal)
        view_dir = torch.nn.functional.normalize(view.get_rays(), p=2, dim=-1)
        d_norm = torch.nn.functional.normalize(pkg["depth_normal"].permute(1, 2, 0), p=2, dim=-1)
        cos_ang = torch.sum(view_dir * d_norm, dim=-1).abs()

        dep_np = depth_x10.cpu().numpy().astype(np.float32)
        cos_np = cos_ang.cpu().numpy()
        valid = chassis_mask & (dep_np > 0.40) & (dep_np < 1.50) & (cos_np > np.cos(np.deg2rad(75.0)))
        dep_np[~valid] = 0.0

        H, W = dep_np.shape
        o3d_color = o3d.geometry.Image(np.ascontiguousarray(rgb))
        o3d_depth = o3d.geometry.Image(np.ascontiguousarray(dep_np))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_color, o3d_depth, depth_scale=1.0, depth_trunc=1.55, convert_rgb_to_intensity=False
        )

        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = view.R.T
        w2c[:3, 3] = view.T
        intr = o3d.camera.PinholeCameraIntrinsic(W, H, float(view.Fx), float(view.Fy), float(view.Cx), float(view.Cy))
        volume.integrate(rgbd, intr, w2c)

    mesh = volume.extract_triangle_mesh()
    print(f"[TSDF] Raw mesh: {len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris ({time.time() - t0:.1f}s)")
    mesh = clean_small_clusters(mesh, min_triangles=500)

    # Unscale from x10 back to metric FAST-LIO2 world coordinates
    verts_m = np.asarray(mesh.vertices, dtype=np.float64) / PGSR_SCALE
    mesh.vertices = o3d.utility.Vector3dVector(verts_m)
    mesh.compute_vertex_normals()
    print(f"[TSDF] Cleaned metric mesh: {len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris")
    return mesh


def decimate_preserving_colors(mesh: o3d.geometry.TriangleMesh, target_tris: int = 220000) -> o3d.geometry.TriangleMesh:
    if len(mesh.triangles) <= target_tris:
        return o3d.geometry.TriangleMesh(mesh)
    orig_verts = np.asarray(mesh.vertices)
    orig_cols = np.asarray(mesh.vertex_colors)
    dec = mesh.simplify_quadric_decimation(target_number_of_triangles=target_tris)
    dec.remove_unreferenced_vertices()
    dec.remove_degenerate_triangles()
    dec.compute_vertex_normals()
    if len(orig_cols) == len(orig_verts) and len(dec.vertex_colors) != len(dec.vertices):
        tree = cKDTree(orig_verts)
        _, idx = tree.query(np.asarray(dec.vertices), k=1)
        dec.vertex_colors = o3d.utility.Vector3dVector(orig_cols[idx])
    print(f"[Decimate] Web mesh: {len(dec.vertices):,} verts, {len(dec.triangles):,} tris")
    return dec


def write_web_binary_ply_mesh(mesh: o3d.geometry.TriangleMesh, path: Path):
    """Write compact binary little-endian PLY (float32 pos + normal, uchar RGB, int32 face indices) for Three.js PLYLoader."""
    from plyfile import PlyData, PlyElement
    v = np.asarray(mesh.vertices, dtype=np.float32)
    n = np.asarray(mesh.vertex_normals, dtype=np.float32)
    c = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
    f = np.asarray(mesh.triangles, dtype=np.int32)

    v_arr = np.empty(len(v), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    v_arr["x"], v_arr["y"], v_arr["z"] = v[:, 0], v[:, 1], v[:, 2]
    v_arr["nx"], v_arr["ny"], v_arr["nz"] = n[:, 0], n[:, 1], n[:, 2]
    v_arr["red"], v_arr["green"], v_arr["blue"] = c[:, 0], c[:, 1], c[:, 2]

    f_arr = np.empty(len(f), dtype=[("vertex_indices", "<i4", (3,))])
    f_arr["vertex_indices"] = f

    PlyData([PlyElement.describe(v_arr, "vertex"), PlyElement.describe(f_arr, "face")], text=False).write(str(path))
    print(f"[PLY] Wrote mesh {path} ({path.stat().st_size / 1e6:.2f} MB)")


def write_web_binary_ply_points(pts: np.ndarray, rgb_u8: np.ndarray, path: Path):
    from plyfile import PlyData, PlyElement
    p_arr = np.empty(len(pts), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    p_arr["x"], p_arr["y"], p_arr["z"] = pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32), pts[:, 2].astype(np.float32)
    p_arr["red"], p_arr["green"], p_arr["blue"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    PlyData([PlyElement.describe(p_arr, "vertex")], text=False).write(str(path))
    print(f"[PLY] Wrote LiDAR cloud {path}: {len(pts):,} pts ({path.stat().st_size / 1e6:.2f} MB)")


def evaluate_lidar_vs_surfaces(mesh: o3d.geometry.TriangleMesh):
    print("\n=== Evaluating FAST-LIO2 LiDAR Point Cloud vs PGSR Mesh & 2DGS Surfels ===")
    lidar_pcd = o3d.io.read_point_cloud(str(LIDAR_PLY))
    lidar_all = np.asarray(lidar_pcd.points, dtype=np.float64)
    print(f"Loaded {len(lidar_all):,} raw FAST-LIO2 LiDAR points from {LIDAR_PLY.name}")

    m_verts = np.asarray(mesh.vertices, dtype=np.float64)
    m_norms = np.asarray(mesh.vertex_normals, dtype=np.float64)
    b_min = m_verts.min(axis=0)
    b_max = m_verts.max(axis=0)
    print(f"PGSR metric mesh bounds: min={b_min.round(3)} max={b_max.round(3)}")

    # 1. Crop LiDAR to vessel neighborhood around the trajectory (+0.6 m margin)
    margin = 0.60
    in_roi = np.all((lidar_all >= b_min - margin) & (lidar_all <= b_max + margin), axis=1)
    lidar_roi = lidar_all[in_roi]
    print(f"LiDAR points in vessel ROI (±{margin}m around mesh): {len(lidar_roi):,}")

    # Identify interior vs boundary mesh vertices (erode boundary by 8 mm so edge cutoff never biases error)
    is_b = find_boundary_vertices(mesh)
    b_tree = cKDTree(m_verts[is_b])
    dist_to_b, _ = b_tree.query(m_verts, k=1)
    is_interior_vert = dist_to_b > 0.008  # > 8 mm inside mesh border

    # 2. Exact signed distance from LiDAR ROI points to PGSR triangle mesh
    mesh_tree = cKDTree(m_verts)
    nn_dist, nn_idx = mesh_tree.query(lidar_roi, k=1, workers=4)

    has_raycast = hasattr(o3d, "t") and hasattr(o3d.t.geometry, "RaycastingScene")
    if has_raycast:
        t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        rc_scene = o3d.t.geometry.RaycastingScene()
        rc_scene.add_triangles(t_mesh)
        signed_d_m = rc_scene.compute_signed_distance(o3d.core.Tensor(lidar_roi.astype(np.float32))).numpy()
        unsigned_d_m = np.abs(signed_d_m)
        dist_method = "Open3D RaycastingScene exact point-to-triangle signed distance"
    else:
        # Tangent-plane signed distance fallback (sub-0.05 mm accurate at 1.2 mm vertex spacing)
        diff = lidar_roi - m_verts[nn_idx]
        signed_d_m = np.sum(diff * m_norms[nn_idx], axis=1)
        unsigned_d_m = np.abs(signed_d_m)
        dist_method = "Dense 1.2mm mesh tangent-plane signed distance"

    # Evaluate on LiDAR points overlapping the interior of the PGSR mesh (within 50 mm of surface, non-boundary)
    on_seam_corridor = is_interior_vert[nn_idx] & (nn_dist < 0.050)
    sd_mm = signed_d_m[on_seam_corridor] * 1000.0
    ud_mm = unsigned_d_m[on_seam_corridor] * 1000.0
    corridor_pts = lidar_roi[on_seam_corridor]
    print(f"LiDAR points directly overlapping interior PGSR weld corridor (<50 mm): {len(sd_mm):,}")

    # 3. Estimate Livox Mid-360 intrinsic single-wall range scatter (sigma_lidar) on the same corridor
    corridor_tree = cKDTree(corridor_pts)
    _, k_idx = corridor_tree.query(corridor_pts[::max(1, len(corridor_pts)//5000)], k=min(25, len(corridor_pts)))
    wall_stds_mm = []
    for nbrs in corridor_pts[k_idx]:
        centered = nbrs - nbrs.mean(axis=0)
        if np.linalg.norm(centered, axis=1).max() < 0.04:  # local 4 cm patch
            eigvals = np.linalg.eigvalsh(centered.T @ centered / len(nbrs))
            wall_stds_mm.append(np.sqrt(max(0.0, eigvals[0])) * 1000.0)
    lidar_intrinsic_sigma_mm = float(np.median(wall_stds_mm))
    lidar_intrinsic_mae_mm = lidar_intrinsic_sigma_mm * np.sqrt(2.0 / np.pi)  # E[|N(0, sigma^2)|]

    # 4. Reverse direction: PGSR interior mesh vertices & 2DGS-MCMC surfels -> LiDAR local plane centroid
    lidar_roi_tree = cKDTree(lidar_roi)
    sub_v = m_verts[is_interior_vert][::5]
    sub_n = m_norms[is_interior_vert][::5]
    d_k, i_k = lidar_roi_tree.query(sub_v, k=15, distance_upper_bound=0.040, workers=4)
    pgsr_to_lidar_signed_mm = []
    for pt, nrm, dk, ik in zip(sub_v, sub_n, d_k, i_k):
        ok = np.isfinite(dk)
        if ok.sum() >= 6:
            centroid = lidar_roi[ik[ok]].mean(axis=0)
            # Signed offset along outward/camera-facing mesh normal: positive => LiDAR sits in front of mesh
            pgsr_to_lidar_signed_mm.append(float(np.dot(centroid - pt, nrm) * 1000.0))
    pgsr_to_lidar_signed_mm = np.array(pgsr_to_lidar_signed_mm)

    # Also check 2DGS-MCMC high-opacity front surfels (opac > 0.85) -> LiDAR local centroid
    twodgs_s = torch.load(TWODGS_CKPT, map_location="cpu", weights_only=False)["splats"]
    twodgs_pts = twodgs_s["means"].numpy().astype(np.float64)
    twodgs_opac = 1.0 / (1.0 + np.exp(-twodgs_s["opacities"].numpy()))
    twodgs_valid = twodgs_pts[twodgs_opac > 0.85][::3]
    _, m_nn = mesh_tree.query(twodgs_valid, k=1, workers=4)
    d2_k, i2_k = lidar_roi_tree.query(twodgs_valid, k=15, distance_upper_bound=0.040, workers=4)
    twodgs_to_lidar_signed_mm = []
    for pt, mn_idx, dk, ik in zip(twodgs_valid, m_nn, d2_k, i2_k):
        if not is_interior_vert[mn_idx]:
            continue
        ok = np.isfinite(dk)
        if ok.sum() >= 6:
            centroid = lidar_roi[ik[ok]].mean(axis=0)
            twodgs_to_lidar_signed_mm.append(float(np.dot(centroid - pt, m_norms[mn_idx]) * 1000.0))
    twodgs_to_lidar_signed_mm = np.array(twodgs_to_lidar_signed_mm)

    # Decompose raw distance into (1) constant radial normal offset (F6 scale/lever-arm ambiguity)
    # and (2) zero-bias 3D surface shape agreement!
    radial_bias_mm = float(np.median(sd_mm))
    shape_res_mm = np.abs(sd_mm - radial_bias_mm)

    stats = {
        "distance_method": dist_method,
        "lidar_total_points": int(len(lidar_all)),
        "lidar_roi_points": int(len(lidar_roi)),
        "lidar_seam_corridor_points": int(len(sd_mm)),
        "pgsr_mesh_full_vertices": int(len(m_verts)),
        "pgsr_mesh_full_triangles": int(len(mesh.triangles)),
        "lidar_intrinsic_wall_sigma_mm": round(lidar_intrinsic_sigma_mm, 2),
        "lidar_intrinsic_expected_mae_mm": round(float(lidar_intrinsic_mae_mm), 2),
        "raw_lidar_to_pgsr_mesh": {
            "signed_mean_mm": round(float(np.mean(sd_mm)), 2),
            "signed_median_mm": round(radial_bias_mm, 2),
            "signed_std_mm": round(float(np.std(sd_mm)), 2),
            "unsigned_mae_mm": round(float(np.mean(ud_mm)), 2),
            "unsigned_median_mm": round(float(np.median(ud_mm)), 2),
            "unsigned_rmse_mm": round(float(np.sqrt(np.mean(ud_mm ** 2))), 2),
            "unsigned_p90_mm": round(float(np.percentile(ud_mm, 90)), 2),
            "unsigned_p95_mm": round(float(np.percentile(ud_mm, 95)), 2),
            "within_5mm_pct": round(float(100.0 * np.mean(ud_mm < 5.0)), 1),
            "within_10mm_pct": round(float(100.0 * np.mean(ud_mm < 10.0)), 1),
            "within_25mm_pct": round(float(100.0 * np.mean(ud_mm < 25.0)), 1),
        },
        "bias_corrected_shape_agreement": {
            "constant_radial_bias_mm": round(radial_bias_mm, 2),
            "shape_unsigned_median_mm": round(float(np.median(shape_res_mm)), 2),
            "shape_unsigned_mae_mm": round(float(np.mean(shape_res_mm)), 2),
            "shape_within_5mm_pct": round(float(100.0 * np.mean(shape_res_mm < 5.0)), 1),
            "shape_within_10mm_pct": round(float(100.0 * np.mean(shape_res_mm < 10.0)), 1),
        },
        "pgsr_surface_to_denoised_lidar_centroid": {
            "n_patches": int(len(pgsr_to_lidar_signed_mm)),
            "signed_mean_mm": round(float(np.mean(pgsr_to_lidar_signed_mm)), 2),
            "signed_median_mm": round(float(np.median(pgsr_to_lidar_signed_mm)), 2),
            "unsigned_mae_mm": round(float(np.mean(np.abs(pgsr_to_lidar_signed_mm))), 2),
            "unsigned_median_mm": round(float(np.median(np.abs(pgsr_to_lidar_signed_mm))), 2),
            "unsigned_p95_mm": round(float(np.percentile(np.abs(pgsr_to_lidar_signed_mm), 95)), 2),
        },
        "twodgs_mcmc_to_denoised_lidar_centroid": {
            "n_patches": int(len(twodgs_to_lidar_signed_mm)),
            "signed_mean_mm": round(float(np.mean(twodgs_to_lidar_signed_mm)), 2),
            "signed_median_mm": round(float(np.median(twodgs_to_lidar_signed_mm)), 2),
            "unsigned_mae_mm": round(float(np.mean(np.abs(twodgs_to_lidar_signed_mm))), 2),
            "unsigned_median_mm": round(float(np.median(np.abs(twodgs_to_lidar_signed_mm))), 2),
            "unsigned_p95_mm": round(float(np.percentile(np.abs(twodgs_to_lidar_signed_mm), 95)), 2),
        },
    }

    print(json.dumps(stats, indent=2))

    # 5. Export voxel-downsampled LiDAR cloud for the web viewer (`visualizer/cir1/lidar_cloud.ply`)
    roi_pcd = o3d.geometry.PointCloud()
    roi_pcd.points = o3d.utility.Vector3dVector(lidar_roi)
    vis_pcd = roi_pcd.voxel_down_sample(voxel_size=0.008)  # 8 mm grid -> ~120k-180k crisp points
    vis_pts = np.asarray(vis_pcd.points, dtype=np.float64)
    v_nn_d, v_nn_i = mesh_tree.query(vis_pts, k=1, workers=4)
    if has_raycast:
        v_sd_mm = rc_scene.compute_signed_distance(o3d.core.Tensor(vis_pts.astype(np.float32))).numpy() * 1000.0
    else:
        v_sd_mm = np.sum((vis_pts - m_verts[v_nn_i]) * m_norms[v_nn_i], axis=1) * 1000.0

    in_overlap = is_interior_vert[v_nn_i] & (v_nn_d < 0.040)
    rgb = np.zeros((len(vis_pts), 3), dtype=np.uint8)

    # Context vessel wall outside D405 camera FOV: cool steel-cyan shaded by X/Z height
    z_norm = np.clip((vis_pts[:, 2] - b_min[2]) / (b_max[2] - b_min[2] + 1e-6), 0.0, 1.0)
    rgb[~in_overlap, 0] = (55 + 45 * z_norm[~in_overlap]).astype(np.uint8)
    rgb[~in_overlap, 1] = (145 + 65 * z_norm[~in_overlap]).astype(np.uint8)
    rgb[~in_overlap, 2] = (205 + 40 * z_norm[~in_overlap]).astype(np.uint8)

    # Overlap weld corridor: Turbo shape-error heatmap (0..12 mm after constant +18.9mm radial offset)
    err_norm = np.clip(np.abs(v_sd_mm[in_overlap] - radial_bias_mm) / 12.0, 0.0, 1.0)
    turbo_bgr = cv2.applyColorMap((err_norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)[:, 0, :]
    rgb[in_overlap] = turbo_bgr[:, ::-1]

    write_web_binary_ply_points(vis_pts, rgb, VIEWER_OUT / "lidar_cloud.ply")
    stats["web_lidar_points"] = int(len(vis_pts))

    # 6. Diagnostic Figure
    fig_dir = HERE / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=140)

    # Panel A: Signed distance histogram (raw LiDAR scatter vs denoised local LiDAR centroid)
    ax = axes[0]
    bins = np.linspace(-35, 35, 90)
    ax.hist(sd_mm, bins=bins, density=True, alpha=0.55, color="#38bdf8", label=f"Raw LiDAR pts → PGSR (σ={np.std(sd_mm):.1f} mm)")
    ax.hist(pgsr_to_lidar_signed_mm, bins=bins, density=True, alpha=0.75, color="#10b981",
            label=f"Denoised LiDAR centroid → PGSR\n(med={np.median(pgsr_to_lidar_signed_mm):+.2f} mm, MAE={np.mean(np.abs(pgsr_to_lidar_signed_mm)):.2f} mm)")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax.axvline(np.median(sd_mm), color="#ef4444", linestyle=":", linewidth=1.6, label=f"Signed median = {np.median(sd_mm):+.2f} mm")
    ax.set_title("A. Signed Distance: Livox LiDAR vs. PGSR Mesh")
    ax.set_xlabel("Signed Distance Along Surface Normal (mm)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel B: Spatial error map along trajectory (Z vs X in world coords)
    ax = axes[1]
    sc = ax.scatter(corridor_pts[::3, 2], corridor_pts[::3, 0], c=np.clip(sd_mm[::3], -20, 20),
                    s=1.5, cmap="coolwarm", vmin=-20, vmax=20, alpha=0.8)
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("Signed Residual (mm)")
    ax.set_title("B. Spatial Residual Along Weld Corridor")
    ax.set_xlabel("World Z (m)")
    ax.set_ylabel("World X (m)")
    ax.grid(alpha=0.25)

    # Panel C: Cross-section slice at mid-trajectory showing LiDAR scatter vs crisp PGSR mesh
    ax = axes[2]
    z_mid = float(np.median(m_verts[:, 2]))
    m_slice = m_verts[np.abs(m_verts[:, 2] - z_mid) < 0.008]
    l_slice = corridor_pts[np.abs(corridor_pts[:, 2] - z_mid) < 0.015]
    ax.scatter(l_slice[:, 0] * 1000, l_slice[:, 1] * 1000, s=8, alpha=0.45, color="#f59e0b",
               label=f"Livox Mid-360 pts (±{lidar_intrinsic_sigma_mm:.1f} mm scatter)")
    order = np.argsort(m_slice[:, 0])
    ax.plot(m_slice[order, 0] * 1000, m_slice[order, 1] * 1000, color="#0284c7", linewidth=2.2,
            label="PGSR Extracted Surface Mesh (1.2 mm TSDF)")
    ax.set_title(f"C. Cross-Section Slice (Z = {z_mid:.2f} m)")
    ax.set_xlabel("World X (mm)")
    ax.set_ylabel("World Y (mm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig_path = fig_dir / "lidar_vs_pgsr_mesh_analysis.png"
    plt.savefig(fig_path)
    plt.close(fig)
    print(f"Saved diagnostic plot -> {fig_path}")

    return stats


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    full_mesh_path = HERE / "pgsr_mesh_1p2mm.ply"
    if full_mesh_path.exists():
        print(f"Loading existing full mesh {full_mesh_path}...")
        mesh = o3d.io.read_triangle_mesh(str(full_mesh_path))
        mesh.compute_vertex_normals()
    else:
        mesh = extract_pgsr_tsdf_mesh(voxel_mm=1.2, view_stride=2)
        o3d.io.write_triangle_mesh(str(full_mesh_path), mesh, write_vertex_colors=True, write_vertex_normals=True)

    web_mesh = decimate_preserving_colors(mesh, target_tris=220000)
    web_mesh_path = VIEWER_OUT / "pgsr_mesh.ply"
    write_web_binary_ply_mesh(web_mesh, web_mesh_path)

    stats = evaluate_lidar_vs_surfaces(mesh)
    stats["web_pgsr_mesh_vertices"] = int(len(web_mesh.vertices))
    stats["web_pgsr_mesh_triangles"] = int(len(web_mesh.triangles))
    stats["web_pgsr_mesh_size_mb"] = round(web_mesh_path.stat().st_size / 1e6, 2)
    stats["web_lidar_size_mb"] = round((VIEWER_OUT / "lidar_cloud.ply").stat().st_size / 1e6, 2)

    (HERE / "results_summary.json").write_text(json.dumps(stats, indent=2))
    print(f"\nAll Exp 3 outputs written to {HERE} and {VIEWER_OUT}!")


if __name__ == "__main__":
    main()
