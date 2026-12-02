#!/usr/bin/env python3
"""
High-level 3D Display for Depth Camera (Realtime-ish)

Features:
1. Raw depth camera point cloud (colorized)
2. Rotated point cloud (dominant plane aligned with Z)
3. Weld seam center-line detection (2D & 3D)
4. Optimized for speed:
   - Cache plane rotation (ไม่หา plane ทุกเฟรม)
   - Subsample แถว/คอลัมน์ ใน seam detection
   - ลดจำนวน RANSAC iterations
"""

import numpy as np
import open3d as o3d
from matplotlib import cm
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend
import matplotlib.pyplot as plt
import cv2
import time
import os
import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Float32
from cv_bridge import CvBridge


class ColorizedImageGenerator:
    """Generate colorized depth images for visualization"""

    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        # Fix matplotlib deprecation warning
        try:
            from matplotlib import colormaps
            self.jet_colormap = colormaps['jet']
        except (ImportError, AttributeError):
            self.jet_colormap = cm.get_cmap('jet')

    def generate_colorized_image(self, points, camera_intrinsics,
                                 z_min=None, z_max=None, title=""):
        """Generate colorized image from 3D points in camera frame"""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        if points.size == 0:
            return img

        fx = camera_intrinsics['fx']
        fy = camera_intrinsics['fy']
        cx = camera_intrinsics['cx']
        cy = camera_intrinsics['cy']

        # Project 3D points to 2D image plane
        x_3d, y_3d, z_3d = points[:, 0], points[:, 1], points[:, 2]
        valid_z = z_3d > 0
        if not np.any(valid_z):
            return img

        x_3d = x_3d[valid_z]
        y_3d = y_3d[valid_z]
        z_3d = z_3d[valid_z]

        u = (x_3d * fx / z_3d + cx).astype(int)
        v = (y_3d * fy / z_3d + cy).astype(int)

        valid = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        if not np.any(valid):
            return img

        u_valid = u[valid]
        v_valid = v[valid]
        z_valid = z_3d[valid]

        if z_min is None:
            z_min = float(z_valid.min())
        if z_max is None:
            z_max = float(z_valid.max())

        z_normalized = np.clip(
            (z_valid - z_min) / (z_max - z_min + 1e-6), 0, 1
        )
        colors = self.jet_colormap(z_normalized)[:, :3]
        colors_uint8 = (colors * 255).astype(np.uint8)

        img[v_valid, u_valid] = colors_uint8

        # Add title overlay
        cv2.putText(img, title, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Add point count and depth info
        cv2.putText(img, f"Points: {len(points)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 1)
        cv2.putText(img, f"Z range: {z_min:.3f}-{z_max:.3f}m", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 1)

        return img


def apply_rotation_to_point(point, rotation_matrix, rotation_center):
    """Apply rotation about a center to a point"""
    point_vec = np.asarray(point, dtype=np.float32)
    rotation_center = np.asarray(rotation_center, dtype=np.float32)
    rotation_matrix = np.asarray(rotation_matrix, dtype=np.float32)
    rotated = rotation_matrix @ (point_vec - rotation_center) + rotation_center
    return rotated


class DepthDisplayNode(Node):
    """Depth camera display with raw/rotated views and fast seam detection"""

    def __init__(self):
        super().__init__('depth_display_node')

        # Parameters
        self.declare_parameter('depth_topic', '/camera/depth/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/depth/camera_info')
        self.declare_parameter('raw_image_topic', '/depth_display/raw_colorized')
        self.declare_parameter('rotated_image_topic', '/depth_display/rotated_colorized')
        self.declare_parameter('frame_id', 'camera_link')
        self.declare_parameter('z_min', 0.7)
        self.declare_parameter('z_max', 1.0)

        # Get parameters
        self.depth_topic = self.get_parameter('depth_topic').value
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.raw_image_topic = self.get_parameter('raw_image_topic').value
        self.rotated_image_topic = self.get_parameter('rotated_image_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        self.z_min = self.get_parameter('z_min').value
        self.z_max = self.get_parameter('z_max').value

        # Components
        self.bridge = CvBridge()
        self.fx = self.fy = self.cx = self.cy = None
        self.width = self.height = None
        self.x_lut = self.y_lut = None
        self.image_generator = None

        # Realtime optimization states
        self.frame_count = 0
        self.cached_rotation_matrix = np.eye(3, dtype=np.float32)
        self.cached_rotation_center = np.zeros(3, dtype=np.float32)
        self.update_plane_every = 5    # หา dominant plane ทุก 10 เฟรม
        self.detect_seam_every = 2      # หา seam ทุก 2 เฟรม (เฟรมอื่นใช้เส้นเดิม)
        self.last_seam_result = None
        
        # Feedback Control State
        self.current_sigma = 12.0   # Initial guess for Gaussian width
        
        # FPS Monitoring
        self.fps_start_time = None
        self.fps_frame_count = 0
        
        # Plotting rate limit
        self.last_plot_time = 0.0
        self.plot_interval = 5.0  # seconds
        
        # Output directory for debug plots
        self.output_dir = os.path.join(os.getcwd(), 'debug_plots')
        os.makedirs(self.output_dir, exist_ok=True)
        self.get_logger().info(f"Saving debug plots to: {self.output_dir}")


        # Publishers
        self.raw_image_pub = self.create_publisher(Image, self.raw_image_topic, 10)
        self.rotated_image_pub = self.create_publisher(Image, self.rotated_image_topic, 10)
        self.profile_debug_pub = self.create_publisher(Image, '/depth_display/profile_debug', 10)
        self.seam_dist_pub = self.create_publisher(Float32, '/seam_tracking/distance_from_center_mm', 10)

        # Subscribers
        qos = QoSPresetProfiles.SENSOR_DATA.value
        self.create_subscription(CameraInfo, self.camera_info_topic,
                                 self.camera_info_cb, qos)
        self.create_subscription(Image, self.depth_topic,
                                 self.depth_cb, qos)

        self.get_logger().info('Depth display node started')
        self.get_logger().info(f'Publishing raw colorized image to: {self.raw_image_topic}')
        self.get_logger().info(f'Publishing rotated colorized image to: {self.rotated_image_topic}')
        self.get_logger().info('===================================================')
        self.get_logger().info('Display Features:')
        self.get_logger().info('  ✓ Raw depth camera point cloud')
        self.get_logger().info('  ✓ Point cloud after dominant plane rotation')
        self.get_logger().info('  ✓ Weld seam center-line detection (2D & 3D)')
        self.get_logger().info('  ✓ Optimized: cached plane + subsampled seam detection')
        self.get_logger().info('===================================================')

    def camera_info_cb(self, msg: CameraInfo):
        """Camera info callback"""
        if self.width is not None:
            return

        self.width, self.height = msg.width, msg.height
        self.fx = float(msg.k[0])
        self.fy = float(msg.k[4])
        self.cx = float(msg.k[2])
        self.cy = float(msg.k[5])

        u = np.arange(self.width, dtype=np.float32)
        v = np.arange(self.height, dtype=np.float32)
        self.x_lut = (u - self.cx) / self.fx
        self.y_lut = (v - self.cy) / self.fy

        self.image_generator = ColorizedImageGenerator(self.width, self.height)

        self.get_logger().info(f'Camera initialized: {self.width}x{self.height}')

    def depth_cb(self, msg: Image):
        """Depth image callback"""
        if self.x_lut is None or self.y_lut is None:
            return

        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'CvBridge failed: {e}')
            return

        if depth.ndim != 2:
            return

        # Convert to meters
        z = depth.astype(np.float32)
        if msg.encoding.upper() in ('16UC1', 'TYPE_16UC1'):
            z *= 0.001

        h, w = z.shape
        X_norm, Y_norm = np.meshgrid(self.x_lut, self.y_lut)  # (u-cx)/fx, (v-cy)/fy

        # Filter by depth
        valid_mask = (z > self.z_min) & (z < self.z_max) & (z > 0)

        if not np.any(valid_mask):
            self.get_logger().warn('No valid points in depth range')
            return

        z_valid = z[valid_mask]
        x_valid = X_norm[valid_mask] * z_valid
        y_valid = Y_norm[valid_mask] * z_valid

        pts_raw = np.column_stack([x_valid, y_valid, z_valid])
        
        # --- FPS Calculation ---
        if self.fps_start_time is None:
            self.fps_start_time = self.get_clock().now()
        
        self.fps_frame_count += 1
        now = self.get_clock().now()
        dt = (now - self.fps_start_time).nanoseconds * 1e-9
        
        if dt >= 1.0:
            fps = self.fps_frame_count / dt
            self.get_logger().info(f"Effective FPS: {fps:.2f} Hz")
            self.fps_frame_count = 0
            self.fps_start_time = now
        # -----------------------

        camera_intrinsics = {
            'fx': self.fx, 'fy': self.fy,
            'cx': self.cx, 'cy': self.cy
        }

        # ---------- Raw view ----------
        if self.image_generator is not None:
            raw_img = self.image_generator.generate_colorized_image(
                pts_raw, camera_intrinsics,
                self.z_min, self.z_max,
                "Raw Depth Camera"
            )

            try:
                img_msg = self.bridge.cv2_to_imgmsg(raw_img, encoding='bgr8')
                img_msg.header = msg.header
                img_msg.header.frame_id = self.frame_id
                self.raw_image_pub.publish(img_msg)
            except Exception as e:
                self.get_logger().error(f'Failed to publish raw image: {e}')

        # ---------- Plane rotation (with caching) ----------
        self.frame_count += 1

        need_update_plane = (
            self.frame_count == 1 or
            (self.frame_count % self.update_plane_every == 0) or
            np.allclose(self.cached_rotation_center, 0.0)
        )

        if need_update_plane:
            pts_rotated, transform_info = self._rotate_dominant_plane(pts_raw)
            if pts_rotated.size == 0:
                self.get_logger().warn('Failed to rotate point cloud')
                return

            self.cached_rotation_matrix = transform_info['rotation_matrix']
            self.cached_rotation_center = transform_info['rotation_center']
        else:
            # ใช้ rotation matrix เดิม (เร็ว)
            R = self.cached_rotation_matrix
            c_center = self.cached_rotation_center
            pts_rotated = (R @ (pts_raw - c_center).T).T + c_center
            transform_info = {
                'rotation_matrix': R,
                'rotation_matrix_inv': R.T,
                'rotation_center': c_center,
            }

        # ---------- Rotated view + seam detection ----------
        if self.image_generator is not None:
            rotated_img = self.image_generator.generate_colorized_image(
                pts_rotated, camera_intrinsics,
                self.z_min, self.z_max,
                "After Plane Rotation"
            )

            # Weld seam detection (เฟรมเว้นเฟรม)
            if self.frame_count % self.detect_seam_every == 0:
                seam_result = self._detect_seam_line(pts_rotated, camera_intrinsics)
                self.last_seam_result = seam_result
            else:
                seam_result = self.last_seam_result

            if seam_result is not None and seam_result.get('line_uv') is not None:
                (x1, y1), (x2, y2) = seam_result['line_uv']
                # Draw fitting line (Thicker, clearer)
                cv2.line(rotated_img, (x1, y1), (x2, y2),
                         (255, 0, 0), 3) # Blue line, thickness 3
                
                # Draw small dots for points used in RANSAC
                points_uv = seam_result.get('points_uv')
                if points_uv is not None:
                    # Draw every 2nd point to reduce clutter
                    for pu, pv in points_uv[::2].astype(int):
                        if 0 <= pu < self.width and 0 <= pv < self.height:
                            cv2.circle(rotated_img, (pu, pv), 1, (0, 255, 255), -1) # Yellow dots, radius 1
                
                # Draw center line (Yellow)
                center_x = self.width // 2
                cv2.line(rotated_img, (center_x, 0), (center_x, self.height), (0, 255, 255), 2)

                p3 = seam_result.get('line_point_3d')
                d3 = seam_result.get('line_dir_3d')
                length = seam_result.get('length', 0.0)

                if p3 is not None:
                    # Calculate distance to center (X=0) in cm (Scaled by 10.0 as per user request)
                    dist_cm = p3[0] * 10.0
                    
                    # Display info near seam
                    # info_text = f"X:{p3[0]:.3f} Y:{p3[1]:.3f} Z:{p3[2]:.3f} L:{length:.3f}m"
                    
                    # Calculate text position (near the center of the line)
                    # text_x = int((x1 + x2) / 2)
                    # text_y = int((y1 + y2) / 2) - 10
                    
                    # Ensure text is within image bounds
                    # text_x = max(10, min(text_x, self.width - 200))
                    # text_y = max(20, min(text_y, self.height - 10))

                    # cv2.putText(rotated_img, info_text, (text_x, text_y),
                    #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                    # Display Top Info in Red (Reduced text)
                    cv2.putText(rotated_img, f"Error center: {dist_cm:.2f} cm", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    
                    # Display Seam Width Info
                    width_px = seam_result.get('avg_width_px', 0.0)
                    if width_px > 0:
                        # Consistent scaling with other properties (approx 1 unit = 10cm?? sticking to code logic *10.0)
                        # width_m = width_px * z / fx
                        seam_width_val = (width_px * p3[2] / self.fx) * 10.0
                        cv2.putText(rotated_img, f"Seam width: {seam_width_val:.2f} cm", (10, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                    self.get_logger().info(
                        f"Seam: Dist={dist_cm:.2f}cm",
                        throttle_duration_sec=1.0
                    )

                    # Publish distance from center in mm
                    dist_msg = Float32()
                    dist_msg.data = float(dist_cm * 10.0) # cm to mm
                    self.seam_dist_pub.publish(dist_msg)

            try:
                img_msg = self.bridge.cv2_to_imgmsg(rotated_img, encoding='bgr8')
                img_msg.header = msg.header
                img_msg.header.frame_id = self.frame_id
                self.rotated_image_pub.publish(img_msg)
            except Exception as e:
                self.get_logger().error(f'Failed to publish rotated image: {e}')

        self.get_logger().info(
            f'Processed frame: {len(pts_raw)} raw points, {len(pts_rotated)} rotated points',
            throttle_duration_sec=1.0
        )

    def _rotate_dominant_plane(self, pts):
        """Rotate point cloud to align dominant plane normal with camera Z"""
        if pts.shape[0] < 3:
            return pts.copy(), {
                'rotation_matrix': np.eye(3, dtype=np.float32),
                'rotation_matrix_inv': np.eye(3, dtype=np.float32),
                'rotation_center': np.zeros(3, dtype=np.float32)
            }

        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))

        # Downsample for faster plane fitting
        downsampled_pcd = pcd.voxel_down_sample(voxel_size=0.03)
        if len(downsampled_pcd.points) < 3:
            downsampled_pcd = pcd

        try:
            # Find dominant plane (ลด iterations เพื่อความเร็ว)
            plane_model, inliers = downsampled_pcd.segment_plane(
                distance_threshold=0.01,
                ransac_n=3,
                num_iterations=200
            )
        except Exception:
            return pts.copy(), {
                'rotation_matrix': np.eye(3, dtype=np.float32),
                'rotation_matrix_inv': np.eye(3, dtype=np.float32),
                'rotation_center': np.zeros(3, dtype=np.float32)
            }

        if len(inliers) < 3:
            return pts.copy(), {
                'rotation_matrix': np.eye(3, dtype=np.float32),
                'rotation_matrix_inv': np.eye(3, dtype=np.float32),
                'rotation_center': np.zeros(3, dtype=np.float32)
            }

        # Get plane normal
        normal = np.asarray(plane_model[:3], dtype=np.float64)
        normal_norm = np.linalg.norm(normal)
        if normal_norm < 1e-6:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            normal /= normal_norm

        # Calculate rotation to align plane normal with Z axis
        target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v = np.cross(normal, target)
        s = np.linalg.norm(v)
        c = float(np.dot(normal, target))

        if s < 1e-6:
            rotation_matrix = np.eye(3, dtype=np.float64)
        else:
            vx = np.array([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ], dtype=np.float64)
            rotation_matrix = (
                np.eye(3, dtype=np.float64) +
                vx +
                vx @ vx * ((1 - c) / (s ** 2))
            )

        # Additional rotation: rotate X axis by 180 degrees
        x_rotation = np.array([
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0]
        ], dtype=np.float64)

        # Combine rotations: X rotation first, then plane alignment
        rotation_matrix = rotation_matrix @ x_rotation

        # Apply rotation
        rotation_center = np.asarray(pcd.get_center(), dtype=np.float64)
        pcd.rotate(rotation_matrix, center=rotation_center)
        pts_rotated = np.asarray(pcd.points).astype(np.float32)

        transform_info = {
            'rotation_matrix': rotation_matrix.astype(np.float32),
            'rotation_matrix_inv': rotation_matrix.T.astype(np.float32),
            'rotation_center': rotation_center.astype(np.float32),
        }

        return pts_rotated, transform_info

    def _detect_seam_line(self, pts_rotated, camera_intrinsics):
        """
            Detect weld seam as a straight line in image space (u,v),
            then lift back to 3D.

            Algorithm (per row):
            1) สร้าง z_map (average depth per pixel)
            2) coarse หาแถวของรอยเชื่อมด้วย left/right depth difference
            3) ใน window รอบ ๆ ตำแหน่งนั้น:
                - เติม NaN ด้วย interpolation
                - หา gradient ตามแนว u
                - หา c_left = จุด gradient + มากสุด (ขอบหนึ่ง)
                    และ c_right = gradient - มากสุด (อีกขอบ)
                - center = (c_left + c_right)/2 -> กลางรอยเชื่อม
            4) Fit เส้นตรงจาก center ทั้งหมดด้วย RANSAC + TLS
            5) ย้อนกลับไป fit 3D line จากจุด center 3D

            Returns:
                dict or None:
                    {
                    'line_uv': ((x1, y1), (x2, y2)),        # 2D endpoints (pixels)
                    'points_uv': Nx2 array of inlier centers,
                    'line_point_3d': (3,),                  # 3D point on line
                    'line_dir_3d': (3,),                    # 3D direction (unit)
                    'length': float,                        # Length of the seam segment
                    }
            """
        if pts_rotated.size == 0 or self.width is None or self.height is None:
            return None

        fx = camera_intrinsics['fx']
        fy = camera_intrinsics['fy']
        cx = camera_intrinsics['cx']
        cy = camera_intrinsics['cy']

        x = pts_rotated[:, 0]
        y = pts_rotated[:, 1]
        z = pts_rotated[:, 2]

        valid_z = z > 0
        if not np.any(valid_z):
            return None

        x = x[valid_z]
        y = y[valid_z]
        z = z[valid_z]

        # project to image plane
        u = (x * fx / (z + 1e-6) + cx).astype(np.int32)
        v = (y * fy / (z + 1e-6) + cy).astype(np.int32)

        h, w = self.height, self.width
        valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)

        if not np.any(valid):
            return None

        u_valid = u[valid]
        v_valid = v[valid]
        z_valid = z[valid]

        # build mean z-map per pixel
        z_sum = np.zeros((h, w), dtype=np.float32)
        z_count = np.zeros((h, w), dtype=np.int32)

        np.add.at(z_sum, (v_valid, u_valid), z_valid)
        np.add.at(z_count, (v_valid, u_valid), 1)

        z_map = z_sum / np.maximum(z_count, 1)
        z_map[z_count == 0] = np.nan

        centers = []
        widths_px = []  # Store measured FWHM for each row
        
        k = 15          # half-window (Increased from 5 to 15 for wider beads)
        ROW_STEP = 2    # subsample rows
        COL_STEP = 2    # subsample columns
        EDGE_WIN = 40   # window for gradient search (Increased from 20 to 40)

        for row in range(0, h, ROW_STEP):
            row_vals = z_map[row, :]
            # ถ้า NaN เยอะเกินไป ข้าม
            if np.isnan(row_vals).mean() > 0.7:
                continue

            # ---------- 1) เติม NaN ด้วย interpolation ----------
            row_filled = row_vals.copy()
            nan_mask = np.isnan(row_filled)
            if np.all(nan_mask):
                continue

            valid_idx = np.where(~nan_mask)[0]
            valid_vals = row_filled[valid_idx]

            # interpolate ไปยังตำแหน่งที่เป็น NaN
            if np.any(nan_mask):
                interp_idx = np.where(nan_mask)[0]
                row_filled[nan_mask] = np.interp(
                    interp_idx.astype(np.float32),
                    valid_idx.astype(np.float32),
                    valid_vals.astype(np.float32)
                )

            # ---------- 2) Signal Processing Pipeline ----------
            # 1. Detrend (remove plate curvature)
            # 2. Matched Filter (Gaussian template)
            # 3. Peak Detection
            
            # Prepare data
            valid_mask = ~np.isnan(row_filled)
            if np.sum(valid_mask) < 20:
                continue
                
            x_all = np.arange(w)
            z_all = row_filled.copy()
            
            # Interpolate NaNs for signal processing
            if np.any(~valid_mask):
                z_all[~valid_mask] = np.interp(
                    x_all[~valid_mask],
                    x_all[valid_mask],
                    z_all[valid_mask]
                )
            
            # 2.1 Detrending
            # Fit polynomial (deg 2) to the whole row to capture plate curvature
            try:
                p = np.polyfit(x_all, z_all, 2)
                trend = np.polyval(p, x_all)
                # Subtract trend.
                # Weld bead is a "bump" (closer to camera -> lower Z).
                # So (z - trend) would be negative at the bead.
                # We want a positive peak, so: y_detrend = -(z - trend)
                y_detrend = -(z_all - trend)
            except:
                continue
                
            # 2.2 Matched Filter
            # Create Gaussian template
            # Width ~ 10-15% of image width (640px) -> ~60-90px
            # Sigma ~ Width / 6 -> 10-15px
            sigma = self.current_sigma # Use feedback-adjusted sigma
            kernel_size = int(6 * sigma)
            if kernel_size % 2 == 0: kernel_size += 1
            
            x_k = np.arange(kernel_size) - (kernel_size - 1) / 2
            gaussian_kernel = np.exp(-0.5 * (x_k / sigma)**2)
            # Normalize kernel? Not strictly necessary for peak finding, but good for scaling
            # gaussian_kernel /= gaussian_kernel.sum()
            
            # Correlate (using valid mode then padding? or same mode)
            # numpy correlate 'same' is slow? convolve is better.
            # Correlation with symmetric kernel is same as convolution.
            y_corr = np.convolve(y_detrend, gaussian_kernel, mode='same')
            
            # 2.3 Peak Detection
            # Find global min in the correlation signal (User says "lowest green")
            # This implies the seam is a Groove (High Z), not a Bead.
            
            edge_ignore = kernel_size // 2 + 10
            if edge_ignore >= w // 2:
                continue
                
            roi_corr = y_corr[edge_ignore:-edge_ignore]
            if roi_corr.size == 0:
                continue
                
            # Find min index in ROI
            min_idx_roi = np.argmin(roi_corr)
            min_val = roi_corr[min_idx_roi]
            
            # Global index
            center_col = min_idx_roi + edge_ignore
            
            # Refine center?
            # Fit a parabola to the correlation valley
            if 0 < center_col < w - 1:
                # 3 points around valley
                x_sub = np.arange(center_col - 1, center_col + 2)
                y_sub = y_corr[center_col - 1 : center_col + 2]
                try:
                    p_peak = np.polyfit(x_sub, y_sub, 2)
                    # Vertex of ax^2 + bx + c is at -b/2a
                    a_pk, b_pk, c_pk = p_peak
                    if a_pk > 0: # It must be a valley (concave up)
                        refined_center = -b_pk / (2 * a_pk)
                        if abs(refined_center - center_col) < 1.0:
                            center_col = int(round(refined_center))
                except:
                    pass

            centers.append((center_col, row))
            
            # ---------- Measure Width (FWHM) in Detrended Signal ----------
            try:
                # y_detrend is inverted groove (negative values). Peak is minimum.
                # We find width at half the peak depth.
                peak_val = y_detrend[center_col] # Should be negative
                if peak_val < 0: # Verify it is a groove
                    half_val = peak_val * 0.1
                    
                    # Search Left
                    w_left = center_col
                    while w_left > 0 and y_detrend[w_left] < half_val:
                        w_left -= 1
                        
                    # Search Right
                    w_right = center_col
                    while w_right < w - 1 and y_detrend[w_right] < half_val:
                        w_right += 1
                        
                    measured_w = w_right - w_left
                    if 2.0 < measured_w < 100.0: # Sanity check
                         widths_px.append(measured_w)
            except Exception:
                pass

            # Debug Visualization for Middle Row
            if abs(row - h // 2) < ROW_STEP:
                self._publish_profile_debug(
                    z_all, trend, y_detrend, y_corr, center_col, w
                )

        if len(centers) < 2:
            return None

        centers = np.array(centers, dtype=np.float32)  # (N, 2) in (u, v)

        # ---------- 4) RANSAC + TLS line fit in 2D ----------
        def fit_line_tls_2d(points):
            c = points.mean(axis=0)
            d = points - c
            _, _, vh = np.linalg.svd(d)
            direction = vh[0, :]  # (dx, dy)
            direction /= np.linalg.norm(direction) + 1e-9
            return c, direction

        best_inliers = None
        num_points = len(centers)
        if num_points < 2:
            return None

        rng = np.random.default_rng()

        for _ in range(80):  # พอแล้วสำหรับเส้นเดียวตรง ๆ
            idx = rng.choice(num_points, size=2, replace=False)
            p0 = centers[idx]

            c_tmp, dir_tmp = fit_line_tls_2d(p0)

            v_pts = centers - c_tmp  # (N,2)
            cross = v_pts[:, 0] * dir_tmp[1] - v_pts[:, 1] * dir_tmp[0]
            dist = np.abs(cross)

            inlier_mask = dist < 2.0  # 2 px threshold
            inliers = centers[inlier_mask]

            if best_inliers is None or len(inliers) > len(best_inliers):
                best_inliers = inliers

        if best_inliers is None or len(best_inliers) < 2:
            return None

        # refine final model
        c_final, dir_final = fit_line_tls_2d(best_inliers)

        # endpoints for drawing (based on inlier range)
        t_vals = np.dot(best_inliers - c_final, dir_final)
        t_min, t_max = float(t_vals.min()), float(t_vals.max())

        p1 = c_final + t_min * dir_final
        p2 = c_final + t_max * dir_final

        p1_uv = (int(round(p1[0])), int(round(p1[1])))
        p2_uv = (int(round(p2[0])), int(round(p2[1])))

        # ---------- 5) lift inlier centers back to 3D and fit 3D line ----------
        pts3d = []
        for (uu, vv) in best_inliers.astype(int):
            if uu < 0 or uu >= w or vv < 0 or vv >= h:
                continue
            z_val = z_map[vv, uu]
            if np.isnan(z_val):
                continue
            xd = (uu - cx) / fx
            yd = (vv - cy) / fy
            X = xd * z_val
            Y = yd * z_val
            pts3d.append([X, Y, z_val])

        if len(pts3d) < 2:
            return {
                'line_uv': (p1_uv, p2_uv),
                'points_uv': best_inliers,
                'line_point_3d': None,
                'line_dir_3d': None,
                'length': 0.0,
            }

        pts3d = np.array(pts3d, dtype=np.float32)

        c3 = pts3d.mean(axis=0)
        d3 = pts3d - c3
        _, _, vh3 = np.linalg.svd(d3)
        dir3 = vh3[0, :]
        dir3 /= np.linalg.norm(dir3) + 1e-9


        
        # Feedback Loop: Update sigma for next frame
        if widths_px:
            avg_w = np.mean(widths_px)
            # FWHM ~ 2.355 * sigma
            target_sigma = avg_w / 2.355
            
            # Smooth update (Alpha filter)
            alpha = 0.1
            self.current_sigma = (1.0 - alpha) * self.current_sigma + alpha * target_sigma
            
            # Clamp to reasonable range
            self.current_sigma = max(3.0, min(self.current_sigma, 20.0))
            
        return {
            'line_uv': (p1_uv, p2_uv),
            'points_uv': best_inliers,
            'line_point_3d': c3,
            'line_dir_3d': dir3,
            'length': float(np.linalg.norm(pts3d[-1] - pts3d[0])),
            'avg_width_px': float(np.mean(widths_px)) if widths_px else 0.0
        }


    def _publish_profile_debug(self, z_all, trend, y_detrend, y_corr, center_x, width):
        """
        Publish a Matplotlib plot of the signal processing steps (IROS style).
        """
        now = time.time()
        if now - self.last_plot_time < self.plot_interval:
            return
        self.last_plot_time = now

        # IROS-like style configuration
        plt.style.use('default') 
        # Set fonts to look more academic (Approximating Times New Roman or similar serif)
        plt.rcParams.update({
            'font.family': 'serif',
            'font.size': 10,
            'axes.linewidth': 1,
            'grid.alpha': 0.5,
        })

        # Aspect Ratio 1.25 : 1 (Width : Height) -> e.g., 10 x 8
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        x_indices = np.arange(width)

        # 1. Top Panel: Raw Z + Trend
        axs[0].plot(x_indices, z_all, label='Raw Z', color='gray', alpha=0.7, linewidth=1.5)
        axs[0].plot(x_indices, trend, label='Trend', color='blue', linestyle='--', linewidth=2.5)
        axs[0].set_ylabel('Depth (m)')
        axs[0].legend(loc='upper right', frameon=True, fontsize=8)
        axs[0].set_title('Raw Depth & Trend Estimation', fontsize=12)
        axs[0].grid(False) # Removed grid

        # 2. Middle Panel: Detrended Signal (Inverted as requested)
        # Original logic: y_detrend was negative for groove. Inverse -> Positive for groove.
        axs[1].plot(x_indices, -y_detrend, label='Detrended (Inverted)', color='#D4AC0D', linewidth=2.5) # Thicker line
        axs[1].axvline(x=center_x, color='red', linestyle=':', alpha=0.6, label='Center', linewidth=2.0)
        axs[1].set_ylabel('Amplitude')
        axs[1].legend(loc='upper right', frameon=True, fontsize=8)
        axs[1].set_title('Detrended Signal (Bead/Groove Enhancement)', fontsize=12)
        axs[1].grid(False) # Removed grid

        # 3. Bottom Panel: Correlation (Inverted as requested)
        axs[2].plot(x_indices, -y_corr, label='Matched Filter (Inverted)', color='green', linewidth=2.5) # Thicker line
        axs[2].axvline(x=center_x, color='red', linestyle='--', linewidth=2.0, label='Detected Center')
        axs[2].set_ylabel('Correlation')
        axs[2].set_xlabel('Column Index (u)')
        axs[2].legend(loc='upper right', frameon=True, fontsize=8)
        axs[2].set_title('Matched Filter Response', fontsize=12)
        axs[2].grid(False) # Removed grid

        # Tight layout
        plt.tight_layout()

        # Save to file
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.output_dir, f"plot_{timestamp}.png")
        npy_filepath = os.path.join(self.output_dir, f"plot_{timestamp}.npy")
        
        try:
            fig.savefig(filepath)
            
            # Save raw data as npy (dictionary)
            np.save(npy_filepath, {
                'z_all': z_all,
                'trend': trend,
                'y_detrend': y_detrend,
                'y_corr': y_corr,
                'center_x': center_x,
                'width': width,
                'x_indices': x_indices
            })
            # self.get_logger().info(f"Saved debug plot: {filepath}")
        except Exception as e:
            self.get_logger().warn(f"Failed to save plot/data: {e}")

        # Render to buffer
        fig.canvas.draw()
        img_buffer = np.asarray(fig.canvas.buffer_rgba()) 
        
        # Convert RGBA to BGR for OpenCV/ROS
        img_bgr = cv2.cvtColor(img_buffer, cv2.COLOR_RGBA2BGR)

        # Close figure
        plt.close(fig)
        
        # Publish
        try:
            msg = self.bridge.cv2_to_imgmsg(img_bgr, encoding="bgr8")
            self.profile_debug_pub.publish(msg)
        except Exception:
            pass


def main():
    """Main function"""
    rclpy.init()

    print("=" * 70)
    print("Depth Camera 3D Display (Optimized)")
    print("=" * 70)
    print("Features:")
    print("  ✓ Raw depth camera point cloud display")
    print("  ✓ Point cloud after dominant plane rotation")
    print("  ✓ Weld seam center-line detection (2D & 3D)")
    print("  ✓ Cached plane rotation + subsampled seam detection")
    print("\nPublished Topics:")
    print("  - /depth_display/raw_colorized (Raw depth view)")
    print("  - /depth_display/rotated_colorized (Rotated + seam line)")
    print("\nPress Ctrl+C to exit")
    print("=" * 70)

    node = DepthDisplayNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

