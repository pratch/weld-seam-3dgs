# Robot vs Seam Position Comparison Script with Circle Fitting Visualization
# This script:
# 1. Tracks Robot Position (FAST-LIO2) and Seam Position.
# 2. Reconstructs the corrected seam path.
# 3. Automatically visualizes the results with 3D Circle Fitting (RANSAC) at the end.
import rclpy
from rclpy.node import Node
import numpy as np
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Float32
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import tf_transformations
import tf_transformations
# matplotlib imports
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Try importing 3D plotting toolkit, fallback to 2D if it fails (common env issue)
HAS_3D = False
try:
    from mpl_toolkits.mplot3d import Axes3D
    HAS_3D = True
except ImportError:
    print("Warning: Failed to import Axes3D. 3D plotting will be disabled.")
except Exception as e:
    print(f"Warning: Error importing Axes3D: {e}. 3D plotting will be disabled.")

from datetime import datetime
import os
import signal
import sys
import threading
import time
import cv2
# scipy imports removed (unused)
# ==========================================
# Main Node Class
# ==========================================
class RobotSeamComparison(Node):
    def __init__(self):
        super().__init__('robot_seam_comparison')
        self.frame_id_odom = None
        # Storage for robot trajectory
        self.robot_positions = []  # [(x, y, z)]
        self.robot_orientations = []  # [(roll, pitch, yaw)]
        self.robot_timestamps = []
        # Storage for seam positions
        self.seam_offsets = []  # offset in camera frame (x direction)
        self.seam_timestamps = []
        self.seam_world_positions = []  # transformed to world frame
        # Latest robot pose for seam transformation
        self.latest_robot_position = None
        self.latest_robot_orientation = None
        # Output directory
        self.output_dir = "./comparison_results"
        os.makedirs(self.output_dir, exist_ok=True)
        # Auto-save settings
        self.last_data_time = None
        self.min_points_before_save = 50
        self.no_data_timeout = 5.0
        self.shutdown_requested = False
        # Image saving settings
        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_image_timestamp = None
        self.centered_images_dir = f"{self.output_dir}/centered_images"
        os.makedirs(self.centered_images_dir, exist_ok=True)
        self.centered_image_count = 0
        self.centered_threshold_mm = 10.0  # Save image when offset ≤ 10mm
        # Subscribe to robot odometry
        self.odom_sub = self.create_subscription(
            Odometry, '/Odometry', self.odom_callback, 10)
        # Subscribe to seam distance from center (in mm)
        self.seam_sub = self.create_subscription(
            Float32, '/seam_tracking/distance_from_center_mm', self.seam_callback, 10)
        # Subscribe to colorized depth image for saving centered images
        self.image_sub = self.create_subscription(
            Image, '/seam_tracking/colorized_depth', self.image_callback, 10)
        # Start monitoring thread
        self.monitor_thread = threading.Thread(target=self._monitor_data_stream, daemon=True)
        self.monitor_thread.start()
        self.get_logger().info('Robot-Seam Comparison Node Started')
        self.get_logger().info(f'Output directory: {self.output_dir}')

        self.declare_parameter('robot_mode', 'circum')
        self.robot_mode = self.get_parameter('robot_mode').value
        self.get_logger().info(f'Robot Mode: {self.robot_mode} (long=Line Fit, circum=Circle Fit)')
        # Motion filtering parameters
        self.declare_parameter('min_motion_th', 0.005)  # 5mm
        self.declare_parameter('allow_backward', True)
        self.declare_parameter('max_gap_th', 0.2) # 20cm gap threshold for reset
        self.min_motion_th = self.get_parameter('min_motion_th').value
        self.allow_backward = self.get_parameter('allow_backward').value
        self.max_gap_th = self.get_parameter('max_gap_th').value
        self.get_logger().info(f'Motion Filter: min_dist={self.min_motion_th}m, allow_backward={self.allow_backward}, max_gap={self.max_gap_th}m')

        self.last_accepted_position = None

        # Seam sampling parameters
        self.declare_parameter('seam_sampling_dist', 0.05) # 5cm
        self.seam_sampling_dist = self.get_parameter('seam_sampling_dist').value
        self.last_sampled_robot_pos = None
        self.get_logger().info(f'Seam Sampling: dist={self.seam_sampling_dist}m (based on Robot Travel)')

        # Real-time RANSAC state (kept for visualization in Rviz if needed, though we focus on circle now)
        self.raw_seam_history = []
        self.segments = [[]]
        self.current_line_params = None
        self.fit_line_every_n = 10
        self.seam_update_count = 0
        self.ransac_threshold = 0.02

        self.get_logger().info('Subscribing to:')
        self.get_logger().info('  - /Odometry (Robot Position from FAST-LIO2)')
        self.get_logger().info('  - /seam_tracking/distance_from_center_mm (Seam Detection in mm)')
        # Publishers for Rviz
        self.robot_path_pub = self.create_publisher(Path, '/viz/robot_path', 10)
        self.corrected_path_pub = self.create_publisher(Path, '/viz/corrected_seam_path', 10)
        self.corrected_path_markers_pub = self.create_publisher(Marker, '/viz/corrected_seam_path_marker', 10)

        self.robot_path_msg = Path()
        self.corrected_path_msg = Path()
    def odom_callback(self, msg: Odometry):
        """Process robot odometry from FAST-LIO2"""
        self.last_data_time = time.time()
        # Extract position
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        z = msg.pose.pose.position.z
        # Extract orientation
        orientation_q = msg.pose.pose.orientation
        orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        # Store full quaternion for 3D transformation
        self.latest_robot_orientation = orientation_list

        # Extract timestamp
        timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        # Motion Filtering Logic
        current_pos = np.array([x, y, z])
        should_accept = False
        if self.last_accepted_position is None:
            should_accept = True
        else:
            # Calculate distance moved
            dist = np.linalg.norm(current_pos - self.last_accepted_position)

            # Check for large gap (Reset Condition -> New Segment)
            if dist > self.max_gap_th:
                self.get_logger().warn(f'Large gap detected ({dist:.3f}m > {self.max_gap_th}m). Starting new segment.')
                self.segments.append([])
                should_accept = True

            elif dist >= self.min_motion_th:
                if self.allow_backward:
                    should_accept = True
                else:
                    # Check direction relative to heading
                    # We need yaw for this check, extract it from the stored quaternion
                    (_, _, yaw) = tf_transformations.euler_from_quaternion(self.latest_robot_orientation)
                    heading_vec = np.array([np.cos(yaw), np.sin(yaw), 0.0])
                    move_vec = current_pos - self.last_accepted_position
                    move_vec[2] = 0.0
                    dot_prod = np.dot(move_vec, heading_vec)

                    if dot_prod > 0:
                        should_accept = True
        if should_accept:
            self.last_accepted_position = current_pos

            # Store robot data
            self.robot_positions.append([x, y, z])
            self.robot_orientations.append(orientation_list)
            self.robot_timestamps.append(timestamp)
            # Update latest pose for seam transformation
            self.latest_robot_position = np.array([x, y, z])
            # self.latest_robot_orientation is already updated at the top
            if len(self.robot_positions) % 50 == 0:
                self.get_logger().info(
                    f'Robot: {len(self.robot_positions)} points | '
                    f'Seam: {len(self.seam_offsets)} points | '
                    f'Centered images: {self.centered_image_count}'
                )
            # Publish Robot Path
            if self.frame_id_odom is None:
                 self.frame_id_odom = msg.header.frame_id
                 self.robot_path_msg.header.frame_id = self.frame_id_odom

            self.robot_path_msg.header.stamp = msg.header.stamp
            pose_stamped = PoseStamped()
            pose_stamped.header = msg.header
            pose_stamped.pose = msg.pose.pose
            self.robot_path_msg.poses.append(pose_stamped)
            self.robot_path_pub.publish(self.robot_path_msg)
    def image_callback(self, msg: Image):
        """Store latest colorized depth image for saving when centered"""
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_image_timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        except Exception as e:
            self.get_logger().error(f'Failed to convert image: {e}')
    def seam_callback(self, msg: Float32):
        """Process seam distance from center (in mm)"""
        self.last_data_time = time.time()
        seam_distance_mm = msg.data

        self.get_logger().info(
            f'[SEAM CB] Received seam dist={seam_distance_mm:.2f}mm, '
            f'robot_pos={self.latest_robot_position is not None}, '
            f'path_points={len(self.corrected_path_msg.poses)}',
            throttle_duration_sec=1.0
        )

        # Skip invalid detections
        if not np.isfinite(seam_distance_mm):
            self.get_logger().warn('[SEAM CB] Skipping: non-finite distance')
            return
        # Convert mm to meters for internal calculations
        seam_offset_m = seam_distance_mm / 1000.0
        timestamp = self.get_clock().now().nanoseconds * 1e-9
        # Transform seam position to world frame if we have robot pose
        if self.latest_robot_position is not None and self.latest_robot_orientation is not None:
            seam_world_pos = self._transform_seam_to_world(
                seam_offset_m,
                self.latest_robot_position,
                self.latest_robot_orientation
            )
            # Distance-based sampling (Based on Robot Travel)
            should_save_seam = False
            if self.last_sampled_robot_pos is None:
                should_save_seam = True
            else:
                # Check how far the ROBOT has moved since the last sample
                dist = np.linalg.norm(self.latest_robot_position - self.last_sampled_robot_pos)
                if dist >= self.seam_sampling_dist:
                    should_save_seam = True
            if should_save_seam:
                self.last_sampled_robot_pos = self.latest_robot_position.copy()
                self.seam_world_positions.append(seam_world_pos)

                # Add to current segment for potential real-time use
                self.segments[-1].append(seam_world_pos)

                # Publish raw corrected point for visualization
                if self.frame_id_odom is not None:
                    pose_stamped = PoseStamped()
                    pose_stamped.header.frame_id = self.frame_id_odom
                    pose_stamped.header.stamp = self.get_clock().now().to_msg()
                    pose_stamped.pose.position.x = seam_world_pos[0]
                    pose_stamped.pose.position.y = seam_world_pos[1]
                    pose_stamped.pose.position.z = seam_world_pos[2]
                    pose_stamped.pose.orientation.w = 1.0

                    # We can append to path or just publish the latest point if we want
                    # For now, let's keep it simple and just append to the path message
                    # Note: This path grows indefinitely in memory, which is fine for short tests
                    self.corrected_path_msg.header.frame_id = self.frame_id_odom
                    self.corrected_path_msg.header.stamp = self.get_clock().now().to_msg()
                    self.corrected_path_msg.poses.append(pose_stamped)
                    self.corrected_path_pub.publish(self.corrected_path_msg)

                    self.get_logger().info(
                        f'[SEAM PATH] Added point #{len(self.corrected_path_msg.poses)} '
                        f'world=({seam_world_pos[0]:.3f}, {seam_world_pos[1]:.3f}, {seam_world_pos[2]:.3f})'
                    )
                else:
                    self.get_logger().warn('[SEAM PATH] Skipping publish: frame_id_odom is None')
            else:
                self.get_logger().debug(f'[SEAM CB] Skipping point due to sampling distance. Robot moved {dist:.3f}m, need {self.seam_sampling_dist:.3f}m.')
                # We still append None to keep indices aligned if we were using indices,
                # but here we are appending to separate lists.
                # Wait, the original code appended to seam_world_positions unconditionally.
                # If we skip here, we must NOT append to seam_offsets and seam_timestamps either?
                # Actually, the original code structure:
                #   seam_offsets.append(...)
                #   seam_timestamps.append(...)
                #   if robot_pose: seam_world_positions.append(...)
                #   else: seam_world_positions.append(None)
                #
                # To keep it consistent, we should only append to ALL lists if we decide to save.
                # So we need to move the append logic inside this block.
                pass
                # Also append to the raw data lists here to keep them in sync with world positions
                self.seam_offsets.append(seam_offset_m)
                self.seam_timestamps.append(timestamp)
        else:
            # If no robot pose, we can't calculate world pos, so we can't check distance.
            # We skip saving in this case to avoid "floating" seam points without world coords.
            pass
        # Save image if robot is centered (offset ≤ 10mm)
        if abs(seam_distance_mm) <= self.centered_threshold_mm and self.latest_image is not None:
            self._save_centered_image(seam_distance_mm)
    def _save_centered_image(self, offset_mm):
        """Save image when robot is centered on seam"""
        if self.latest_image is None:
            return
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{self.centered_images_dir}/centered_{self.centered_image_count:04d}_{offset_mm:+.1f}mm_{timestamp_str}.png"
        # Add offset text to image
        img_with_text = self.latest_image.copy()
        text = f"Offset: {offset_mm:+.2f}mm (CENTERED)"
        cv2.putText(img_with_text, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        # Add frame number
        frame_text = f"Frame: {self.centered_image_count}"
        cv2.putText(img_with_text, frame_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imwrite(filename, img_with_text)
        self.centered_image_count += 1
        if self.centered_image_count % 10 == 0:
            self.get_logger().info(f'Saved {self.centered_image_count} centered images')
    def _transform_seam_to_world(self, seam_offset_x, robot_pos, robot_orient_quat):
        """Transform seam position from camera frame to world frame using full 3D rotation"""
        # Convert quaternion to rotation matrix (4x4)
        rot_matrix_4x4 = tf_transformations.quaternion_matrix(robot_orient_quat)
        rot_matrix_3x3 = rot_matrix_4x4[:3, :3]

        # Define offset in Robot Body Frame
        # Assuming Body Frame: X=Forward, Y=Left, Z=Up
        # Seam Offset is lateral distance. 
        # Based on previous analysis: Positive Offset -> Right Side -> -Y direction
        offset_body = np.array([0.0, -seam_offset_x, 0.0])

        # Rotate offset to World Frame
        offset_world = np.dot(rot_matrix_3x3, offset_body)

        seam_world = robot_pos + offset_world
        return seam_world
    def _monitor_data_stream(self):
        """Monitor data stream and trigger auto-save"""
        while not self.shutdown_requested:
            time.sleep(0.5)
            if (self.last_data_time is not None and
                len(self.robot_positions) >= self.min_points_before_save):
                time_since_last = time.time() - self.last_data_time
                if time_since_last >= self.no_data_timeout:
                    print(f"\n{'='*60}")
                    print(f"AUTO-SAVE TRIGGERED - No data for {self.no_data_timeout}s")
                    print(f"Robot points: {len(self.robot_positions)}")
                    print(f"Seam points: {len(self.seam_offsets)}")
                    print(f"{'='*60}")
                    self.save_and_plot()
                    self.last_data_time = None
                    print("Auto-save completed. Press Ctrl+C to stop.\n")
    def save_and_plot(self):
        """Save data and create comparison plots"""
        if len(self.robot_positions) == 0:
            self.get_logger().warn('No data to save')
            return
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Convert to numpy arrays
        robot_pos_array = np.array(self.robot_positions)
        robot_orient_array = np.array(self.robot_orientations)
        robot_time_array = np.array(self.robot_timestamps)
        # Filter valid seam positions
        valid_seam_indices = [i for i, pos in enumerate(self.seam_world_positions) if pos is not None]
        if len(valid_seam_indices) > 0:
            seam_pos_array = np.array([self.seam_world_positions[i] for i in valid_seam_indices])
            seam_time_array = np.array([self.seam_timestamps[i] for i in valid_seam_indices])
            seam_offset_array = np.array([self.seam_offsets[i] for i in valid_seam_indices])
        else:
            seam_pos_array = np.array([]).reshape(0, 3)
            seam_time_array = np.array([])
            seam_offset_array = np.array([])
        # Save raw data
        np.save(f"{self.output_dir}/robot_positions_{timestamp_str}.npy", robot_pos_array)
        np.save(f"{self.output_dir}/robot_orientations_{timestamp_str}.npy", robot_orient_array)
        np.save(f"{self.output_dir}/robot_timestamps_{timestamp_str}.npy", robot_time_array)
        if len(seam_pos_array) > 0:
            np.save(f"{self.output_dir}/seam_positions_{timestamp_str}.npy", seam_pos_array)
            np.save(f"{self.output_dir}/seam_timestamps_{timestamp_str}.npy", seam_time_array)
            np.save(f"{self.output_dir}/seam_offsets_{timestamp_str}.npy", seam_offset_array)
        self.get_logger().info(f'Data saved to {self.output_dir}')
        # Optimization logic removed as requested.
        # To run optimization, use the standalone script seam_optimizer.py
        # Plot IROS style
        png_path = f"{self.output_dir}/comparison_iros_{timestamp_str}.png"
        self._plot_result_iros(robot_pos_array, seam_pos_array, png_path)
    def _plot_result_iros(self, robot_pos, seam_pos, output_path):
        """
        Generate IROS-style Multi-View Orthographic Projection Plot (XY, XZ, YZ)
        Robust to missing 3D toolkit.
        """
        try:
            # Clean style
            plt.style.use('default')
            plt.rcParams.update({
                'font.family': 'serif',
                'font.size': 10,
                'axes.linewidth': 1,
                'grid.alpha': 0.5,
                'figure.figsize': (12, 4) # Wide layout for 3 panels
            })
            fig, axs = plt.subplots(1, 3, figsize=(15, 5))

            # View 1: Top View (X-Y)
            ax = axs[0]
            if len(robot_pos) > 0:
                ax.plot(robot_pos[:,0], robot_pos[:,1], label='FastLIO', color='gray', linestyle='--', lw=1)
            if len(seam_pos) > 0:
                ax.scatter(seam_pos[:,0], seam_pos[:,1], label='Seam', c='blue', s=2, alpha=0.6)
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_title('Top View (X-Y)')
            ax.axis('equal')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right', fontsize=8)
            # View 2: Side View (X-Z) - Elevation profile
            ax = axs[1]
            if len(robot_pos) > 0:
                ax.plot(robot_pos[:,0], robot_pos[:,2], label='FastLIO', color='gray', linestyle='--', lw=1)
            if len(seam_pos) > 0:
                ax.scatter(seam_pos[:,0], seam_pos[:,2], label='Seam', c='blue', s=2, alpha=0.6)
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Z (m)')
            ax.set_title('Side View (X-Z)')
            # ax.axis('equal') # Z might be small range, usually auto-scale is better for Z
            ax.grid(True, alpha=0.3)
            # View 3: Front View (Y-Z) - Cross-section
            ax = axs[2]
            if len(robot_pos) > 0:
                ax.plot(robot_pos[:,1], robot_pos[:,2], label='FastLIO', color='gray', linestyle='--', lw=1)
            if len(seam_pos) > 0:
                ax.scatter(seam_pos[:,1], seam_pos[:,2], label='Seam', c='blue', s=2, alpha=0.6)
            ax.set_xlabel('Y (m)')
            ax.set_ylabel('Z (m)')
            ax.set_title('Front View (Y-Z)')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            # Save
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            self.get_logger().info(f"Saved Multi-View IROS plot: {output_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to plot IROS result: {e}")
    def publish_optimized_path_to_rviz(self, points):
        """Publish the optimized path to Rviz as Path and Marker"""
        if points is None or len(points) == 0:
            return
        if self.frame_id_odom is None:
            return
        # 1. Publish as Path
        path_msg = Path()
        path_msg.header.frame_id = self.frame_id_odom
        path_msg.header.stamp = self.get_clock().now().to_msg()

        for pt in points:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = pt[0]
            pose.pose.position.y = pt[1]
            pose.pose.position.z = pt[2]
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        self.corrected_path_pub.publish(path_msg)
        # 2. Publish as Marker (Line Strip)
        marker = Marker()
        marker.header.frame_id = self.frame_id_odom
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "optimized_seam"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.02  # Line width
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        for pt in points:
            p = Point()
            p.x = pt[0]
            p.y = pt[1]
            p.z = pt[2]
            marker.points.append(p)

        self.corrected_path_markers_pub.publish(marker)
def main(args=None):
    rclpy.init(args=args)
    node = RobotSeamComparison()

    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        node.shutdown_requested = True
        print("\nShutting down...")
        node.save_and_plot()
        rclpy.shutdown()
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()
if __name__ == '__main__':
    main()