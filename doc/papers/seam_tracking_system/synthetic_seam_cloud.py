import rclpy
import numpy as np
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Path
from std_msgs.msg import Float32
from scipy.interpolate import splprep, splev

def create_cloud_xyz32(header, points):
    """
    Creates a PointCloud2 message with float32 x, y, z fields.
    points: Nx3 numpy array (float32)
    """
    if len(points) == 0:
        return PointCloud2(header=header)

    fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]

    cloud = PointCloud2()
    cloud.header = header
    cloud.height = 1
    cloud.width = points.shape[0]
    cloud.is_dense = False
    cloud.is_bigendian = False
    cloud.fields = fields
    cloud.point_step = 12
    cloud.row_step = 12 * points.shape[0]
    
    # Pack data
    cloud.data = points.astype(np.float32).tobytes()
    return cloud

class SyntheticSeamCloudNode(Node):
    def __init__(self):
        super().__init__('synthetic_seam_cloud_node')

        # Parameters
        self.declare_parameter('optimize_curve', True)
        self.declare_parameter('spline_smoothness', 0.1)
        
        self.optimize_curve = self.get_parameter('optimize_curve').value
        self.spline_smoothness = self.get_parameter('spline_smoothness').value

        # Subscriptions
        self.create_subscription(Path, '/viz/corrected_seam_path', self.path_cb, 10)
        self.create_subscription(Float32, '/seam_tracking/seam_width_mm', self.width_cb, 10)

        # State
        self.current_seam_width_m = 0.01  # Default 10mm

        # Publishers
        self.cloud_pub = self.create_publisher(PointCloud2, '/viz/registered_seam_cloud', 10)

        self.get_logger().info("Synthetic Seam Cloud Node Started")

    def _optimize_path_spline(self, points):
        """
        Fit a B-Spline curve to the points to smooth out noise.
        """
        if len(points) < 4:
            return points

        points_np = np.array(points)
        
        # Remove duplicates
        unique_points = [points_np[0]]
        for i in range(1, len(points_np)):
            if np.linalg.norm(points_np[i] - points_np[i-1]) > 1e-5:
                unique_points.append(points_np[i])
        
        pts_array = np.array(unique_points)
        if len(pts_array) < 4:
            return points

        # --- Spatial Sorting (PCA) ---
        centroid = np.mean(pts_array, axis=0)
        centered = pts_array - centroid
        
        try:
            uu, ss, vt = np.linalg.svd(centered)
            principal_axis = vt[0]
            projections = np.dot(centered, principal_axis)
            sorted_indices = np.argsort(projections)
            sorted_points = pts_array[sorted_indices]
            pts_for_spline = sorted_points.T
        except Exception as e:
            self.get_logger().warn(f"PCA sorting failed: {e}")
            pts_for_spline = pts_array.T

        try:
            tck, u = splprep(pts_for_spline, s=self.spline_smoothness)
            u_new = np.linspace(0, 1, num=len(points))
            new_points = splev(u_new, tck)
            return np.array(new_points).T
        except Exception as e:
            self.get_logger().warn(f"Spline fitting failed: {e}")
            return points

    def width_cb(self, msg):
        if msg.data > 0:
            self.current_seam_width_m = msg.data / 1000.0

    def path_cb(self, msg):
        points = []
        for pose in msg.poses:
            points.append([pose.pose.position.x, pose.pose.position.y, pose.pose.position.z])

        self.get_logger().info(f"Received path with {len(points)} points")

        if len(points) < 10:
            self.get_logger().warn(f"Skipping cloud generation: only {len(points)} points (need >= 10)")
            return

        raw_points = np.array(points)

        # --- Optimize Curve ---
        if self.optimize_curve:
            corrected_path_points = self._optimize_path_spline(raw_points)
        else:
            corrected_path_points = raw_points

        # --- Generate Synthetic Cloud ---
        synthetic_cloud = []
        if len(corrected_path_points) > 1:
            for i in range(len(corrected_path_points) - 1):
                p1 = corrected_path_points[i]
                p2 = corrected_path_points[i+1]
                dist = np.linalg.norm(p2 - p1)
                
                if dist < 1e-6:
                    continue

                # Interpolate every 2mm
                num_steps = int(dist / 0.002)
                if num_steps < 1:
                    num_steps = 1
                
                t = np.linspace(0, 1, num_steps)
                interpolated = p1 + np.outer(t, (p2 - p1))

                # Add thickness (random points around the line)
                points_per_step = 20
                dense_points = np.repeat(interpolated, points_per_step, axis=0)

                # Add noise based on seam width
                half_width = self.current_seam_width_m / 2.0
                noise = np.random.uniform(-half_width, half_width, size=dense_points.shape)
                synthetic_cloud.append(dense_points + noise)

        if synthetic_cloud:
            full_cloud = np.vstack(synthetic_cloud)
            cloud_msg = create_cloud_xyz32(msg.header, full_cloud)
            self.cloud_pub.publish(cloud_msg)

def main(args=None):
    rclpy.init(args=args)
    node = SyntheticSeamCloudNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()