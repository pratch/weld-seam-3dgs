#!/usr/bin/env python3
"""
Defect Mapper Node - Post-Processing Based

การทำงาน:
1. Real-time: เก็บ raw detections ทั้งหมด (ไม่ merge)
2. Post-processing: Adaptive clustering หลังจบ run
3. ใช้ robot velocity จาก odometry เพื่อปรับ merge threshold

ข้อดี:
- ไม่ต้อง tune threshold คงที่
- Handle robot วิ่งไป-กลับได้
- Scalable สำหรับ seam ยาวๆ
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import Path, Odometry
from cv_bridge import CvBridge
import tf_transformations
import numpy as np
import cv2
from ultralytics import YOLO
from typing import List, Optional, Tuple
from scipy.spatial import KDTree
import os
import json
from datetime import datetime

# Import our post-processor and visualization
from defect_post_processor import (
    DefectCollector, 
    DefectPostProcessor,
    RawDetection,
    MergedDefect,
    estimate_velocity_from_odometry,
    create_evaluation_report
)
from defect_visualization import (
    create_evaluation_plots,
    visualize_post_processing_results
)


class DefectMapperNodeV2(Node):
    """
    Defect Mapper with Post-Processing Based Tracking
    """
    
    def __init__(self):
        super().__init__('defect_mapper_node_v2')
        
        # =====================================================================
        # Parameters
        # =====================================================================
        self.declare_parameter('model_path', './best.pt')
        self.declare_parameter('yolo_conf', 0.25)
        self.declare_parameter('target_class_id', 0)
        
        # Post-processor parameters
        self.declare_parameter('base_merge_threshold', 0.03)      # 3cm base
        self.declare_parameter('velocity_factor', 0.5)            # threshold += vel * factor
        self.declare_parameter('max_merge_threshold', 0.15)       # max 15cm
        self.declare_parameter('min_detections_to_confirm', 2)    # at least 2 detections
        
        self.declare_parameter('max_snap_distance', 0.5)
        self.declare_parameter('ground_truth_spacing_m', 0.30)
        self.declare_parameter('output_dir', './results')
        
        # Camera parameters
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('camera_fov_horizontal_deg', 87.0)
        self.declare_parameter('working_distance_m', 0.15)
        
        # Get parameters
        self.model_path = self.get_parameter('model_path').value
        self.yolo_conf = self.get_parameter('yolo_conf').value
        self.target_class_id = self.get_parameter('target_class_id').value
        self.max_snap_distance = self.get_parameter('max_snap_distance').value
        self.gt_spacing = self.get_parameter('ground_truth_spacing_m').value
        self.output_dir = self.get_parameter('output_dir').value
        
        self.image_width = self.get_parameter('image_width').value
        self.image_height = self.get_parameter('image_height').value
        self.camera_fov_h = np.radians(self.get_parameter('camera_fov_horizontal_deg').value)
        self.working_distance = self.get_parameter('working_distance_m').value
        
        # Post-processor params
        base_merge = self.get_parameter('base_merge_threshold').value
        vel_factor = self.get_parameter('velocity_factor').value
        max_merge = self.get_parameter('max_merge_threshold').value
        min_dets = self.get_parameter('min_detections_to_confirm').value
        
        # Calculate meters per pixel
        fov_width_m = 2 * self.working_distance * np.tan(self.camera_fov_h / 2)
        self.meters_per_pixel = fov_width_m / self.image_width
        
        # =====================================================================
        # Print configuration
        # =====================================================================
        print("\n" + "="*70)
        print("DEFECT MAPPER NODE V2 - POST-PROCESSING BASED")
        print("="*70)
        print(f"  model_path: {self.model_path}")
        print(f"  yolo_conf: {self.yolo_conf}")
        print(f"  target_class_id: {self.target_class_id}")
        print(f"  base_merge_threshold: {base_merge*100:.1f}cm")
        print(f"  velocity_factor: {vel_factor}")
        print(f"  max_merge_threshold: {max_merge*100:.1f}cm")
        print(f"  min_detections_to_confirm: {min_dets}")
        print(f"  meters_per_pixel: {self.meters_per_pixel*1000:.2f}mm/pixel")
        print("="*70 + "\n")

        # =====================================================================
        # Load YOLO
        # =====================================================================
        print("[INIT] Loading YOLO model...")
        self.model = YOLO(self.model_path)
        print(f"[INIT] YOLO loaded. Classes: {self.model.names}")

        # =====================================================================
        # Initialize collector and post-processor
        # =====================================================================
        self.collector = DefectCollector()
        self.post_processor = DefectPostProcessor(
            base_merge_threshold=base_merge,
            velocity_factor=vel_factor,
            max_merge_threshold=max_merge,
            min_detections_to_confirm=min_dets
        )
        
        # Merged defects (updated periodically or on-demand)
        self.merged_defects: List[MergedDefect] = []

        # =====================================================================
        # Robot state
        # =====================================================================
        self.latest_robot_position = None
        self.latest_robot_orientation = None
        self.prev_robot_position = None
        self.prev_odom_time = None
        self.current_velocity = 0.0
        self.frame_id_odom = None

        # =====================================================================
        # Seam path
        # =====================================================================
        self.seam_path_points = None
        self.seam_path_kdtree = None
        self.seam_arc_lengths = None
        self.seam_path_frame = None
        self.total_seam_length = 0.0

        # =====================================================================
        # CV Bridge
        # =====================================================================
        self.bridge = CvBridge()

        # =====================================================================
        # Publishers
        # =====================================================================
        self.marker_pub = self.create_publisher(MarkerArray, '/viz/defect_markers', 10)
        self.seg_pub = self.create_publisher(Image, '/viz/defect_segmentation', 10)

        # =====================================================================
        # Subscribers
        # =====================================================================
        self.create_subscription(Path, '/viz/corrected_seam_path', self.path_cb, 10)
        self.create_subscription(Odometry, '/Odometry', self.odom_cb, 10)
        self.create_subscription(Image, '/camera/color/image_raw', self.image_cb, 10)
        
        self.latest_image = None

        # =====================================================================
        # Timers
        # =====================================================================
        self.create_timer(0.1, self.process_frame)           # 10 Hz detection
        self.create_timer(0.2, self.publish_markers)         # 5 Hz visualization
        self.create_timer(5.0, self.print_status)            # Status every 5s
        self.create_timer(10.0, self.periodic_post_process)  # Post-process every 10s
        
        self.results_saved = False
        os.makedirs(self.output_dir, exist_ok=True)
        
        print("[INIT] Node initialized.\n")

    # =========================================================================
    # Callbacks
    # =========================================================================
    
    def odom_cb(self, msg: Odometry):
        if self.frame_id_odom is None:
            self.frame_id_odom = msg.header.frame_id
            print(f"[ODOM] Frame: {self.frame_id_odom}")
        
        curr_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z
        ])
        curr_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        
        # Calculate velocity
        if self.prev_robot_position is not None and self.prev_odom_time is not None:
            dt = curr_time - self.prev_odom_time
            if dt > 0:
                self.current_velocity = estimate_velocity_from_odometry(
                    self.prev_robot_position, curr_pos, dt
                )
        
        self.prev_robot_position = self.latest_robot_position
        self.prev_odom_time = curr_time
        
        self.latest_robot_position = curr_pos
        q = msg.pose.pose.orientation
        self.latest_robot_orientation = [q.x, q.y, q.z, q.w]

    def image_cb(self, msg: Image):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().warn(f"Image conversion failed: {e}")

    def path_cb(self, msg: Path):
        if self.seam_path_frame is None:
            self.seam_path_frame = msg.header.frame_id
            print(f"[PATH] Frame: {self.seam_path_frame}")
        
        points = [[p.pose.position.x, p.pose.position.y, p.pose.position.z] 
                  for p in msg.poses]
        
        if points:
            self.seam_path_points = np.array(points, dtype=np.float32)
            self.seam_path_kdtree = KDTree(self.seam_path_points)
            
            # Calculate arc lengths
            self.seam_arc_lengths = np.zeros(len(points))
            for i in range(1, len(points)):
                self.seam_arc_lengths[i] = self.seam_arc_lengths[i-1] + np.linalg.norm(
                    self.seam_path_points[i] - self.seam_path_points[i-1]
                )
            self.total_seam_length = self.seam_arc_lengths[-1]

    # =========================================================================
    # Processing
    # =========================================================================
    
    def _transform_offset_to_world(self, offset_x_m: float, offset_y_m: float) -> Optional[np.ndarray]:
        """Transform pixel offset to world coordinates"""
        if self.latest_robot_position is None or self.latest_robot_orientation is None:
            return None
        
        rot_matrix = tf_transformations.quaternion_matrix(self.latest_robot_orientation)[:3, :3]
        offset_body = np.array([0.0, -offset_x_m, -offset_y_m])
        offset_world = np.dot(rot_matrix, offset_body)
        return self.latest_robot_position + offset_world

    def _get_arc_length_at_position(self, position: np.ndarray) -> Optional[float]:
        """Get arc_length along seam for a 3D position"""
        if self.seam_path_kdtree is None or self.seam_arc_lengths is None:
            return None
        
        dist, idx = self.seam_path_kdtree.query(position)
        if dist > self.max_snap_distance:
            return None
        
        return self.seam_arc_lengths[idx]

    def process_frame(self):
        """Process single frame - collect raw detections"""
        if self.latest_image is None or self.latest_robot_position is None:
            return
        if self.seam_path_kdtree is None:
            return
        
        self.collector.increment_frame()
        self.results_saved = False
        
        color_img = self.latest_image
        h, w = color_img.shape[:2]
        cx, cy = w // 2, h // 2

        # YOLO inference
        results = self.model(color_img, conf=self.yolo_conf, verbose=False)
        if not results:
            return
        
        result = results[0]
        
        # Publish annotated image
        try:
            annotated = result.plot()
            raw_count = len(self.collector.get_all())
            merged_count = len(self.merged_defects)
            cv2.putText(annotated, 
                        f"Frame:{self.collector.frame_count} Raw:{raw_count} Merged:{merged_count}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(annotated,
                        f"Vel:{self.current_velocity*100:.1f}cm/s",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.line(annotated, (cx-20, cy), (cx+20, cy), (0, 255, 0), 1)
            cv2.line(annotated, (cx, cy-20), (cx, cy+20), (0, 255, 0), 1)
            self.seg_pub.publish(self.bridge.cv2_to_imgmsg(annotated, "bgr8"))
        except Exception as e:
            pass

        if result.boxes is None or len(result.boxes) == 0:
            return

        # Process each detection
        current_time = self.get_clock().now().nanoseconds / 1e9
        
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            
            if cls_id != self.target_class_id:
                continue

            xywh = box.xywh.cpu().numpy()[0]
            u, v = int(xywh[0]), int(xywh[1])
            
            # Offset from center
            offset_x_m = (u - cx) * self.meters_per_pixel
            offset_y_m = (v - cy) * self.meters_per_pixel
            
            # Transform to world
            pos = self._transform_offset_to_world(offset_x_m, offset_y_m)
            if pos is None:
                continue
            
            # Get arc_length
            arc_length = self._get_arc_length_at_position(pos)
            if arc_length is None:
                continue
            
            # Add to collector (NO merging here)
            self.collector.add_detection(
                position=pos,
                arc_length=arc_length,
                confidence=conf,
                class_id=cls_id,
                timestamp=current_time,
                robot_velocity=self.current_velocity
            )

    def periodic_post_process(self):
        """Periodically run post-processing to update merged defects"""
        if len(self.collector.get_all()) < 5:
            return
        
        self.merged_defects = self.post_processor.process(
            self.collector.get_all(),
            self.seam_path_points,
            self.seam_arc_lengths
        )

    def print_status(self):
        """Print status summary"""
        raw_count = len(self.collector.get_all())
        merged_count = len(self.merged_defects)
        has_odom = "YES" if self.latest_robot_position is not None else "NO"
        
        # Show arc_lengths of merged defects
        arc_lengths = [d.arc_length * 100 for d in self.merged_defects]
        arc_str = ", ".join([f"{a:.0f}" for a in arc_lengths[:10]])
        if len(arc_lengths) > 10:
            arc_str += "..."
        
        print(f"\n[STATUS] Frame:{self.collector.frame_count} | Odom:{has_odom} | "
              f"Vel:{self.current_velocity*100:.1f}cm/s")
        print(f"         Raw detections: {raw_count} | Merged defects: {merged_count}")
        print(f"         Seam: {self.total_seam_length*100:.0f}cm | "
              f"Defects at (cm): [{arc_str}]\n")

    # =========================================================================
    # Visualization
    # =========================================================================
    
    def publish_markers(self):
        """Publish visualization markers"""
        arr = MarkerArray()
        target_frame = self.frame_id_odom if self.frame_id_odom else "camera_init"
        now = self.get_clock().now().to_msg()
        
        # Delete old markers
        for ns in ["defects", "defect_labels", "raw_detections"]:
            m = Marker()
            m.header.frame_id = target_frame
            m.header.stamp = now
            m.ns = ns
            m.action = Marker.DELETEALL
            arr.markers.append(m)
        
        # Show merged defects (large red spheres)
        for i, defect in enumerate(self.merged_defects):
            pos = defect.position
            
            # Sphere marker
            m = Marker()
            m.header.frame_id = target_frame
            m.header.stamp = now
            m.ns = "defects"
            m.id = defect.id
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(pos[0])
            m.pose.position.y = float(pos[1])
            m.pose.position.z = float(pos[2])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.04
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 1.0, 0.0, 1.0
            arr.markers.append(m)
        
        self.marker_pub.publish(arr)

    # =========================================================================
    # Save results
    # =========================================================================
    
    def save_results(self):
        """Save final results"""
        if self.results_saved:
            return
        
        # Final post-processing
        self.merged_defects = self.post_processor.process(
            self.collector.get_all(),
            self.seam_path_points,
            self.seam_arc_lengths
        )
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"\n{'='*60}")
        print(f"SAVING RESULTS")
        print(f"{'='*60}")
        print(f"  Frames processed: {self.collector.frame_count}")
        print(f"  Raw detections: {len(self.collector.get_all())}")
        print(f"  Merged defects: {len(self.merged_defects)}")
        print(f"  Seam length: {self.total_seam_length*100:.0f}cm")
        
        if self.total_seam_length <= 0:
            print("  ERROR: No seam path!")
            return
        
        # Save raw detections
        raw_path = os.path.join(self.output_dir, f"raw_detections_{timestamp}.json")
        self.collector.save_raw(raw_path)
        print(f"  Saved raw detections: {raw_path}")
        
        # Save merged defects
        merged_data = {
            'timestamp': timestamp,
            'seam_length_m': self.total_seam_length,
            'frame_count': self.collector.frame_count,
            'raw_detection_count': len(self.collector.get_all()),
            'merged_defect_count': len(self.merged_defects),
            'defects': [d.to_dict() for d in self.merged_defects]
        }
        
        merged_path = os.path.join(self.output_dir, f"merged_defects_{timestamp}.json")
        with open(merged_path, 'w') as f:
            json.dump(merged_data, f, indent=2)
        print(f"  Saved merged defects: {merged_path}")
        
        # Generate evaluation report
        report = create_evaluation_report(
            self.merged_defects, 
            self.total_seam_length,
            self.gt_spacing
        )
        
        report_path = os.path.join(self.output_dir, f"evaluation_report_{timestamp}.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"  Saved evaluation report: {report_path}")
        
        # Print evaluation summary
        print(f"\n  EVALUATION SUMMARY:")
        print(f"    Detected: {report.get('detected_count', 'N/A')}")
        print(f"    Expected: {report.get('expected_count', 'N/A')}")
        print(f"    Count error: {report.get('count_error', 'N/A')}")
        if 'spacing_error_cm' in report:
            print(f"    Spacing error: {report['spacing_error_cm']:.2f}cm")
        
        # Generate visualization plots
        try:
            arc_lengths = np.array([d.arc_length for d in self.merged_defects])
            plot_path = os.path.join(self.output_dir, f"evaluation_plot_{timestamp}.png")
            
            plot_metrics = create_evaluation_plots(
                detected_arc_lengths=arc_lengths,
                seam_length_m=self.total_seam_length,
                gt_spacing_m=self.gt_spacing,
                output_path=plot_path,
                title_prefix=""
            )
            print(f"\n  PLOT METRICS:")
            print(f"    Precision: {plot_metrics.get('precision', 0):.2%}")
            print(f"    Recall: {plot_metrics.get('recall', 0):.2%}")
            if 'localization_mae_cm' in plot_metrics:
                print(f"    Localization MAE: {plot_metrics['localization_mae_cm']:.2f}cm")
            if 'spacing_mae_cm' in plot_metrics:
                print(f"    Spacing MAE: {plot_metrics['spacing_mae_cm']:.2f}cm")
        except Exception as e:
            print(f"  WARNING: Could not create plot: {e}")
        
        self.results_saved = True


def main(args=None):
    rclpy.init(args=args)
    node = DefectMapperNodeV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if not node.results_saved:
            node.save_results()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
