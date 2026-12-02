#!/usr/bin/env python3
"""
Comprehensive survey of all 12 ROS 2 bags in data/hero_map_bags/.
Computes duration, message counts, frame rates, and visual image metrics (sharpness, glare, brightness).
"""

import sys
import os
from pathlib import Path
import numpy as np
import cv2
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

typestore = get_typestore(Stores.ROS2_HUMBLE)

def analyze_bag(bag_path: Path, output_preview_dir: Path):
    bag_name = bag_path.name
    print(f"\n{'='*70}\nAnalyzing: {bag_name}\n{'='*70}")
    
    with Reader(str(bag_path)) as reader:
        # Topic summary
        topic_counts = {}
        topic_types = {}
        for conn in reader.connections:
            topic_counts[conn.topic] = conn.msgcount
            topic_types[conn.topic] = conn.msgtype
            
        start_ns = reader.start_time
        end_ns = reader.end_time
        duration_sec = (end_ns - start_ns) / 1e9 if end_ns and start_ns else 0.0
        
        print(f"Duration: {duration_sec:.2f} s ({duration_sec/60:.2f} min)")
        print(f"Topics & Message Counts:")
        for t, c in sorted(topic_counts.items()):
            print(f"  {t:<45} : {c:>6} msgs ({c/duration_sec if duration_sec > 0 else 0:.1f} Hz)")

        # Find camera color topic
        color_topic = None
        for t in ["/camera/color/image_raw", "/camera/image_raw"]:
            if t in topic_counts:
                color_topic = t
                break
        
        if not color_topic:
            print("No RGB color topic found!")
            return {
                "name": bag_name,
                "duration": duration_sec,
                "color_msgs": 0,
                "lidar_msgs": topic_counts.get("/livox/lidar", 0),
                "imu_msgs": topic_counts.get("/livox/imu", 0),
            }

        color_conns = [c for c in reader.connections if c.topic == color_topic]
        num_images = topic_counts[color_topic]
        fps = num_images / duration_sec if duration_sec > 0 else 0
        
        # We will sample up to 30 frames evenly spaced across the run to evaluate image quality
        sample_indices = set(np.linspace(0, num_images - 1, min(30, num_images), dtype=int))
        preview_indices = set(np.linspace(0, num_images - 1, min(5, num_images), dtype=int))
        
        sharpness_list = []
        glare_frac_list = []
        mean_brightness_list = []
        
        bag_preview_dir = output_preview_dir / bag_name
        bag_preview_dir.mkdir(parents=True, exist_ok=True)
        
        idx = 0
        for conn, timestamp, rawdata in reader.messages(connections=color_conns):
            if idx in sample_indices:
                msg = typestore.deserialize_cdr(rawdata, conn.msgtype)
                # Parse image
                h, w = msg.height, msg.width
                encoding = msg.encoding
                step = msg.step
                data = np.frombuffer(msg.data, dtype=np.uint8)
                
                if encoding in ['rgb8', 'bgr8']:
                    img = data.reshape((h, w, 3))
                    if encoding == 'rgb8':
                        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    else:
                        img_bgr = img
                else:
                    idx += 1
                    continue
                
                # Metrics
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
                sharpness_list.append(lap_var)
                
                # Glare fraction: pixels > 245
                glare_frac = (gray > 245).mean()
                glare_frac_list.append(glare_frac)
                
                mean_brightness = gray.mean()
                mean_brightness_list.append(mean_brightness)
                
                if idx in preview_indices:
                    preview_path = bag_preview_dir / f"frame_{idx:05d}_sharp{lap_var:.0f}.jpg"
                    # Overlay text
                    vis = img_bgr.copy()
                    cv2.putText(vis, f"Frame {idx}/{num_images} | Sharpness: {lap_var:.1f} | Glare: {glare_frac*100:.1f}%", 
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.imwrite(str(preview_path), vis)
                    
            idx += 1
            
        mean_sharpness = np.mean(sharpness_list) if sharpness_list else 0.0
        p10_sharpness = np.percentile(sharpness_list, 10) if sharpness_list else 0.0
        p90_sharpness = np.percentile(sharpness_list, 90) if sharpness_list else 0.0
        mean_glare = np.mean(glare_frac_list) if glare_frac_list else 0.0
        mean_bright = np.mean(mean_brightness_list) if mean_brightness_list else 0.0
        
        print(f"RGB Camera FPS: {fps:.2f} ({num_images} frames)")
        print(f"Sharpness (Laplacian Var): Mean={mean_sharpness:.1f}, P10={p10_sharpness:.1f}, P90={p90_sharpness:.1f}")
        print(f"Glare Area (>245): Mean={mean_glare*100:.2f}%")
        print(f"Mean Brightness: {mean_bright:.1f}/255")
        
        return {
            "name": bag_name,
            "duration": duration_sec,
            "num_images": num_images,
            "fps": fps,
            "lidar_msgs": topic_counts.get("/livox/lidar", 0),
            "imu_msgs": topic_counts.get("/livox/imu", 0),
            "sharpness_mean": mean_sharpness,
            "sharpness_p10": p10_sharpness,
            "sharpness_p90": p90_sharpness,
            "glare_mean_pct": mean_glare * 100,
            "brightness_mean": mean_bright,
        }

def main():
    root_dir = Path("/ist-nas/users/pratchp/projects/robotics")
    bags_dir = root_dir / "data" / "hero_map_bags"
    preview_dir = root_dir / "experiments" / "20261124_bag_and_motion_diagnostics" / "bag_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    
    bags = sorted([p for p in bags_dir.iterdir() if p.is_dir()])
    results = []
    
    for b in bags:
        res = analyze_bag(b, preview_dir)
        results.append(res)
        
    print("\n" + "="*80)
    print("SUMMARY COMPARISON OF ALL 12 BAGS")
    print("="*80)
    header = f"{'Bag Name':<32} | {'Dur (s)':<7} | {'Frames':<6} | {'FPS':<5} | {'Sharp(Mean)':<11} | {'Sharp(P10)':<10} | {'Glare %':<7} | {'Bright':<6}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['name'][:32]:<32} | {r['duration']:>7.1f} | {r['num_images']:>6} | {r['fps']:>5.1f} | {r['sharpness_mean']:>11.1f} | {r['sharpness_p10']:>10.1f} | {r['glare_mean_pct']:>6.2f}% | {r['brightness_mean']:>6.1f}")

if __name__ == "__main__":
    main()
