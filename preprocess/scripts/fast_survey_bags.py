#!/usr/bin/env python3
"""
Ultra-fast survey of all 12 ROS 2 bags using metadata.yaml and direct indexed SQLite lookups.
Runs in ~1-2 seconds total, extracts sampled frames, computes sharpness, glare, and visual metrics.
"""

import os
import sys
import yaml
import sqlite3
from pathlib import Path
import numpy as np
import cv2
from rosbags.typesys import Stores, get_typestore

typestore = get_typestore(Stores.ROS2_HUMBLE)

def process_bag(bag_dir: Path, out_preview_root: Path):
    bag_name = bag_dir.name
    meta_file = bag_dir / "metadata.yaml"
    db_files = list(bag_dir.glob("*.db3"))
    
    if not meta_file.exists() or not db_files:
        return None
        
    with open(meta_file, "r") as f:
        meta = yaml.safe_load(f)["rosbag2_bagfile_information"]
        
    dur_sec = meta["duration"]["nanoseconds"] / 1e9
    total_msgs = meta["message_count"]
    topic_counts = {t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]}
    
    color_topic = "/camera/color/image_raw"
    num_color = topic_counts.get(color_topic, 0)
    fps_color = num_color / dur_sec if dur_sec > 0 else 0.0
    
    num_lidar = topic_counts.get("/livox/lidar", 0)
    num_imu = topic_counts.get("/livox/imu", 0)
    
    # Connect to SQLite
    db_path = db_files[0]
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = conn.cursor()
    
    cur.execute("SELECT id FROM topics WHERE name = ?", (color_topic,))
    row = cur.fetchone()
    if not row:
        conn.close()
        return None
    topic_id = row[0]
    
    # 6 target IDs evenly distributed along total_msgs
    target_ids = np.linspace(50, total_msgs - 500, 6, dtype=int)
    
    bag_preview_dir = out_preview_root / bag_name
    bag_preview_dir.mkdir(parents=True, exist_ok=True)
    
    sharpness_list = []
    glare_list = []
    bright_list = []
    sample_imgs = []
    
    for s_idx, target_id in enumerate(target_ids):
        cur.execute("SELECT id, timestamp, data FROM messages WHERE id >= ? AND topic_id = ? LIMIT 1", (int(target_id), topic_id))
        res = cur.fetchone()
        if not res:
            continue
        m_id, t_stamp, raw_bytes = res
        
        msg = typestore.deserialize_cdr(raw_bytes, "sensor_msgs/msg/Image")
        h, w = msg.height, msg.width
        encoding = msg.encoding
        data = np.frombuffer(msg.data, dtype=np.uint8)
        
        if encoding == "rgb8":
            img = data.reshape((h, w, 3))
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif encoding == "bgr8":
            img_bgr = data.reshape((h, w, 3)).copy()
        else:
            continue
            
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        # Center crop for seam sharpness to avoid robot chassis at bottom right
        center_crop = gray[int(h*0.2):int(h*0.8), int(w*0.2):int(w*0.8)]
        lap_var = cv2.Laplacian(center_crop, cv2.CV_64F).var()
        glare_frac = (gray > 245).mean()
        mean_b = gray.mean()
        
        sharpness_list.append(lap_var)
        glare_list.append(glare_frac)
        bright_list.append(mean_b)
        
        # Save individual preview frame
        vis = img_bgr.copy()
        rel_pos = m_id / total_msgs * 100
        cv2.putText(vis, f"{bag_name[:18]} | Msg {m_id}/{total_msgs} ({rel_pos:.0f}%)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(vis, f"Sharpness (LapVar): {lap_var:.1f} | Glare: {glare_frac*100:.1f}% | Bright: {mean_b:.1f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imwrite(str(bag_preview_dir / f"sample_{s_idx}_id{m_id}.jpg"), vis)
        
        # Resize for montage (320x180)
        thumb = cv2.resize(vis, (320, 180))
        sample_imgs.append(thumb)
        
    conn.close()
    
    # Save a horizontal strip montage of the bag
    if sample_imgs:
        strip = np.hstack(sample_imgs)
        cv2.imwrite(str(bag_preview_dir / f"montage_strip.jpg"), strip)
        
    return {
        "name": bag_name,
        "duration": dur_sec,
        "frames": num_color,
        "fps": fps_color,
        "lidar_msgs": num_lidar,
        "imu_msgs": num_imu,
        "sharpness_mean": np.mean(sharpness_list) if sharpness_list else 0.0,
        "sharpness_min": np.min(sharpness_list) if sharpness_list else 0.0,
        "sharpness_max": np.max(sharpness_list) if sharpness_list else 0.0,
        "glare_mean_pct": np.mean(glare_list) * 100 if glare_list else 0.0,
        "bright_mean": np.mean(bright_list) if bright_list else 0.0,
        "montage_path": str(bag_preview_dir / "montage_strip.jpg"),
    }

def main():
    root = Path("/ist-nas/users/pratchp/projects/robotics")
    bags_dir = root / "data" / "hero_map_bags"
    out_dir = root / "experiments" / "20261124_bag_and_motion_diagnostics" / "bag_survey"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    bags = sorted([p for p in bags_dir.iterdir() if p.is_dir()])
    print(f"Surveying {len(bags)} bags in {bags_dir}...")
    
    results = []
    for b in bags:
        res = process_bag(b, out_dir)
        if res:
            results.append(res)
            print(f"  ✓ {res['name']:<35} | {res['duration']:>5.1f}s | {res['frames']:>4} imgs ({res['fps']:>4.1f} fps) | Sharpness: {res['sharpness_mean']:>5.1f} | Glare: {res['glare_mean_pct']:>4.1f}%")
            
    print("\n" + "="*105)
    print("SURVEY SUMMARY TABLE: ALL 12 ROS 2 BAGS")
    print("="*105)
    header = f"{'Bag Name':<35} | {'Dur (s)':<7} | {'Frames':<6} | {'FPS':<5} | {'Sharp(Avg)':<10} | {'Sharp(Min)':<10} | {'Glare %':<7} | {'Bright':<6}"
    print(header)
    print("-" * len(header))
    
    # Sort by sharpness descending
    results_sorted = sorted(results, key=lambda x: x["sharpness_mean"], reverse=True)
    for r in results_sorted:
        print(f"{r['name'][:35]:<35} | {r['duration']:>7.1f} | {r['frames']:>6} | {r['fps']:>5.1f} | {r['sharpness_mean']:>10.1f} | {r['sharpness_min']:>10.1f} | {r['glare_mean_pct']:>6.2f}% | {r['bright_mean']:>6.1f}")
        
    montage_rows = []
    target_width = 1920
    for r in results_sorted:
        p = Path(r["montage_path"])
        if p.exists():
            img = cv2.imread(str(p))
            # Resize img to fixed height 140, keeping aspect ratio or scaling to width
            img_h, img_w = img.shape[:2]
            scale = 140.0 / img_h
            new_w = int(img_w * scale)
            img_resized = cv2.resize(img, (new_w, 140))
            
            # Put bag name on the left side
            tag = np.zeros((140, 260, 3), dtype=np.uint8)
            cv2.putText(tag, r["name"][:18], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(tag, f"Dur: {r['duration']:.1f}s | {r['frames']}f", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            cv2.putText(tag, f"Sharp: {r['sharpness_mean']:.1f}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            cv2.putText(tag, f"Glare: {r['glare_mean_pct']:.1f}%", (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
            row = np.hstack([tag, img_resized])
            # Pad or resize row to exactly target_width
            if row.shape[1] != target_width:
                row = cv2.resize(row, (target_width, 140))
            montage_rows.append(row)
            
    if montage_rows:
        all_montage = np.vstack(montage_rows)
        cv2.imwrite(str(out_dir / "all_12_bags_comparison_montage.jpg"), all_montage)
        print(f"\nSaved master comparison montage: {out_dir / 'all_12_bags_comparison_montage.jpg'}")
        
    # Write summary markdown report
    md_path = out_dir / "BAG_SURVEY_SUMMARY.md"
    with open(md_path, "w") as f:
        f.write("# HERO 2.1 ROS 2 Bag Survey & Quality Assessment\n\n")
        f.write("| Bag Name | Duration | Frames | FPS | Mean Sharpness | Min Sharpness | Glare Area | Mean Brightness |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in results_sorted:
            f.write(f"| `{r['name']}` | {r['duration']:.1f}s | {r['frames']} | {r['fps']:.1f} | **{r['sharpness_mean']:.1f}** | {r['sharpness_min']:.1f} | {r['glare_mean_pct']:.2f}% | {r['bright_mean']:.1f} |\n")
    print(f"Saved summary table to {md_path}")

if __name__ == "__main__":
    main()
