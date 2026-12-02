#!/usr/bin/env python3
"""
High-performance direct SQLite image extractor for ROS 2 bags.
Bypasses rosbags table scan overhead and uses exact sensor header timestamps.
"""

import sys
import sqlite3
from pathlib import Path
import numpy as np
import cv2
from rosbags.typesys import Stores, get_typestore

typestore = get_typestore(Stores.ROS2_HUMBLE)

def extract_fast(bag_path_str: str, topic_name: str, output_dir_str: str, max_frames: int = 1500, stride: int = 1):
    bag_path = Path(bag_path_str)
    out_dir = Path(output_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    db_files = list(bag_path.glob("*.db3"))
    if not db_files:
        print(f"No .db3 file found in {bag_path}")
        return
        
    db_file = db_files[0]
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    cur = conn.cursor()
    
    cur.execute("SELECT id FROM topics WHERE name = ?", (topic_name,))
    row = cur.fetchone()
    if not row:
        print(f"Topic '{topic_name}' not found!")
        conn.close()
        return
    topic_id = row[0]
    
    print(f"Extracting '{topic_name}' (topic_id={topic_id}) from {db_file.name} to {out_dir}...")
    cur.execute("SELECT id, timestamp, data FROM messages WHERE topic_id = ? ORDER BY id ASC", (topic_id,))
    
    count = 0
    saved = 0
    
    while True:
        rows = cur.fetchmany(100)
        if not rows:
            break
        for m_id, b_stamp, raw_bytes in rows:
            count += 1
            if count % stride != 0:
                continue
                
            msg = typestore.deserialize_cdr(raw_bytes, "sensor_msgs/msg/Image")
            h, w = msg.height, msg.width
            encoding = msg.encoding
            data = np.frombuffer(msg.data, dtype=np.uint8)
            
            if encoding == "rgb8":
                img = data.reshape((h, w, 3))
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif encoding == "bgr8":
                img_bgr = data.reshape((h, w, 3))
            elif encoding in ["mono8", "8UC1"]:
                img_bgr = data.reshape((h, w))
            elif encoding in ["16UC1", "mono16"]:
                img_bgr = np.frombuffer(msg.data, dtype=np.uint16).reshape((h, w))
            else:
                continue
                
            if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
                t_stamp = int(msg.header.stamp.sec * 1e9 + msg.header.stamp.nanosec)
            else:
                t_stamp = b_stamp
                
            out_file = out_dir / f"frame_{saved:05d}_{t_stamp}.png"
            # Fast PNG compression level 1
            cv2.imwrite(str(out_file), img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            saved += 1
            
            if saved % 100 == 0:
                print(f"  Extracted {saved} frames...")
                
            if saved >= max_frames:
                break
        if saved >= max_frames:
            break
            
    conn.close()
    print(f"Done! Successfully extracted {saved} frames to {out_dir}")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python extract_images_fast.py <bag_dir> <topic> <out_dir> [max_frames] [stride]")
        sys.exit(1)
        
    max_f = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
    st = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    extract_fast(sys.argv[1], sys.argv[2], sys.argv[3], max_frames=max_f, stride=st)
