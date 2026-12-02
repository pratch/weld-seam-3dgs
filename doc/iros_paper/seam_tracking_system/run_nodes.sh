#!/bin/bash

# Trap SIGINT (Ctrl+C) to kill all background processes
trap "trap - SIGTERM && kill -- -$$" SIGINT SIGTERM EXIT

echo "Starting Seam Tracking System..."

SEAM_TYPE="long" # Change to 'curve' or 'long' as needed

# 1. Run FastLIO (Mapping) - HEAVIEST, Start first
echo "Starting FastLIO..."
python3 run_fast.py &
echo "Waiting 5s for FastLIO..."
sleep 5 

# 2. Run Robot vs Seam Comparison (Lightweight)
echo "Launching compare_robot_seam.py..."
# Pass robot_mode based on SEAM_TYPE (map 'curve' -> 'circum', 'long' -> 'long')
if [ "$SEAM_TYPE" == "curve" ]; then
    ROBOT_MODE="circum"
else
    ROBOT_MODE="long"
fi
python3 compare_robot_seam.py --ros-args -p robot_mode:=$ROBOT_MODE &
sleep 2

# # 3. Run Defect Mapper (YOLO) - HEAVY GPU
echo "Launching defect_mapper_node.py (YOLO)..."
python3 defect_mapper_node.py -p seam_type:=straight & 
echo "Waiting 5s for YOLO model load..."
sleep 5
#seam_type:=straight
# Generate Run ID and Timestamp
# Generate Run ID and Timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_ID="run_${TIMESTAMP}"
RESULT_CSV="$(pwd)/results/result_${SEAM_TYPE}_${RUN_ID}.csv"
echo "Run ID: $RUN_ID"
echo "Seam Type: $SEAM_TYPE"
echo "Result CSV: $RESULT_CSV"

# # 4. Run Signal Processing (Open3D) - HEAVY CPU
# echo "Launching eval_seam_yolo_copy.py..."
# eval_seam_yolo copy/home/pat/VISTEC/seam_weld_segmentation/code-for-paper/display3dpoints/eval_seam_yolo copy.py
# # Pass parameters via ROS2 CLI
# python3 display3dpoints/eval_seam_yolo_copy.py --ros-args -p eval_csv_path:=$RESULT_CSV -p run_id:=$RUN_ID &

python3 seam_signal_processor.py &
sleep 2

# 5. Run Visualization Helper Nodes (Lightweight)
echo "Launching synthetic_seam_cloud.py (Seam Type: $SEAM_TYPE)..."
python3 synthetic_seam_cloud.py --ros-args -p seam_type:=$SEAM_TYPE &

# # echo "Launching seam_marker_publisher.py..."
# python3 seam_marker_publisher.py &
# sleep 1

# 6. Start bag playback - DATA STREAM
echo "Starting bag playback..."
cd /home/pat/VISTEC/bag/ros_bag_3rd_run


# ros2 bag play livox_record_cir119700101_002240 &

# ros2 bag play livox_record_cirdefect219700101_001324 &
#ros2 bag play livox_record_cirdefect119700101_001105 &
# ros2 bag play livox_record_longdefect119700101_000342 &
# ros2 bag play livox_record_longdefect219700101_000546 &
BAG_PID=$!
ros2 bag play livox_record_longdefect319700101_000751 &

# รอให้ bag เล่นจบ
echo "Waiting for bag playback to finish..."
wait $BAG_PID

# รอให้ nodes auto-save (eval=10s, compare=5s, defect=8s → รอ 20s)
echo "Bag finished. Waiting 20s for all nodes to auto-save..."
sleep 20

echo "All saves complete. Killing background nodes..."
kill -- -$$
