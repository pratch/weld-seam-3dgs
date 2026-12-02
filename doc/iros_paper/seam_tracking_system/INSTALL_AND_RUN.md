# คู่มือการติดตั้งและใช้งาน Seam Tracking Pipeline

เอกสารนี้รวบรวมรายการสิ่งที่ต้องติดตั้ง (Dependencies) และขั้นตอนวิธีการรันระบบทีละขั้นตอนจนครบ Pipeline ตามที่ระบุไว้ในสคริปต์ `run_nodes.sh`

---

## 1. ซอฟต์แวร์และ Dependency ที่ต้องติดตั้ง

### 1.1 ROS 2 (Humble หรือ Jazzy)
โปรเจกต์นี้ทำงานอยู่บนพื้นฐานของ ROS 2 ต้องมีแพ็กเกจพื้นฐานดังนี้:
- `rclpy`
- `sensor_msgs`
- `nav_msgs`
- `geometry_msgs`
- `visualization_msgs`
- `std_msgs`
- `tf_transformations`
- `cv_bridge`

### 1.2 Python Packages
ต้องใช้ชุดไลบรารีทางคณิตศาสตร์, วิชั่น, และ AI เบื้องต้น ตรวจสอบว่าติดตั้งครบถ้วน:
```bash
pip install numpy scipy matplotlib opencv-python open3d ultralytics
```

### 1.3 FAST-LIO2
จำเป็นต้องมีเซ็ตอัปของ **FAST-LIO2** (SLAM Algorithm) ที่สามารถใช้งานได้ เพื่อทำหน้าที่:
- รับข้อมูลจาก LiDAR/IMU
- ประมวลผลและส่งข้อมูลตำแหน่ง (Pose/Odometry) ออกมาที่ท็อปปิค `/Odometry`
- ไฟล์ `run_fast.py` ถูกคัดลอกมารวมไว้ในแพ็กเกจนี้แล้ว เพื่อใช้เปิดการทำงานของ FAST-LIO2 ได้ทันที

### 1.4 YOLO Weights & Dataset
โมเดลและข้อมูลที่ใช้ทดสอบต้องอยู่ในตำแหน่งที่ถูกต้อง:
- **Weights**: ต้องมีไฟล์โมเดล `best.pt` วางอยู่ในโฟลเดอร์เดียวกับโค้ด
- **Rosbag**: ต้องมีชุดข้อมูล Rosbag ต้นฉบับ (ตามสคริปต์ระบุไว้ที่ `/home/pat/VISTEC/bag/ros_bag_3rd_run/...`) หากไม่มีหรือตำแหน่งเปลี่ยนไป จะต้องแก้ไขพาทในไฟล์ `run_nodes.sh` ให้ถูกต้อง

---

## 2. วิธีรัน Pipeline แบบรวดเดียว (Automated)

หากเตรียมสภาพแวดล้อมครบถ้วนแล้ว สามารถสั่งรันระบบทั้งหมดได้ทันทีแบบอัตโนมัติ ผ่านคำสั่ง:

```bash
cd /home/pat/VISTEC/seam_weld_segmentation/code-for-paper/seam_tracking_system
chmod +x run_nodes.sh
./run_nodes.sh
```

สคริปต์ `run_nodes.sh` จะจัดการเปิดโหนดทั้งหมด, เล่นข้อมูล, รอจนทำงานเสร็จ, เซฟผลลัพธ์ และวาดกราฟให้โดยอัตโนมัติ

---

## 3. อธิบายการรันแบบ Step-by-Step (เจาะลึกการทำงานทีละขั้น)

หากต้องการรันเองทีละหน้าต่าง (Terminal) เพื่อดูการทำงานหรือเพื่อทำการอัปเดต / ดีบัก สามารถทำได้ตามลำดับต่อไปนี้:

### Step 1: เปิด FAST-LIO2 (Mapping Node)
โหนดนี้กินหน้าต่างและทรัพยากรเยอะที่สุด จึงต้องรันก่อนเพื่อให้มันเริ่มปล่อย `/Odometry` เบื้องหลัง
```bash
python3 run_fast.py
```

### Step 2: เปิดโหนดเปรียบเทียบและติดตาม (Robot vs Seam Comparison)
โหนดสำคัญในการรับฟีดข้อมูลหุ่นและนำไปแปลงเป็นพิกัดรอยเชื่อม 3 มิติบนโลก
```bash
cd /home/pat/VISTEC/seam_weld_segmentation/code-for-paper/seam_tracking_system
# สามารถเลือกปรับ robot_mode ได้ ('circum' สำหรับวงกลม, 'long' สำหรับเส้นตรง)
python3 compare_robot_seam.py --ros-args -p robot_mode:=long
```

### Step 3: เปิดโหนดตรวจจับข้อบกพร่องรอยเชื่อมด้วย YOLO (Defect Mapper)
รอโหลดโมเดลเข้า GPU ตัวนี้จะประมวลตีกรอบข้อบกพร่องและเชื่อมเข้ากับพิกัด 3D
```bash
python3 defect_mapper_node.py -p seam_type:=straight
```

### Step 4: เปิดโหนดประมวลผลสัญญาณ (Signal Processing)
รับภาพความลึก (Depth) มาสกัดหาตำแหน่งของรอยเชื่อมแบบ 2D แล้วส่งให้โหนด Step 2
```bash
python3 seam_signal_processor.py
```

### Step 5: เปิดตัวทำภาพเสมือนพอยต์คลาวด์ (Synthetic Seam Cloud)
ให้ก้อนพิกัด 3D แสดงออกมาเป็นเส้นพอยต์คลาวด์ดูง่ายบน RViz
```bash
python3 synthetic_seam_cloud.py --ros-args -p seam_type:=long
```

### Step 6: เปิดการเล่นข้อมูล (Bag Playback)
เมื่อระบบโหนดทั้งหมดพร้อมและรอรับข้อมูล ให้เริ่มปล่อยวิดีโอ (Rosbag) ของการวิ่งจริงเข้าไป:
```bash
cd /home/pat/VISTEC/bag/ros_bag_3rd_run
ros2 bag play livox_record_longdefect319700101_000751
```

### Step 7: รอจนวิดีโอเล่นครบ และ ปล่อยให้ระบบ Auto-Save
เมื่อการเล่น Rosbag จบลง (พิมพ์ออกมาว่าเข้าเส้นชัยหรือจบไฟล์) ให้ **หยุดรอประมาณ 20 วินาที**
- โหนด `compare_robot_seam.py` สังเกตว่าถ้าไม่มีข้อมูล `/Odometry` ใหม่ส่งมาเกิน 5 วินาที มันจะ Trigger ระบบ Auto-Save 
- ระบบจะทำการสร้างไฟล์ Numpy arrays และพล็อตกราฟเปรียบเทียบสไตล์ IROS ออกมาที่โฟลเดอร์ `comparison_results` ให้เอง
- หลังจากแน่ใจว่าได้โฟลเดอร์ผลลัพธ์แล้ว จึงพิมพ์กด `Ctrl+C` เพื่อปิดทุกโหนดได้เลย
