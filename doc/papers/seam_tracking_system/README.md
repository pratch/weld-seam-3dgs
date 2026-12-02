# Seam Tracking System

ระบบนี้ประกอบไปด้วยโหนด (ROS2 Nodes) หลายตัวที่ทำงานประสานกันผ่าน ROS2 Topics เพื่อคำนวณตำแหน่งรอยเชื่อมบนโลกจริง, บันทึกข้อบกพร่อง (Defect), และวาดภาพเส้นแบบ 3 มิติ

## 📁 รายละเอียดไฟล์และหน้าที่

1. **`seam_signal_processor.py`** (เปลี่ยนชื่อจาก *gpt_display_signal_process_matplotib.py*)
   - **หน้าที่**: รับภาพ Depth Image มาประมวลผลด้วย Signal Processing เพื่อหาตำแหน่งกึ่งกลางรอยเชื่อมในภาพ 2D
   - **หัวข้อที่ Subscribe**: `/camera/aligned_depth_to_color/image_raw` (และ Info)
   - **หัวข้อที่ Publish**: `/seam_tracking/distance_from_center_mm` (ระยะเยื้องศูนย์กลางของแนวเชื่อมแบบ 2 มิติในกล้อง)

2. **`compare_robot_seam.py`**
   - **หน้าที่**: ติดตามตำแหน่งหัวหุ่นยนต์ ผสานกับระยะศูนย์กลางรอยเชื่อมแบบ 2D เพื่อแปลงพิกัดให้เป็นแกนโลก (World Coordinate) จากนั้นเซฟผลลัพธ์พิกัดตั้งต้นเป็นไฟล์ Numpy + พล็อตกราฟเปรียบเทียบพิกัด 3 มุมมองเมื่อหยุดรัน
   - **หัวข้อที่ Subscribe**: `/Odometry` (พิกัดหุ่นยนต์ล่าสุด), `/seam_tracking/distance_from_center_mm` (ระยะห่างรอยเชื่อม), `/seam_tracking/colorized_depth`
   - **หัวข้อที่ Publish**: `/viz/robot_path` (เส้นทิศทางหุ่น), `/viz/corrected_seam_path` (เส้นเส้นทางรอยเชื่อม 3D), `/viz/corrected_seam_path_marker`

3. **`synthetic_seam_cloud.py`**
   - **หน้าที่**: จำลองเส้นพอยต์คลาวด์ (Point Cloud) 3 มิติแบบหนาๆ ของรอยเชื่อม เพื่อใช้ในการฉายภาพให้เห็นชัดเจนบน Rviz สมจริง โดยการสร้างจุดและจำลอง Noise ให้เส้นมีความกว้างตามรอยเชื่อมจริง
   - **หัวข้อที่ Subscribe**: `/viz/corrected_seam_path` (จุดรอยเชื่อมจาก `compare_robot_seam.py`)
   - **หัวข้อที่ Publish**: `/viz/registered_seam_cloud` (ข้อมูลพอยต์คลาวด์ 3 มิติของรอยเชื่อมแบบเต็มเส้น)

4. **`defect_mapper_node.py`** (เปลี่ยนชื่อจาก *defect_mapper_node2.py*)
   - **หน้าที่**: ตรวจจับจุดบกพร่อง (Defect) ของแนวเชื่อมบนภาพถ่ายใหม่ๆ ด้วยโมเดลปัญญาประดิษฐ์ YOLO (ใช้ชั่งน้ำหนักจาก `best.pt` หรือ `yolo11n-seg.pt`) และทำการแปลงข้อมูลพิกัดในกล้องไปยัง 3 มิติเพื่อวาดจุดบนแผนที่
   - **หัวข้อที่ Subscribe**: `/seam_tracking/colorized_depth` (ภาพความลึก), `/Odometry`
   - **หัวข้อที่ Publish**: `/defect_markers` หรืออื่นๆ ที่แสดงมาร์กเกอร์จุดบกพร่องขึ้นบนมุมมองโลก Rviz

5. **`defect_visualization.py`**
   - **หน้าที่**: เป็นไฟล์ Library หรือเครื่องมือเสริม (Helper) ที่เตรียมไว้ใช้สร้าง/วาดกล่อง Bounding box แบบ 3 มิติ ถูกดึงไปใช้งานเป็นส่วนประกอบร่วมกับ `defect_mapper_node.py` โดยไม่ต้องรันตัวมันเอง

6. **`run_nodes.sh`**
   - **หน้าที่**: สคริปต์หลัก (Entry point) ในการเริ่มทำงานทุกโหนดพร้อมกันอย่างถูกต้องตามลำดับ และรับพารามิเตอร์โหมดเริ่มต้น (เช่น `long` เส้นตรง หรือ `curve` แบบวงกลม) ก่อนแจกจ่ายพารามิเตอร์ให้กับโหนด ROS2 ต่างๆ พร้อมระบบ Auto-save ตอนจบ

## 🔄 การสื่อสารพูดคุยกัน (Communication Flow ระหว่าง Node)
กระแสของข้อมูลไหลตามรูปการทำงานดังนี้:
1. **การระบุแนวเชื่อม (2D -> 1D Distance)**: `seam_signal_processor.py` อ่านกล้อง -> ประมวลผลเป็นระยะมิลลิเมตร -> ส่งต่อเพื่อประมวลพิกัดโลกด้วยท็อปปิค `/seam_tracking/distance_from_center_mm`
2. **การสร้างพิกัดแผนที่ (1D -> 3D Path)**: `compare_robot_seam.py` นำมุม+ระยะทางหุ่นยนต์จาก Odometry มารวมกับข้อมูลมิลลิเมตร -> ส่งเป็นเส้นบอกตำแหน่งพิกัดโลก (World Frame) กลับเข้าไปใน ROS2 ผ่านท็อปปิค `/viz/corrected_seam_path` 
3. **การแสดงผลให้เห็นเป็นรูปธรรม 3D (3D Path -> 3D Cloud)**: `synthetic_seam_cloud.py` คอยรับฟังพิกัด 3D จากท็อปปิคดังกล่าว -> กระจายจุดออกให้เป็นก้อนพอยต์คลาวด์ (Point Cloud) ตัวหนาเพื่อแสดงสวยๆ บน RViz (`/viz/registered_seam_cloud`)
4. **การตรวจจับจุดบกพร่องแยกอิสระ (Image -> 3D Defect Markers)**: กล้องส่งภาพเข้าให้ YOLO ประเมินผลในโหนด `defect_mapper_node.py` -> เมื่อตรวจจับเจอความผิดปกติ จะนำมาสร้างเป็นกล่องลูกบาศก์สี 3D ไว้ลงจุดบอกตำแหน่งใน RViz โดยอิงจากเฟรมอ้างอิงของโลก
