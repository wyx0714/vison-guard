import cv2
import mediapipe as mp
import os
import time

# ==========================================
# 1. 基础设置与初始化
# ==========================================
# 创建保存人脸的文件夹（如果没有的话自动创建）
SAVE_DIR = "dataset"
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# 初始化 MediaPipe 人脸检测器
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.7)

# 打开摄像头
# 修改后的代码（注意：文件名要加英文的双引号，且和你的视频名字一模一样）：
cap = cv2.VideoCapture("test.mp4")
count = 0 # 记录抓取了多少张脸

print("核心感知层已启动，按 'q' 键退出...")

# ==========================================
# 2. 核心处理循环
# ==========================================
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("无法获取摄像头画面")
        break

    # MediaPipe 需要 RGB 格式，摄像头默认是 BGR
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    # 如果检测到了人脸
    if results.detections:
        for detection in results.detections:
            # 获取人脸框的相对坐标（0到1之间的小数）
            bboxC = detection.location_data.relative_bounding_box
            ih, iw, _ = frame.shape # 获取画面的高和宽
            
            # 将相对坐标转换为真实的像素坐标
            x = int(bboxC.xmin * iw)
            y = int(bboxC.ymin * ih)
            w = int(bboxC.width * iw)
            h = int(bboxC.height * ih)

            # --- 工程化细节：增加 Padding（向外扩展一点，保留下巴和额头边缘） ---
            padding_x = int(w * 0.2)
            padding_y = int(h * 0.2)
            
            x1 = max(0, x - padding_x)
            y1 = max(0, y - padding_y * 2) # 额头留多一点
            x2 = min(iw, x + w + padding_x)
            y2 = min(ih, y + h + padding_y)

            # --- 抠图与标准化 ---
            # 从画面中切出人脸
            face_crop = frame[y1:y2, x1:x2]
            
            # 防止极少数情况下抠出空图报错
            if face_crop.size != 0:
                # 统一缩放为 224x224（这是后续深度学习模型的标准输入尺寸）
                face_resized = cv2.resize(face_crop, (224, 224))
                
                # 画一个酷炫的绿色框显示在屏幕上（仅供观赏，不存入文件）
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, "Target Locked", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # 每隔约 0.5 秒保存一张图片（防止存得太快塞满硬盘）
                if count % 15 == 0: 
                    timestamp = int(time.time() * 1000)
                    filename = os.path.join(SAVE_DIR, f"face_{timestamp}.jpg")
                    cv2.imwrite(filename, face_resized)
                    print(f"成功提取人脸特征：{filename}")
                
                count += 1

    # 显示监控画面
    cv2.imshow('Deepfake Defense System - V1.0', frame)

    # 按 'q' 键退出程序
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

# ==========================================
# 3. 安全释放资源
# ==========================================
cap.release()
cv2.destroyAllWindows()
print("系统已安全关闭。")