import cv2
import mediapipe as mp
import numpy as np

# ==========================================
# 1. 核心模型层：我们的初代“AI 大脑”
# ==========================================
def analyze_face(face_image):
    """
    分析人脸真伪的核心算法
    这里我们使用拉普拉斯方差来检测图像的纹理和边缘锐度。
    Deepfake 假脸往往会丢失高频细节（显得异常平滑）或存在拼接模糊。
    """
    # 将彩色的脸变成黑白，方便电脑计算纹理
    gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    
    # 计算拉普拉斯方差（代表图像的清晰度和细节丰富度）
    score = cv2.Laplacian(gray_face, cv2.CV_64F).var()
    
    # 模拟一个深度学习的概率转换逻辑 (这里设一个阈值，比如 100)
    # 分数越低，说明脸部越模糊/不自然，被 AI 换脸的概率越高
    if score < 100:
        is_fake = True
        confidence = max(50.0, 100 - (score / 2)) # 算出假脸概率
    else:
        is_fake = False
        confidence = min(99.9, score / 5) # 算出真脸概率
        
    return is_fake, confidence

# ==========================================
# 2. 感知与展示层：初始化摄像头和 UI
# ==========================================
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.7)

# 读取你昨天的视频文件 (如果想换别的测试视频，改这里就行)
cap = cv2.VideoCapture("test.mp4")

print("🛡️ 反诈先锋 V2.0 - 实时监测系统已启动...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        # 如果视频播完了，自动重新从头播放，方便我们观察
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            ih, iw, _ = frame.shape
            
            x = int(bboxC.xmin * iw)
            y = int(bboxC.ymin * ih)
            w = int(bboxC.width * iw)
            h = int(bboxC.height * ih)

            # 抠出人脸
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(iw, x + w), min(ih, y + h)
            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size != 0:
                # ==========================================
                # 3. 呼叫大脑进行推理
                # ==========================================
                face_resized = cv2.resize(face_crop, (224, 224))
                is_fake, confidence = analyze_face(face_resized)

                # ==========================================
                # 4. 国赛级 UI 渲染 (红绿灯报警系统)
                # ==========================================
                if is_fake:
                    color = (0, 0, 255) # 红色 (BGR格式)
                    label = f"WARNING: FAKE AI ({confidence:.1f}%)"
                    # 画一个稍微粗一点的红框，加强警示感
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                else:
                    color = (0, 255, 0) # 绿色
                    label = f"REAL HUMAN ({confidence:.1f}%)"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # 在人脸框上面打上标签
                # 画一个底色方块让文字更清晰
                cv2.rectangle(frame, (x1, y1 - 30), (x1 + 300, y1), color, cv2.FILLED)
                cv2.putText(frame, label, (x1 + 5, y1 - 10), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    # 显示监控画面
    cv2.imshow('Deepfake Live Detector - Defense System', frame)

    # 按 'q' 键退出程序 (稍微放慢一点播放速度，30毫秒一帧)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("🛑 系统已安全关闭。")