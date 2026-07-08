VisionGuard: Real-time Deepfake Defense Terminal
视界卫士：Deepfake 实时防御终端

A Heterogeneous Dual-Engine Defense System Against Deepfake Invasions.
本项目致力于通过“空间域深度学习 + 频率域传统视觉”的异构双核架构，在边缘侧设备上实现对深度伪造（Deepfake）视频的低延迟、高精度实时检测与拦截。

【Core Architecture / 核心架构与技术实现】

This system abandons the limitations of a single pure-vision classification model and builds a multi-dimensional joint defense architecture covering spatial, frequency, and topological domains.
本系统摒弃了单一纯视觉分类模型的局限性，构建了涵盖空间域、频率域与拓扑域的多维联合防御架构。

Spatial Domain: Deep Learning Classifier
(模块一：基于空间域的深度学习分类器)
Core Model: ResNet18 Convolutional Neural Network.
(核心模型：采用 ResNet18 卷积神经网络。)
Details: Fine-tuned the Fully Connected (FC) layer of the pre-trained model using Transfer Learning to build a binary detector specifically for facial forgery spatial features.
(实现细节：基于迁移学习框架，对预训练模型的全连接层进行微调，构建针对人脸伪造空间特征的二分类检测器。)

Frequency Domain: Physical Feature Analysis
(模块二：基于频率域的物理特征分析)
Core Algorithm: Laplacian Operator.
(核心算法：拉普拉斯算子。)
Details: Calculates the global Blur Score to detect the lack of high-frequency noise and over-smoothness typical in AI-generated images (GAN/Diffusion). Acts as a hard threshold to suppress False Positives caused by Shortcut Learning.
(实现细节：针对生成式 AI 图像缺乏真实物理传感器高频噪点、像素分布过度平滑的缺陷，计算全局锐度方差。该模块作为硬性阈值约束，可有效抑制由于“捷径学习”导致的假阳性误报。)

Topological Domain: 3D Face Mesh Tracking
(模块三：面部三维拓扑追踪)
Core Technology: MediaPipe Face Mesh.
(核心技术：MediaPipe Face Mesh。)
Details: Anchors 468 3D facial landmarks to verify facial structure consistency and provides precise ROI visualization on the presentation layer.
(实现细节：在单帧推断的基础上，引入 468 个面部三维特征点锚定，验证面部结构的一致性，并在表现层提供精准的 ROI 可视化。)

【Technology Stack / 技术栈】

Programming Language / 核心编程语言: Python 3.10
Deep Learning / 深度学习框架: PyTorch, Torchvision
Computer Vision / 计算机视觉底层库: OpenCV (cv2)
Topological Tracking / 拓扑特征捕捉: Google MediaPipe
Modern GUI / 现代化图形用户界面: CustomTkinter
Data Processing / 数据处理与计算: NumPy, Pillow

【Quick Start / 快速部署】

Step 1: Environment Setup (第一步：环境依赖配置)
We recommend using Conda to build an isolated virtual environment to avoid C++ library and CUDA version conflicts:
推荐使用 Conda 构建隔离的虚拟环境，以避免底层 C++ 库与 CUDA 版本冲突：
conda create -n visionguard python=3.10 -y
conda activate visionguard
pip install torch torchvision opencv-python mediapipe customtkinter Pillow numpy

Step 2: Hardware Acceleration Adaption (第二步：硬件加速自适应)
The system features built-in PyTorch CUDA scheduling. It will automatically utilize NVIDIA GPU for tensor acceleration if available, or smoothly degrade to CPU inference.
系统内置 PyTorch CUDA 调度逻辑。环境初始化时将自动检测计算资源：若存在 NVIDIA 独立显卡则启用 GPU 张量加速；若无独显，则平滑降级为 CPU 侧推断。

Step 3: Run (第三步：启动指令)
python main_ui.py
(Note: The system calls local test video by default. Change cv2.VideoCapture("test.mp4") to cv2.VideoCapture(0) in main_ui.py to use a physical webcam.)
(注：系统默认调用本地测试视频流。如需接入真实物理摄像头，请在 main_ui.py 中将 cv2.VideoCapture("test.mp4") 修改为 cv2.VideoCapture(0)。)

【Repository Structure / 项目目录结构】

VisionGuard/
|-- main_ui.py              Main Entry: Asynchronous GUI & Dual-Engine Inference (系统主入口：异步 GUI 调度与双核推理引擎)
|-- train.py                Training Script: Data Augmentation & Backpropagation (模型训练脚本：数据增强策略与反向传播逻辑)
|-- my_anti_fraud_model.pth Pre-trained Model Weights (预训练模型权重)
|-- test.mp4                Test Video Stream (测试用例流媒体文件)
|-- dataset/                Few-shot Training Dataset Structure (小样本训练数据集结构)
|-- fake/               Deepfake Samples (深度伪造样本集)
|-- real/               Real Human Samples (真实活体样本集)

【UI Architecture / 前端异步架构】

This system replaces traditional blocking OpenCV windows with CustomTkinter. By utilizing the Main Event Loop, it successfully decouples heavy GPU inference from the UI rendering thread, ensuring non-blocking and smooth interaction while maintaining high-FPS video processing.
本系统在前端架构上淘汰了传统的 OpenCV 阻塞式窗口调用。利用 CustomTkinter 的主事件循环机制与回调逻辑，成功解耦了高负载的 GPU 推理运算与 UI 渲染线程。在保持高帧率视频流处理的同时，确保了用户界面的非阻塞与平滑交互。

【Disclaimer / 免责声明】

This project is solely for academic discussion and engineering practice in Computer Vision and Adversarial Machine Learning. Strict prohibition on applying this system to illegal privacy invasion, monitoring, or other malicious purposes.
本项目仅作为计算机视觉与对抗性机器学习领域的学术探讨与工程实践。严禁将本系统应用于任何非法侵犯隐私、非法监控或其他恶意途径。