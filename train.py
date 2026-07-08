import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import os

print("系统初始化：正在检测计算硬件环境...")
# 检查并分配 GPU 计算资源
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前计算设备: {device}")

# ==========================================
# 1. 数据预处理与增强 (Data Augmentation)
# ==========================================
# 针对小样本数据集引入随机几何变换与光度扰动，以抑制过拟合现象并提升模型的泛化能力
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),      # 随机水平翻转
    transforms.RandomRotation(20),          # 随机空间旋转 (±20度)
    transforms.ColorJitter(brightness=0.2), # 亮度随机抖动
    transforms.ToTensor(),
    # 采用 ImageNet 标准的均值与标准差进行张量归一化
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==========================================
# 2. 数据集构建与加载 (Dataset Loading)
# ==========================================
# 利用 ImageFolder 自动解析目录结构并生成数据标签 (0: fake, 1: real)
data_dir = 'dataset'
if not os.path.exists(data_dir):
    print(f"致命错误：未找到数据集路径 '{data_dir}'，请检查目录结构。")
    exit()

dataset = datasets.ImageFolder(data_dir, transform=data_transforms)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
print(f"数据集加载完成，包含样本总数: {len(dataset)}")
print(f"类别标签映射表: {dataset.class_to_idx}")

# ==========================================
# 3. 模型初始化与迁移学习 (Model Initialization)
# ==========================================
# 加载在 ImageNet 上预训练的 ResNet18 骨干网络
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = model.fc.in_features
# 重构全连接层 (Fully Connected Layer)，输出维度调整为二分类
model.fc = nn.Linear(num_ftrs, 2) 
model = model.to(device)

# ==========================================
# 4. 损失函数与优化器配置 (Loss & Optimizer)
# ==========================================
criterion = nn.CrossEntropyLoss() # 使用交叉熵损失函数评估分类误差
optimizer = optim.Adam(model.parameters(), lr=0.001) # 使用 Adam 优化算法更新网络权重

# ==========================================
# 5. 核心训练循环 (Training Loop)
# ==========================================
epochs = 15 # 设置全局迭代轮数
print(f"\n开始模型微调训练 (Total Epochs: {epochs})...")

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    
    for inputs, labels in dataloader:
        # 将张量数据迁移至指定计算设备
        inputs, labels = inputs.to(device), labels.to(device) 
        
        optimizer.zero_grad()             # 清空历史梯度
        outputs = model(inputs)           # 正向传播 (Forward Propagation)
        loss = criterion(outputs, labels) # 计算当前批次的损失值
        loss.backward()                   # 反向传播计算梯度 (Backpropagation)
        optimizer.step()                  # 依据梯度更新网络参数
        
        running_loss += loss.item()
        
    # 输出当前 Epoch 的平均训练损失
    print(f"Epoch {epoch+1:2d}/{epochs} | Average Loss: {running_loss/len(dataloader):.4f}")

# ==========================================
# 6. 模型持久化 (Model Persistence)
# ==========================================
torch.save(model.state_dict(), "my_anti_fraud_model.pth")
print("\n模型训练完毕，权重参数已成功保存至: my_anti_fraud_model.pth")