# NanoYOLO

NanoYOLO 是一个专为教育目的设计的极简目标检测项目。它旨在帮助计算机专业的学生快速理解 YOLO (You Only Look Once) 的核心概念，通过最少的代码量实现一个可运行的目标检测器。

## 特点

*   **零依赖数据**：无需下载 COCO 或 VOC 等庞大数据集。项目内置简单的几何形状（圆形、矩形）数据生成器，即安即用。
*   **结构清晰**：代码结构简单，分为 `data`, `models`, `utils`，方便阅读。
*   **核心还原**：实现了 YOLOv1 的核心思想（Grid Cell, Bounding Box Regression, NMS, Loss Function）。
*   **轻量级**：可以在普通 CPU 上快速训练和推理。

## 快速开始

### 1. 环境准备

你需要安装 PyTorch, NumPy 和 OpenCV。

```bash
pip install torch torchvision numpy opencv-python
```

### 2. 训练模型

运行 `train.py` 开始训练。由于使用的是合成数据，模型会一边生成数据一边训练。

```bash
python -m train
```

默认训练 10 个 Epoch。训练完成后，权重会保存为 `checkpoints/nanoyolo.pth`。

### 3. 推理测试

运行 `detect.py` 查看效果。它会生成一张随机测试图片，进行预测，并保存结果为 `results/result.jpg`。

```bash
python -m detect
```

## 项目结构

*   `data/synthetic_dataset.py`: 动态生成包含随机矩形和圆形的图像数据。
*   `models/model.py`: 定义了一个简单的 CNN 网络，输出 7x7 的 Grid。
*   `models/loss.py`: 实现了 YOLO 的损失函数（坐标误差 + 置信度误差 + 类别误差）。
*   `utils/utils.py`: 包含 IoU 计算、非极大值抑制 (NMS) 等工具函数。
*   `train.py`: 训练主循环。
*   `detect.py`: 推理演示脚本。

## 原理简介

本项目将输入图像 (448x448) 划分为 7x7 的网格。每个网格负责预测中心点落在该网格内的物体。
模型输出维度为 `(Batch, 7, 7, 7)`，其中最后一个维度的 7 个值分别代表：
`[Confidence, x, y, w, h, Class0_Prob, Class1_Prob]`

*   `Confidence`: 是否包含物体。
*   `x, y`: 物体中心相对于网格左上角的偏移。
*   `w, h`: 物体宽高相对于整张图的比例。
*   `Class_Prob`: 物体属于某一类的概率。

## 进阶练习

如果你已经掌握了本项目，可以尝试以下改进：
1.  支持真实数据集（如 Pascal VOC）。
2.  引入 Anchor Box 机制（升级为 YOLOv2/v3）。
3.  添加数据增强（旋转、剪裁、色彩变换）。
4.  将 Backbone 替换为更强的网络（如 ResNet18）。

