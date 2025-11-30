import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import random

class ShapeDataset(Dataset):
    def __init__(self, num_samples=1000, image_size=448, grid_size=7, num_classes=2, is_train=True):
        """
        一个生成合成数据集的类。
        包含两个类别：0: Rectangle (矩形), 1: Circle (圆形)
        """
        self.num_samples = num_samples
        self.image_size = image_size
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.is_train = is_train
        self.cell_size = image_size / grid_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 1. 创建空白图像
        img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        
        # 随机背景色 (深色系)
        bg_color = (random.randint(0, 50), random.randint(0, 50), random.randint(0, 50))
        img[:] = bg_color

        # 2. 随机生成 1-3 个物体
        num_objects = random.randint(1, 3)
        boxes = []
        
        for _ in range(num_objects):
            class_id = random.randint(0, self.num_classes - 1)
            
            # 随机大小
            w = random.randint(40, 120)
            h = random.randint(40, 120)
            if class_id == 1: # Circle，保持宽高近似以像个圆
                h = w 
            
            # 随机位置 (中心点)
            cx = random.randint(w // 2, self.image_size - w // 2)
            cy = random.randint(h // 2, self.image_size - h // 2)
            
            color = (random.randint(100, 255), random.randint(100, 255), random.randint(100, 255))
            
            if class_id == 0: # Rectangle
                top_left = (cx - w // 2, cy - h // 2)
                bottom_right = (cx + w // 2, cy + h // 2)
                cv2.rectangle(img, top_left, bottom_right, color, -1)
            else: # Circle
                radius = w // 2
                cv2.circle(img, (cx, cy), radius, color, -1)
                
            # 归一化坐标 (0~1)
            norm_cx = cx / self.image_size
            norm_cy = cy / self.image_size
            norm_w = w / self.image_size
            norm_h = h / self.image_size
            
            boxes.append([class_id, norm_cx, norm_cy, norm_w, norm_h])

        # 3. 转换为 Tensor
        # 图片: (H, W, C) -> (C, H, W)
        img_tensor = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        
        # 4. 编码 Target (YOLOv1 风格)
        # Target shape: (S, S, B*5 + C) -> (7, 7, 1*5 + 2) = (7, 7, 7)
        # 格式: [conf, x, y, w, h, class0, class1] (简化版，每个cell只预测一个box)
        
        target = torch.zeros((self.grid_size, self.grid_size, 5 + self.num_classes))
        
        for box in boxes:
            cls_id, cx, cy, w, h = box
            
            # 确定属于哪个 grid cell
            grid_x = int(cx * self.grid_size)
            grid_y = int(cy * self.grid_size)
            
            # 确保索引不越界
            grid_x = min(grid_x, self.grid_size - 1)
            grid_y = min(grid_y, self.grid_size - 1)
            
            # 如果该 cell 已经有物体了，这里简单策略是：覆盖（或者跳过）
            # 为了教学简单，我们假设一个 cell 只有一个物体
            if target[grid_y, grid_x, 0] == 0:
                # 相对 Grid Cell 的坐标 (0~1)
                # cell_x = cx * S - grid_x
                # cell_y = cy * S - grid_y
                # 为了简化理解，这里我们先存储绝对相对坐标(0-1)，在 Loss 里处理，或者直接存储相对坐标
                # 这里存相对坐标，符合 YOLO 标准
                x_cell = cx * self.grid_size - grid_x
                y_cell = cy * self.grid_size - grid_y
                
                # Confidence
                target[grid_y, grid_x, 0] = 1.0
                
                # Box coords (relative to cell for x,y; relative to image for w,h)
                target[grid_y, grid_x, 1] = x_cell
                target[grid_y, grid_x, 2] = y_cell
                target[grid_y, grid_x, 3] = w # 也可以用 sqrt(w)
                target[grid_y, grid_x, 4] = h
                
                # Class one-hot
                target[grid_y, grid_x, 5 + int(cls_id)] = 1.0
                
        return img_tensor, target

if __name__ == "__main__":
    # 测试代码
    dataset = ShapeDataset(num_samples=5)
    img, target = dataset[0]
    print(f"Image shape: {img.shape}")
    print(f"Target shape: {target.shape}")

