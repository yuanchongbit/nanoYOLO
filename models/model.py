import torch
import torch.nn as nn

class NanoYOLO(nn.Module):
    def __init__(self, num_classes=2):
        super(NanoYOLO, self).__init__()
        self.num_classes = num_classes
        self.S = 7 # Grid size
        self.B = 1 # Number of bounding boxes per cell (简化为一个)
        self.out_channels = 5 * self.B + self.num_classes
        
        # 简单的卷积特征提取网络
        # Input: 3 x 448 x 448
        self.features = nn.Sequential(
            # Block 1: -> 224
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2: -> 112
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3: -> 56
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4: -> 28
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 5: -> 14
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 6: -> 7
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 7: Keep 7x7, increase depth
            nn.Conv2d(512, 1024, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
        )
        
        # Prediction Head
        self.head = nn.Sequential(
            nn.Conv2d(1024, self.out_channels, kernel_size=1, stride=1, padding=0),
            # 最后一层我们通常不用 ReLU，因为回归坐标可以是任意值(虽然这里用了 sigmoid 限定)
            # 但为了让网络自己学习范围，我们稍后在 forward 里处理激活
        )

    def forward(self, x):
        x = self.features(x)
        x = self.head(x)
        
        # x shape: (Batch, 5+C, 7, 7)
        # Permute to (Batch, 7, 7, 5+C)
        x = x.permute(0, 2, 3, 1)
        
        # Apply Sigmoid to:
        # - Confidence (index 0) -> 0~1
        # - x, y (index 1, 2) -> 0~1 (relative to cell)
        # - w, h (index 3, 4) -> 0~1 (relative to image)
        # - classes (index 5...) -> Softmax or Sigmoid? YOLO usually uses Sigmoid or Softmax. 
        #   Using Sigmoid for multi-label or simplified logic.
        
        return torch.sigmoid(x) 

if __name__ == "__main__":
    model = NanoYOLO()
    dummy_input = torch.randn(2, 3, 448, 448)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}") # Should be [2, 7, 7, 7]

