import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from models.model import NanoYOLO
from models.loss import YoloLoss
from data.synthetic_dataset import ShapeDataset
import os
import time

# Hyperparameters
LEARNING_RATE = 2e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16 
WEIGHT_DECAY = 0
EPOCHS = 10 # 简单任务10轮应该够了
NUM_WORKERS = 0 # Set to 0 for compatibility on most systems
PIN_MEMORY = True
LOAD_MODEL = False
LOAD_MODEL_FILE = "checkpoints/nanoyolo.pth"

def train_fn(train_loader, model, optimizer, loss_fn):
    model.train()
    mean_loss = []

    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(DEVICE), y.to(DEVICE)

        out = model(x)
        loss = loss_fn(out, y)
        
        mean_loss.append(loss.item())
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch_idx % 10 == 0:
            print(f"Batch {batch_idx}/{len(train_loader)} - Loss: {loss.item():.4f}")

    print(f"Mean loss was {sum(mean_loss)/len(mean_loss):.4f}")

def main():
    print(f"Training on {DEVICE}")
    model = NanoYOLO(num_classes=2).to(DEVICE)
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loss_fn = YoloLoss()

    train_dataset = ShapeDataset(num_samples=1000, is_train=True)
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        shuffle=True,
        drop_last=False,
    )

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        start_time = time.time()
        train_fn(train_loader, model, optimizer, loss_fn)
        print(f"Epoch time: {time.time() - start_time:.2f}s")
        
        # Save model
        if (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1:
            torch.save(model.state_dict(), "nanoYOLO/checkpoints/nanoyolo.pth")
            print("Model saved to nanoYOLO/checkpoints/nanoyolo.pth")

if __name__ == "__main__":
    main()

