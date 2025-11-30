import torch
import cv2
import numpy as np
from models.model import NanoYOLO
from data.synthetic_dataset import ShapeDataset
from utils.utils import convert_cellboxes, non_max_suppression
import random

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def visualize(img, bboxes, save_path="nanoYOLO/results/result.jpg"):
    """
    img: (H, W, 3) numpy array, uint8, RGB or BGR
    bboxes: list of [class_idx, conf, x, y, w, h] (all 0-1 normalized)
    """
    img = img.copy()
    H, W, _ = img.shape
    
    class_names = ["Rect", "Circle"]
    colors = [(0, 255, 0), (0, 0, 255)] # Green for Rect, Red for Circle
    
    for box in bboxes:
        class_idx = int(box[0])
        conf = box[1]
        x, y, w, h = box[2], box[3], box[4], box[5]
        
        # Convert to pixels
        x_px, y_px = int(x * W), int(y * H)
        w_px, h_px = int(w * W), int(h * H)
        
        # Top-left corner
        x1 = int(x_px - w_px / 2)
        y1 = int(y_px - h_px / 2)
        x2 = int(x_px + w_px / 2)
        y2 = int(y_px + h_px / 2)
        
        color = colors[class_idx % 2]
        
        # Draw Box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw Label
        label = f"{class_names[class_idx]}: {conf:.2f}"
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
    cv2.imwrite(save_path, img)
    print(f"Saved result to {save_path}")

def main():
    # 1. Load Model
    model = NanoYOLO(num_classes=2).to(DEVICE)
    try:
        model.load_state_dict(torch.load("nanoYOLO/checkpoints/nanoyolo.pth", map_location=DEVICE))
        print("Loaded model checkpoint.")
    except FileNotFoundError:
        print("No checkpoint found. Please run train.py first.")
        return

    model.eval()

    # 2. Get a random test image
    test_dataset = ShapeDataset(num_samples=5, is_train=False)
    img_tensor, _ = test_dataset[0]
    
    # Keep original image for visualization
    # tensor (C, H, W) -> numpy (H, W, C)
    orig_img = img_tensor.permute(1, 2, 0).numpy()
    orig_img = (orig_img * 255).astype(np.uint8)
    # Synthetic dataset uses OpenCV which is BGR, but we created it as RGB-ish (random colors).
    # Let's just treat it as BGR for opencv.
    
    # 3. Predict
    with torch.no_grad():
        # Add batch dimension
        x = img_tensor.unsqueeze(0).to(DEVICE)
        predictions = model(x)
        
        # 4. Post-processing
        bboxes = convert_cellboxes(predictions, S=7)
        
        # bboxes is list of list of boxes per batch item. We only have 1 item.
        # Each box: [class_idx, score, x, y, w, h]
        bboxes = bboxes[0]
        
        # NMS
        # We need to reformat for NMS: [class, score, x1, y1, x2, y2]? 
        # No, our NMS implementation expects [class, score, x1, y1, x2, y2] IF format="corners"
        # OR [class, score, x, y, w, h] IF format="midpoint" (implied, let's check utils)
        
        # Let's check utils.py implementation again.
        # intersection_over_union handles "midpoint" (x,y,w,h).
        # non_max_suppression takes "bboxes" list.
        # It calls IoU.
        # So we need to pass format="midpoint" to NMS.
        
        nms_boxes = non_max_suppression(bboxes, iou_threshold=0.5, threshold=0.4, box_format="midpoint")
        
    # 5. Visualize
    print(f"Found {len(nms_boxes)} objects.")
    visualize(orig_img, nms_boxes)

if __name__ == "__main__":
    main()

