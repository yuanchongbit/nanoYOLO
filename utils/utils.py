import torch

def intersection_over_union(boxes_preds, boxes_labels, box_format="midpoint"):
    """
    Calculates intersection over union

    Parameters:
        boxes_preds (tensor): Predictions of Bounding Boxes (BATCH_SIZE, 4)
        boxes_labels (tensor): Correct labels of Bounding Boxes (BATCH_SIZE, 4)
        box_format (str): midpoint/corners, if boxes (x,y,w,h) or (x1,y1,x2,y2)

    Returns:
        tensor: Intersection over union for all examples
    """

    if box_format == "midpoint":
        box1_x1 = boxes_preds[..., 0:1] - boxes_preds[..., 2:3] / 2
        box1_y1 = boxes_preds[..., 1:2] - boxes_preds[..., 3:4] / 2
        box1_x2 = boxes_preds[..., 0:1] + boxes_preds[..., 2:3] / 2
        box1_y2 = boxes_preds[..., 1:2] + boxes_preds[..., 3:4] / 2
        
        box2_x1 = boxes_labels[..., 0:1] - boxes_labels[..., 2:3] / 2
        box2_y1 = boxes_labels[..., 1:2] - boxes_labels[..., 3:4] / 2
        box2_x2 = boxes_labels[..., 0:1] + boxes_labels[..., 2:3] / 2
        box2_y2 = boxes_labels[..., 1:2] + boxes_labels[..., 3:4] / 2

    elif box_format == "corners":
        box1_x1 = boxes_preds[..., 0:1]
        box1_y1 = boxes_preds[..., 1:2]
        box1_x2 = boxes_preds[..., 2:3]
        box1_y2 = boxes_preds[..., 3:4]
        
        box2_x1 = boxes_labels[..., 0:1]
        box2_y1 = boxes_labels[..., 1:2]
        box2_x2 = boxes_labels[..., 2:3]
        box2_y2 = boxes_labels[..., 3:4]

    x1 = torch.max(box1_x1, box2_x1)
    y1 = torch.max(box1_y1, box2_y1)
    x2 = torch.min(box1_x2, box2_x2)
    y2 = torch.min(box1_y2, box2_y2)

    # .clamp(0) is for the case when they do not intersect
    intersection = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

    box1_area = abs((box1_x2 - box1_x1) * (box1_y2 - box1_y1))
    box2_area = abs((box2_x2 - box2_x1) * (box2_y2 - box2_y1))

    return intersection / (box1_area + box2_area - intersection + 1e-6)

def non_max_suppression(bboxes, iou_threshold, threshold, box_format="corners"):
    """
    Does Non Max Suppression given bboxes

    Parameters:
        bboxes (list): list of lists containing all bboxes with each bboxes
        specified as [class_pred, prob_score, x1, y1, x2, y2]
        iou_threshold (float): threshold where predicted bboxes is correct
        threshold (float): threshold to remove predicted bboxes (independent of IoU)
        box_format (str): "midpoint" or "corners" used to specify bboxes

    Returns:
        list: bboxes after performing NMS given a specific IoU threshold
    """

    assert type(bboxes) == list

    bboxes = [box for box in bboxes if box[1] > threshold]
    bboxes = sorted(bboxes, key=lambda x: x[1], reverse=True)
    bboxes_after_nms = []

    while bboxes:
        chosen_box = bboxes.pop(0)

        bboxes = [
            box
            for box in bboxes
            if box[0] != chosen_box[0]
            or intersection_over_union(
                torch.tensor(chosen_box[2:]),
                torch.tensor(box[2:]),
                box_format=box_format,
            )
            < iou_threshold
        ]

        bboxes_after_nms.append(chosen_box)

    return bboxes_after_nms

def convert_cellboxes(predictions, S=7):
    """
    Converts bounding boxes output from Yolo with
    (Batch, S, S, 7) tensor to (Batch, S*S, 6) tensor.
    6 elements: [class_index, confidence, x, y, w, h] (absolute coordinates)
    """
    # predictions: (N, 7, 7, 7)
    # 0: confidence
    # 1: x (cell relative)
    # 2: y (cell relative)
    # 3: w (image relative)
    # 4: h (image relative)
    # 5,6: class probs
    
    predictions = predictions.to("cpu")
    batch_size = predictions.shape[0]
    
    # Extract coordinates
    # predictions[..., 1:2] is x relative to cell
    # We need to add the cell index to get x relative to grid
    
    # Create a grid of indices
    # shape (S, S)
    cell_indices = torch.arange(S).repeat(batch_size, S, 1).unsqueeze(-1)
    
    x = 1 / S * (predictions[..., 1:2] + cell_indices)
    y = 1 / S * (predictions[..., 2:3] + cell_indices.permute(0, 2, 1, 3))
    w = predictions[..., 3:4]
    h = predictions[..., 4:5]
    
    # Get Class
    # predictions[..., 5:] is class scores
    class_scores, class_indices = torch.max(predictions[..., 5:], dim=-1, keepdim=True)
    confidence = predictions[..., 0:1] * class_scores # Or just objectness
    
    # Concat everything
    # (N, S, S, 6) -> (N, S*S, 6)
    # [class_idx, score, x, y, w, h]
    
    converted_bboxes = torch.cat((class_indices.float(), confidence, x, y, w, h), dim=-1).reshape(batch_size, -1, 6)
    
    return converted_bboxes.tolist()

