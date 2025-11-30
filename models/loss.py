import torch
import torch.nn as nn
from utils.utils import intersection_over_union

class YoloLoss(nn.Module):
    def __init__(self):
        super(YoloLoss, self).__init__()
        self.mse = nn.MSELoss(reduction="sum")
        
        # Hyperparameters from YOLO paper
        self.lambda_coord = 5
        self.lambda_noobj = 0.5

    def forward(self, predictions, target):
        # predictions are shaped (BATCH_SIZE, S, S, C + B*5) = (N, 7, 7, 7)
        # target is shaped (BATCH_SIZE, S, S, C + 5) = (N, 7, 7, 7) (assuming B=1 for simplicity)
        
        # Determine which cells contain an object
        # target[..., 0] is confidence score (1 if object, 0 otherwise)
        exists_box = target[..., 0].unsqueeze(3) # (N, 7, 7, 1)

        # ======================== #
        #   FOR BOX COORDINATES    #
        # ======================== #
        
        # Set boxes with no object in them to 0. We only calculate loss for cells with objects.
        box_predictions = exists_box * predictions[..., 1:5]
        box_targets = exists_box * target[..., 1:5]

        # Take sqrt of width, height of boxes to ensure that
        # slightly differences in large boxes matter less than small boxes
        # Note: to avoid NaN, add a small epsilon, and sign function to keep gradient direction if negative (though ReLU/Sigmoid prevents negative)
        # For simplicity in this nano version, we can skip sqrt or use it carefully.
        # Let's skip sqrt for simplicity, or use it if we find convergence issues.
        # box_predictions[..., 2:4] = torch.sign(box_predictions[..., 2:4]) * torch.sqrt(torch.abs(box_predictions[..., 2:4]) + 1e-6)
        # box_targets[..., 2:4] = torch.sqrt(box_targets[..., 2:4])

        box_loss = self.mse(box_predictions, box_targets)

        # ======================== #
        #   FOR OBJECT LOSS        #
        # ======================== #

        # pred_box is the confidence score for the bbox
        pred_box = predictions[..., 0:1]
        target_box = target[..., 0:1]

        # Object Loss
        object_loss = self.mse(exists_box * pred_box, exists_box * target_box)

        # ======================== #
        #   FOR NO OBJECT LOSS     #
        # ======================== #

        # No Object Loss
        no_object_loss = self.mse(
            (1 - exists_box) * pred_box,
            (1 - exists_box) * target_box
        )

        # ======================== #
        #   FOR CLASS LOSS         #
        # ======================== #

        class_predictions = exists_box * predictions[..., 5:]
        class_targets = exists_box * target[..., 5:]

        class_loss = self.mse(class_predictions, class_targets)

        # ======================== #
        #   TOTAL LOSS             #
        # ======================== #

        loss = (
            self.lambda_coord * box_loss
            + object_loss
            + self.lambda_noobj * no_object_loss
            + class_loss
        )

        return loss / predictions.shape[0] # Normalize by batch size

