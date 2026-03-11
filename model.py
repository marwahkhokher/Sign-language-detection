"""
model.py
--------
Loads a pretrained Faster R-CNN model with ResNet-50 FPN backbone
and modifies the classification head for the ASL sign language classes.

Architecture Overview:
  Input Image
      │
  Backbone (ResNet-50 + FPN)   ← Feature extraction
      │
  RPN (Region Proposal Network) ← Generates object proposals
      │
  RoI Align                     ← Crops features per proposal
      │
  Box Head + Classifier         ← Predicts class + refined box
      │
  Output: boxes, labels, scores
"""

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from dataset import NUM_CLASSES


def get_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> torch.nn.Module:
    """
    Load Faster R-CNN with ResNet-50 FPN backbone.
    Replace the box classifier head for custom classes.

    Args:
        num_classes: Total classes including background (e.g., 27 for 26 ASL letters).
        pretrained:  Whether to load COCO pretrained weights for the backbone.

    Returns:
        Modified Faster R-CNN model.
    """
    # Load COCO pretrained model (pretrained backbone = much faster convergence)
    model = fasterrcnn_resnet50_fpn(pretrained=pretrained)

    # The pre-trained head expects 91 COCO classes.
    # We replace it with a head for our num_classes.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    print(f"[Model] Faster R-CNN loaded. Head replaced: {in_features} → {num_classes} classes.")
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total params: {total_params:,} | Trainable: {trainable_params:,}")

    return model


def load_trained_model(checkpoint_path: str, num_classes: int = NUM_CLASSES,
                       device: torch.device = None) -> torch.nn.Module:
    """
    Load a previously trained model from a checkpoint file.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        num_classes:     Number of classes (must match saved model).
        device:          Torch device.

    Returns:
        Model in eval mode.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = get_model(num_classes=num_classes, pretrained=False)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"[Model] Loaded checkpoint from '{checkpoint_path}'")
    return model
