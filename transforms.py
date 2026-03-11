"""
transforms.py
-------------
Image transforms and augmentations for Sign Language Detection.

For Faster R-CNN, we only transform the image tensor.
The bounding boxes are passed separately as part of the target dict,
so we must NOT apply spatial augmentations (flip, crop) here unless
we also transform the boxes correspondingly.

For simplicity and correctness, we use safe augmentations:
color jitter, normalization, and tensor conversion.
"""

import torchvision.transforms as T


def get_train_transform():
    """
    Transforms applied during training.
    Includes mild color augmentations to improve generalization.
    """
    return T.Compose([
        T.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.05
        ),
        T.ToTensor(),  # Converts PIL [0-255] -> Tensor [0.0-1.0]
        T.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet mean
            std=[0.229, 0.224, 0.225]      # ImageNet std
        ),
    ])


def get_val_transform():
    """
    Transforms applied during validation and testing.
    No augmentation — only tensor conversion and normalization.
    """
    return T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_inference_transform():
    """
    Transforms applied during inference / FastAPI prediction.
    Same as validation — no augmentation.
    """
    return T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
