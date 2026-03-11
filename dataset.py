"""
dataset.py
----------
Custom PyTorch Dataset for Sign Language Detection using Pascal VOC XML annotations.
Supports both the main external dataset and the small custom self-annotated dataset.

ANNOTATION NOTE:
Annotation is the most critical step in any object detection pipeline.
The quality of bounding box annotations directly determines model performance.
A poorly annotated dataset produces a poorly performing model — no matter
how good the architecture is. This applies equally to Faster R-CNN and YOLO models.
"""

import os
import torch
import numpy as np
import xml.etree.ElementTree as ET
from PIL import Image
from torch.utils.data import Dataset


# ──────────────────────────────────────────────────────────────────────────────
# Label Mapping
# ──────────────────────────────────────────────────────────────────────────────
# Index 0 is ALWAYS reserved for background in Faster R-CNN.
# Classes start from index 1.

CLASSES = [
    '__background__',  # 0 — reserved, do not use in annotations
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]

NUM_CLASSES = len(CLASSES)  # 27 (26 letters + background)

# Dictionary for fast label lookup
LABEL_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}


def parse_voc_xml(xml_path: str):
    """
    Parse a Pascal VOC XML annotation file.

    Returns:
        boxes  (list of [xmin, ymin, xmax, ymax])
        labels (list of int class indices)
    """
    boxes, labels = [], []

    if not os.path.exists(xml_path):
        return boxes, labels

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as e:
        print(f"[WARNING] Could not parse {xml_path}: {e}")
        return boxes, labels

    for obj in root.findall('object'):
        # Get label name — normalize to uppercase
        name_el = obj.find('name')
        if name_el is None:
            continue
        name = name_el.text.strip().upper()

        if name not in LABEL_TO_IDX:
            print(f"[WARNING] Unknown label '{name}' in {xml_path}, skipping.")
            continue

        label_idx = LABEL_TO_IDX[name]

        bndbox = obj.find('bndbox')
        if bndbox is None:
            continue

        try:
            xmin = float(bndbox.find('xmin').text)
            ymin = float(bndbox.find('ymin').text)
            xmax = float(bndbox.find('xmax').text)
            ymax = float(bndbox.find('ymax').text)
        except (TypeError, ValueError, AttributeError):
            print(f"[WARNING] Invalid bndbox in {xml_path}, skipping object.")
            continue

        # Validate box dimensions
        if xmax <= xmin or ymax <= ymin:
            print(f"[WARNING] Degenerate box [{xmin},{ymin},{xmax},{ymax}] in {xml_path}, skipping.")
            continue

        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(label_idx)

    return boxes, labels


class SignLanguageDataset(Dataset):
    """
    Custom PyTorch Dataset for ASL Sign Language Detection.

    Loads images and Pascal VOC XML annotations from a given directory.
    Compatible with torchvision's Faster R-CNN target format.

    Args:
        img_dir    (str): Path to images folder.
        ann_dir    (str): Path to annotations (XML files) folder.
        transforms: Optional transforms to apply to images.
    """

    def __init__(self, img_dir: str, ann_dir: str, transforms=None):
        self.img_dir    = img_dir
        self.ann_dir    = ann_dir
        self.transforms = transforms

        # Collect all valid image files
        self.img_files = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

        if len(self.img_files) == 0:
            raise ValueError(f"No images found in '{img_dir}'")

        print(f"[Dataset] Loaded {len(self.img_files)} images from '{img_dir}'")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_name  = self.img_files[idx]
        img_path  = os.path.join(self.img_dir, img_name)
        xml_name  = os.path.splitext(img_name)[0] + '.xml'
        xml_path  = os.path.join(self.ann_dir, xml_name)

        # ── Load image ──────────────────────────────────────────────────────
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to load image '{img_path}': {e}")

        img_width, img_height = img.size

        # ── Parse annotation ─────────────────────────────────────────────────
        boxes, labels = parse_voc_xml(xml_path)

        # ── Build target dict ────────────────────────────────────────────────
        if len(boxes) == 0:
            # Image with no valid annotations — still usable as negative sample
            target = {
                "boxes":    torch.zeros((0, 4), dtype=torch.float32),
                "labels":   torch.zeros((0,),   dtype=torch.int64),
                "image_id": torch.tensor([idx]),
                "area":     torch.zeros((0,),   dtype=torch.float32),
                "iscrowd":  torch.zeros((0,),   dtype=torch.int64),
            }
        else:
            boxes_tensor  = torch.as_tensor(boxes,  dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)

            # Clamp boxes to image bounds
            boxes_tensor[:, 0].clamp_(min=0, max=img_width)
            boxes_tensor[:, 1].clamp_(min=0, max=img_height)
            boxes_tensor[:, 2].clamp_(min=0, max=img_width)
            boxes_tensor[:, 3].clamp_(min=0, max=img_height)

            area = (boxes_tensor[:, 3] - boxes_tensor[:, 1]) * \
                   (boxes_tensor[:, 2] - boxes_tensor[:, 0])

            target = {
                "boxes":    boxes_tensor,
                "labels":   labels_tensor,
                "image_id": torch.tensor([idx]),
                "area":     area,
                "iscrowd":  torch.zeros((len(boxes),), dtype=torch.int64),
            }

        # ── Apply transforms ─────────────────────────────────────────────────
        if self.transforms:
            img = self.transforms(img)

        return img, target

    def get_img_path(self, idx):
        """Utility: return path to image at index idx (for visualisation)."""
        return os.path.join(self.img_dir, self.img_files[idx])


def collate_fn(batch):
    """
    Custom collate function for object detection DataLoaders.
    Required because each image can have a different number of boxes.
    """
    return tuple(zip(*batch))
