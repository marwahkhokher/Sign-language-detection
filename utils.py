"""
utils.py
--------
Shared utility functions for the Sign Language Detection project.
"""

import os
import cv2
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

from dataset import CLASSES


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return best available device."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Utils] Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    return device


def visualize_sample(dataset, idx: int = 0, save_path: str = None):
    """
    Visualize a single sample from the dataset with ground truth boxes.
    Useful for verifying annotations loaded correctly.
    """
    img_tensor, target = dataset[idx]

    # Denormalize image
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img  = img_tensor * std + mean
    img  = img.permute(1, 2, 0).numpy()
    img  = np.clip(img, 0, 1)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.imshow(img)

    boxes  = target['boxes'].numpy()
    labels = target['labels'].numpy()

    for box, lbl in zip(boxes, labels):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        rect = patches.Rectangle((x1, y1), w, h,
                                  linewidth=2, edgecolor='lime', facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1 - 4, CLASSES[lbl],
                color='lime', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))

    ax.set_title(f"Sample #{idx} — {len(boxes)} object(s)")
    ax.axis('off')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[Utils] Sample saved to '{save_path}'")

    plt.show()
    plt.close()


def visualize_grid(dataset, n: int = 9, save_path: str = None):
    """Visualize a grid of N samples from the dataset."""
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    axes = np.array(axes).reshape(-1)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    indices = random.sample(range(len(dataset)), min(n, len(dataset)))

    for i, idx in enumerate(indices):
        img_tensor, target = dataset[idx]
        img = (img_tensor * std + mean).permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        axes[i].imshow(img)

        for box, lbl in zip(target['boxes'].numpy(), target['labels'].numpy()):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                      linewidth=2, edgecolor='lime', facecolor='none')
            axes[i].add_patch(rect)
            axes[i].text(x1, y1 - 2, CLASSES[lbl], color='lime', fontsize=8,
                         bbox=dict(facecolor='black', alpha=0.6, pad=1))

        axes[i].set_title(f"idx={idx}", fontsize=8)
        axes[i].axis('off')

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.suptitle("Dataset Sample Grid (Ground Truth Annotations)", fontsize=13)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Utils] Grid saved to '{save_path}'")
    plt.show()
    plt.close()


def print_class_distribution(dataset):
    """Count and print how many instances per class exist in the dataset."""
    from collections import Counter
    counts = Counter()
    for _, target in dataset:
        for lbl in target['labels'].tolist():
            counts[CLASSES[lbl]] += 1

    print(f"\n[Utils] Class distribution ({len(dataset)} images):")
    for cls, count in sorted(counts.items()):
        bar = '█' * min(count // 5, 40)
        print(f"  {cls:<4} {count:4d}  {bar}")
    print(f"  Total annotations: {sum(counts.values())}")
    return counts
