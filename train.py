"""
train.py
--------
Training pipeline for Sign Language Faster R-CNN model.

Usage:
    python train.py

Saves:
    outputs/checkpoints/best_model.pth
    outputs/checkpoints/last_model.pth
    outputs/training_loss.png
"""

import os
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dataset import SignLanguageDataset, collate_fn, NUM_CLASSES
from transforms import get_train_transform, get_val_transform
from model import get_model

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # Dataset paths (update to match your extracted Roboflow dataset)
    "train_img_dir": "dataset/train/images",
    "train_ann_dir": "dataset/train/annotations",
    "val_img_dir":   "dataset/valid/images",
    "val_ann_dir":   "dataset/valid/annotations",

    # Training hyperparameters
    "num_epochs":    15,
    "batch_size":    4,
    "learning_rate": 0.005,
    "momentum":      0.9,
    "weight_decay":  0.0005,
    "lr_step_size":  7,
    "lr_gamma":      0.1,
    "num_workers":   2,

    # Output paths
    "checkpoint_dir": "outputs/checkpoints",
    "plot_path":      "outputs/training_loss.png",
}


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    """Run one full training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    num_batches = len(data_loader)

    for batch_idx, (images, targets) in enumerate(data_loader):
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Skip batch if any target has no boxes
        if any(t["boxes"].shape[0] == 0 for t in targets):
            continue

        try:
            loss_dict = model(images, targets)
        except Exception as e:
            print(f"  [WARNING] Batch {batch_idx} skipped: {e}")
            continue

        losses = sum(loss for loss in loss_dict.values())

        if not torch.isfinite(losses):
            print(f"  [WARNING] Non-finite loss at batch {batch_idx}, skipping.")
            continue

        optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += losses.item()

        if batch_idx % 20 == 0:
            loss_str = " | ".join([f"{k}: {v.item():.4f}" for k, v in loss_dict.items()])
            print(f"  Epoch [{epoch}] Step [{batch_idx}/{num_batches}] — {loss_str}")

    return total_loss / max(num_batches, 1)


def validate(model, data_loader, device):
    """Run validation to compute loss (model briefly set to train for loss)."""
    model.train()  # Must be in train mode to get loss dict
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, targets in data_loader:
            images  = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            if any(t["boxes"].shape[0] == 0 for t in targets):
                continue

            try:
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                if torch.isfinite(losses):
                    total_loss += losses.item()
                    num_batches += 1
            except Exception:
                continue

    return total_loss / max(num_batches, 1)


def plot_losses(train_losses, val_losses, save_path):
    """Save training/validation loss curves."""
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, 'b-o', label='Train Loss', markersize=4)
    plt.plot(epochs, val_losses,   'r-s', label='Val Loss',   markersize=4)
    plt.title("Training and Validation Loss", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Train] Loss plot saved to '{save_path}'")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Using device: {device}")

    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)

    # ── Datasets & Loaders ───────────────────────────────────────────────────
    train_dataset = SignLanguageDataset(
        CONFIG["train_img_dir"],
        CONFIG["train_ann_dir"],
        transforms=get_train_transform()
    )
    val_dataset = SignLanguageDataset(
        CONFIG["val_img_dir"],
        CONFIG["val_ann_dir"],
        transforms=get_val_transform()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=CONFIG["num_workers"]
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=CONFIG["num_workers"]
    )

    print(f"[Train] Train: {len(train_dataset)} images | Val: {len(val_dataset)} images")

    # ── Model ────────────────────────────────────────────────────────────────
    model = get_model(num_classes=NUM_CLASSES, pretrained=True)
    model.to(device)

    # ── Optimizer & Scheduler ────────────────────────────────────────────────
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=CONFIG["learning_rate"],
        momentum=CONFIG["momentum"],
        weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=CONFIG["lr_step_size"],
        gamma=CONFIG["lr_gamma"]
    )

    # ── Training Loop ────────────────────────────────────────────────────────
    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    for epoch in range(1, CONFIG["num_epochs"] + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{CONFIG['num_epochs']}  |  LR: {scheduler.get_last_lr()}")
        print('='*60)

        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)
        val_loss   = validate(model, val_loader, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"\n[Epoch {epoch}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(CONFIG["checkpoint_dir"], "best_model.pth")
            torch.save(model.state_dict(), best_path)
            print(f"  ✅ New best model saved (val_loss={best_val_loss:.4f})")

        # Always save last model
        last_path = os.path.join(CONFIG["checkpoint_dir"], "last_model.pth")
        torch.save(model.state_dict(), last_path)

    # ── Save loss plot ───────────────────────────────────────────────────────
    plot_losses(train_losses, val_losses, CONFIG["plot_path"])
    print(f"\n[Train] Training complete. Best val loss: {best_val_loss:.4f}")
    print(f"[Train] Best model: {os.path.join(CONFIG['checkpoint_dir'], 'best_model.pth')}")


if __name__ == "__main__":
    main()
