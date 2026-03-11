"""
visualize_features.py
---------------------
Visualize feature maps from the Faster R-CNN backbone:

  1. BEFORE RPN — Feature maps from ResNet-50 backbone (layer2, layer3, layer4)
  2. AFTER  RPN — FPN output feature maps that feed into the RPN/RoI heads
  3. RPN PROPOSALS — Visualize the top-N region proposals on the image

Usage:
    python visualize_features.py --img_path dataset/test/images/some_image.jpg
"""

import os
import cv2
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as T
from torchvision.ops import nms

from dataset import CLASSES
from model import load_trained_model

CONFIG = {
    "checkpoint_path":  "outputs/checkpoints/best_model.pth",
    "output_dir":       "outputs/feature_maps",
    "proposals_dir":    "outputs/proposals",
    "num_channels":     8,     # How many channels to visualize per feature layer
    "top_k_proposals":  20,    # Number of RPN proposals to visualize
}


def get_image_tensor(image_path: str, device: torch.device):
    """Load image and convert to normalized tensor."""
    img_pil = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(img_pil).unsqueeze(0).to(device), img_pil


def visualize_feature_maps(fmap_dict: dict, title_prefix: str,
                            save_dir: str, n_channels: int = 8):
    """
    Plot and save feature maps from a given layer dict (FPN output is OrderedDict).

    Args:
        fmap_dict : dict mapping layer name -> feature tensor [1, C, H, W]
        title_prefix: used in figure title and filename
        save_dir   : directory to save figures
        n_channels : number of channels to visualize
    """
    os.makedirs(save_dir, exist_ok=True)

    for layer_name, fmap in fmap_dict.items():
        if isinstance(fmap, torch.Tensor):
            fmap = fmap.squeeze(0).cpu().detach()   # [C, H, W]
        else:
            continue

        n = min(n_channels, fmap.shape[0])
        ncols = 4
        nrows = (n + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3))
        axes = np.array(axes).reshape(-1)
        fig.suptitle(f"{title_prefix} — Layer: {layer_name}  [{fmap.shape}]", fontsize=12)

        for i in range(len(axes)):
            if i < n:
                channel = fmap[i].numpy()
                # Normalize for visualization
                channel = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)
                axes[i].imshow(channel, cmap='viridis')
                axes[i].set_title(f"Ch {i+1}", fontsize=8)
            axes[i].axis('off')

        plt.tight_layout()
        safe_name = layer_name.replace('.', '_').replace('/', '_')
        save_path = os.path.join(save_dir, f"{title_prefix.replace(' ', '_')}_{safe_name}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")


def visualize_rpn_proposals(img_pil: Image.Image, proposals: list,
                             save_path: str, top_k: int = 20):
    """
    Draw RPN region proposals on the original image.

    Args:
        img_pil   : original PIL image
        proposals : list of [x1, y1, x2, y2] boxes (before NMS)
        save_path : where to save the output image
        top_k     : how many top proposals to visualize
    """
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    h, w = img_cv.shape[:2]

    # Draw top_k proposals
    for i, box in enumerate(proposals[:top_k]):
        x1, y1, x2, y2 = map(int, box[:4])
        # Clamp to image size
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        alpha = max(0.3, 1.0 - i * 0.04)  # Fade less confident proposals
        color = (0, int(255 * alpha), int(100 * (1 - alpha)))
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 1)
        cv2.putText(img_cv, str(i + 1), (x1 + 2, y1 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, img_cv)
    print(f"  RPN proposals saved: {save_path}")


def run_feature_visualization(model, image_path: str, device: torch.device):
    """Full pipeline: hooks → forward pass → save all visualizations."""

    img_tensor, img_pil = get_image_tensor(image_path, device)
    img_name = os.path.splitext(os.path.basename(image_path))[0]

    # ── Storage for hooked feature maps ──────────────────────────────────────
    backbone_features = {}   # Before RPN
    fpn_features      = {}   # After FPN (feeds into RPN)
    rpn_proposals_storage = []

    # ── Register forward hooks ────────────────────────────────────────────────

    def make_backbone_hook(name):
        def hook(module, inp, out):
            backbone_features[name] = out.detach().cpu()
        return hook

    def fpn_hook(module, inp, out):
        # FPN returns OrderedDict: {'0': tensor, '1': tensor, ...}
        for k, v in out.items():
            fpn_features[f"fpn_p{k}"] = v.detach().cpu()

    # Hook backbone layers (before RPN)
    hooks = []
    hooks.append(model.backbone.body.layer2.register_forward_hook(make_backbone_hook("backbone_layer2")))
    hooks.append(model.backbone.body.layer3.register_forward_hook(make_backbone_hook("backbone_layer3")))
    hooks.append(model.backbone.body.layer4.register_forward_hook(make_backbone_hook("backbone_layer4")))

    # Hook FPN output (what goes into RPN)
    hooks.append(model.backbone.fpn.register_forward_hook(fpn_hook))

    # Patch RPN to capture proposals
    original_rpn_forward = model.rpn.forward

    def patched_rpn_forward(images, features, targets=None):
        proposals, losses = original_rpn_forward(images, features, targets)
        if len(proposals) > 0:
            rpn_proposals_storage.extend(proposals[0].detach().cpu().tolist())
        return proposals, losses

    model.rpn.forward = patched_rpn_forward

    # ── Forward pass ──────────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        model(img_tensor)

    # ── Remove hooks ─────────────────────────────────────────────────────────
    for h in hooks:
        h.remove()
    model.rpn.forward = original_rpn_forward

    # ── Visualize BEFORE RPN (backbone layers) ───────────────────────────────
    print("\n[Viz] Backbone feature maps (BEFORE RPN):")
    visualize_feature_maps(
        backbone_features,
        title_prefix="Before_RPN",
        save_dir=os.path.join(CONFIG["output_dir"], img_name),
        n_channels=CONFIG["num_channels"]
    )

    # ── Visualize AFTER RPN (FPN outputs) ───────────────────────────────────
    print("\n[Viz] FPN feature maps (AFTER FPN / input to RPN):")
    visualize_feature_maps(
        fpn_features,
        title_prefix="After_FPN",
        save_dir=os.path.join(CONFIG["output_dir"], img_name),
        n_channels=CONFIG["num_channels"]
    )

    # ── Visualize RPN Proposals ───────────────────────────────────────────────
    if rpn_proposals_storage:
        print(f"\n[Viz] RPN generated {len(rpn_proposals_storage)} proposals. Visualizing top {CONFIG['top_k_proposals']}...")
        proposals_save = os.path.join(CONFIG["proposals_dir"], f"{img_name}_proposals.jpg")
        visualize_rpn_proposals(img_pil, rpn_proposals_storage,
                                proposals_save, CONFIG["top_k_proposals"])
    else:
        print("[Viz] No RPN proposals captured.")

    print(f"\n[Viz] All feature map visualizations saved to '{CONFIG['output_dir']}'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_path", type=str,
                        default="dataset/test/images",
                        help="Path to image OR folder of images.")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Viz] Using device: {device}")

    model = load_trained_model(CONFIG["checkpoint_path"], device=device)

    path = args.img_path
    if os.path.isdir(path):
        images = [os.path.join(path, f) for f in os.listdir(path)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:3]
        for img_path in images:
            print(f"\n[Viz] === Processing: {img_path} ===")
            run_feature_visualization(model, img_path, device)
    else:
        run_feature_visualization(model, path, device)


if __name__ == "__main__":
    main()
