"""
inference.py
------------
Run inference on test images using the trained Faster R-CNN model.
Saves output images with bounding boxes, predicted labels, and confidence scores.

Usage:
    python inference.py
    python inference.py --img_path path/to/image.jpg
"""

import os
import cv2
import torch
import argparse
import numpy as np
from PIL import Image
import torchvision.transforms as T

from dataset import CLASSES
from model import load_trained_model

CONFIG = {
    "test_img_dir":    "dataset/test/images",
    "checkpoint_path": "outputs/checkpoints/best_model.pth",
    "output_dir":      "outputs/predictions",
    "score_threshold": 0.5,
    "max_images":      20,   # Max test images to run inference on
}

# Color palette for different classes (BGR for OpenCV)
np.random.seed(42)
COLORS = {cls: tuple(np.random.randint(50, 255, 3).tolist()) for cls in CLASSES}


def predict(model, image_path: str, device: torch.device, score_thresh: float = 0.5):
    """
    Run inference on a single image.

    Returns:
        boxes  : list of [x1,y1,x2,y2]
        labels : list of str class names
        scores : list of float confidence values
    """
    img_pil = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        output = model(img_tensor)[0]

    boxes, labels, scores = [], [], []
    for box, lbl, score in zip(output['boxes'], output['labels'], output['scores']):
        if score.item() < score_thresh:
            continue
        boxes.append(box.cpu().tolist())
        labels.append(CLASSES[lbl.item()])
        scores.append(score.item())

    return boxes, labels, scores


def draw_predictions(image_path: str, boxes, labels, scores, save_path: str):
    """
    Draw bounding boxes and labels on image and save.
    Mimics the style shown in the sample output image.
    """
    img = cv2.imread(image_path)
    if img is None:
        img_pil = Image.open(image_path).convert("RGB")
        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = map(int, box)
        color = COLORS.get(label, (0, 255, 0))

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Prepare label text
        text = f"{label}: {score*100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

        # Draw label background (black box above bbox)
        label_y = max(y1 - 5, th + 5)
        cv2.rectangle(img, (x1, label_y - th - baseline - 2),
                      (x1 + tw, label_y + baseline - 2), (0, 0, 0), -1)

        # Draw label text (white)
        cv2.putText(img, text, (x1, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imwrite(save_path, img)
    return img


def run_on_folder(model, img_dir: str, output_dir: str, device, score_thresh: float, max_imgs: int):
    """Run inference on all images in a folder."""
    os.makedirs(output_dir, exist_ok=True)

    img_files = [f for f in os.listdir(img_dir)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:max_imgs]

    print(f"[Inference] Processing {len(img_files)} images from '{img_dir}'")

    for img_file in img_files:
        img_path  = os.path.join(img_dir, img_file)
        save_path = os.path.join(output_dir, f"pred_{img_file}")

        try:
            boxes, labels, scores = predict(model, img_path, device, score_thresh)
            draw_predictions(img_path, boxes, labels, scores, save_path)
            det_str = ", ".join([f"{l}({s:.2f})" for l, s in zip(labels, scores)])
            print(f"  ✓ {img_file} → [{det_str}]")
        except Exception as e:
            print(f"  ✗ {img_file} → Error: {e}")

    print(f"[Inference] Results saved to '{output_dir}'")


def main():
    parser = argparse.ArgumentParser(description="Sign Language Inference")
    parser.add_argument("--img_path", type=str, default=None,
                        help="Path to a single image. If None, runs on test folder.")
    parser.add_argument("--threshold", type=float, default=CONFIG["score_threshold"])
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Inference] Using device: {device}")

    model = load_trained_model(CONFIG["checkpoint_path"], device=device)

    if args.img_path:
        boxes, labels, scores = predict(model, args.img_path, device, args.threshold)
        save_path = os.path.join(CONFIG["output_dir"], "single_prediction.jpg")
        os.makedirs(CONFIG["output_dir"], exist_ok=True)
        draw_predictions(args.img_path, boxes, labels, scores, save_path)
        print(f"[Inference] Saved to '{save_path}'")
        for lbl, scr, box in zip(labels, scores, boxes):
            print(f"  {lbl}: {scr*100:.1f}%  box={[round(x) for x in box]}")
    else:
        run_on_folder(
            model,
            CONFIG["test_img_dir"],
            CONFIG["output_dir"],
            device,
            args.threshold,
            CONFIG["max_images"]
        )


if __name__ == "__main__":
    main()
