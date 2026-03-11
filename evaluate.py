"""
evaluate.py
-----------
Evaluate the trained Faster R-CNN model using object detection metrics:
  - mAP@0.5 (mean Average Precision at IoU threshold 0.5)
  - Per-class Average Precision
  - Precision and Recall
  - IoU distribution

Usage:
    python evaluate.py
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from dataset import SignLanguageDataset, collate_fn, CLASSES, NUM_CLASSES
from transforms import get_val_transform
from model import load_trained_model


CONFIG = {
    "test_img_dir":    "dataset/test/images",
    "test_ann_dir":    "dataset/test/annotations",
    "checkpoint_path": "outputs/checkpoints/best_model.pth",
    "score_threshold": 0.5,
    "iou_threshold":   0.5,
    "batch_size":      2,
    "output_dir":      "outputs",
}


def compute_iou_per_prediction(pred_boxes, gt_boxes):
    """Compute max IoU for each predicted box against all ground truth boxes."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros(len(pred_boxes))
    iou_matrix = box_iou(pred_boxes, gt_boxes)  # [N_pred, N_gt]
    max_ious, _ = iou_matrix.max(dim=1)
    return max_ious.numpy()


def evaluate_model(model, data_loader, device, score_thresh=0.5, iou_thresh=0.5):
    """
    Compute mAP@0.5, precision, recall for each class.

    Strategy:
        For each class, collect all predictions and ground truths across the dataset.
        Sort predictions by confidence score (descending).
        Compute precision-recall curve and AP using the area under the curve.
    """
    model.eval()

    # Accumulate per-class predictions and ground truths
    # class_preds[c] = list of (score, is_tp)
    class_preds = {c: [] for c in range(1, NUM_CLASSES)}
    class_gt_count = {c: 0 for c in range(1, NUM_CLASSES)}

    all_ious = []

    print("[Eval] Running inference on test set...")

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(data_loader):
            images = [img.to(device) for img in images]
            outputs = model(images)

            for output, target in zip(outputs, targets):
                pred_boxes  = output['boxes'].cpu()
                pred_scores = output['scores'].cpu()
                pred_labels = output['labels'].cpu()
                gt_boxes    = target['boxes']
                gt_labels   = target['labels']

                # Count ground truth objects per class
                for lbl in gt_labels:
                    lbl = lbl.item()
                    if lbl in class_gt_count:
                        class_gt_count[lbl] += 1

                # Filter predictions by score threshold
                keep = pred_scores >= score_thresh
                pred_boxes  = pred_boxes[keep]
                pred_scores = pred_scores[keep]
                pred_labels = pred_labels[keep]

                if len(pred_boxes) == 0:
                    continue

                # Track which GT boxes are already matched
                matched_gt = set()

                # Sort predictions by score (descending) for greedy matching
                score_order = torch.argsort(pred_scores, descending=True)

                for i in score_order:
                    p_box  = pred_boxes[i].unsqueeze(0)
                    p_lbl  = pred_labels[i].item()
                    p_scr  = pred_scores[i].item()

                    if p_lbl not in class_preds:
                        continue

                    is_tp = False

                    # Find matching GT of same class
                    same_cls_mask = (gt_labels == p_lbl).nonzero(as_tuple=True)[0]
                    if len(same_cls_mask) > 0:
                        gt_boxes_cls = gt_boxes[same_cls_mask]
                        ious = box_iou(p_box, gt_boxes_cls)[0]
                        best_iou_val, best_iou_idx = ious.max(0)

                        actual_gt_idx = same_cls_mask[best_iou_idx.item()].item()
                        iou_val = best_iou_val.item()
                        all_ious.append(iou_val)

                        if iou_val >= iou_thresh and actual_gt_idx not in matched_gt:
                            is_tp = True
                            matched_gt.add(actual_gt_idx)

                    class_preds[p_lbl].append((p_scr, is_tp))

            if batch_idx % 10 == 0:
                print(f"  Processed {batch_idx * data_loader.batch_size} images...")

    # ── Compute AP per class ─────────────────────────────────────────────────
    aps = {}
    results_text = []

    for cls_idx in range(1, NUM_CLASSES):
        cls_name  = CLASSES[cls_idx]
        gt_count  = class_gt_count[cls_idx]
        preds     = class_preds[cls_idx]

        if gt_count == 0 or len(preds) == 0:
            aps[cls_idx] = 0.0
            continue

        # Sort by score descending
        preds.sort(key=lambda x: x[0], reverse=True)
        scores = [p[0] for p in preds]
        tps    = [p[1] for p in preds]

        # Cumulative TP and FP
        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum([not t for t in tps])

        precision = cum_tp / (cum_tp + cum_fp + 1e-9)
        recall    = cum_tp / (gt_count + 1e-9)

        # AP = area under precision-recall curve (trapezoidal)
        ap = float(np.trapz(precision, recall)) if len(recall) > 1 else 0.0
        aps[cls_idx] = ap

        final_p = precision[-1] if len(precision) > 0 else 0
        final_r = recall[-1]    if len(recall) > 0    else 0
        results_text.append(
            f"  {cls_name:<4}  AP: {ap:.4f}  Prec: {final_p:.4f}  Rec: {final_r:.4f}  GT: {gt_count}"
        )

    mAP = np.mean(list(aps.values()))
    mean_iou = np.mean(all_ious) if all_ious else 0.0

    return mAP, aps, mean_iou, results_text


def plot_ap_bars(aps, save_path):
    """Bar chart of per-class Average Precision."""
    cls_names = [CLASSES[i] for i in sorted(aps.keys())]
    ap_vals   = [aps[i]     for i in sorted(aps.keys())]

    plt.figure(figsize=(18, 5))
    bars = plt.bar(cls_names, ap_vals, color='steelblue', edgecolor='black', linewidth=0.5)
    plt.title("Per-Class Average Precision @ IoU=0.5", fontsize=14)
    plt.xlabel("ASL Letter")
    plt.ylabel("AP")
    plt.ylim(0, 1.05)
    plt.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, ap_vals):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.2f}", ha='center', fontsize=6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Eval] AP bar chart saved to '{save_path}'")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Eval] Using device: {device}")

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # ── Dataset ───────────────────────────────────────────────────────────────
    test_dataset = SignLanguageDataset(
        CONFIG["test_img_dir"],
        CONFIG["test_ann_dir"],
        transforms=get_val_transform()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = load_trained_model(CONFIG["checkpoint_path"], device=device)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    mAP, aps, mean_iou, results_text = evaluate_model(
        model, test_loader, device,
        score_thresh=CONFIG["score_threshold"],
        iou_thresh=CONFIG["iou_threshold"]
    )

    # ── Print Results ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"  mAP @ IoU=0.5 : {mAP:.4f}  ({mAP*100:.2f}%)")
    print(f"  Mean IoU      : {mean_iou:.4f}")
    print("-"*60)
    print("  Class  |  AP    |  Precision |  Recall  |  GT Count")
    print("-"*60)
    for line in results_text:
        print(line)
    print("="*60)

    # ── Save results to text file ─────────────────────────────────────────────
    result_path = os.path.join(CONFIG["output_dir"], "evaluation_results.txt")
    with open(result_path, "w") as f:
        f.write(f"mAP@0.5: {mAP:.4f}\n")
        f.write(f"Mean IoU: {mean_iou:.4f}\n\n")
        for line in results_text:
            f.write(line + "\n")
    print(f"\n[Eval] Results saved to '{result_path}'")

    # ── Save AP bar chart ─────────────────────────────────────────────────────
    plot_ap_bars(aps, os.path.join(CONFIG["output_dir"], "ap_per_class.png"))


if __name__ == "__main__":
    main()
