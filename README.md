<<<<<<< HEAD
<<<<<<< HEAD
# Sign Language Detection — Faster R-CNN (PyTorch)

A complete object detection system for ASL English alphabet recognition using Faster R-CNN with ResNet-50 FPN backbone.

## Project Structure

```
sign_language_project/
├── dataset/
│   ├── train/{images/, annotations/}
│   ├── valid/{images/, annotations/}
│   └── test/{images/, annotations/}
├── custom_annotated/{images/, annotations/}  ← 3 self-annotated images
├── outputs/
│   ├── checkpoints/   ← saved model weights
│   ├── predictions/   ← inference output images
│   ├── feature_maps/  ← backbone visualizations
│   └── proposals/     ← RPN proposal visualizations
├── dataset.py          ← Custom PyTorch Dataset
├── transforms.py       ← Image preprocessing
├── model.py            ← Faster R-CNN model
├── train.py            ← Training pipeline
├── evaluate.py         ← mAP evaluation
├── inference.py        ← Run predictions on images
├── visualize_features.py ← Feature map + RPN visualization
├── utils.py            ← Shared utilities
├── app.py              ← FastAPI web application
├── sign_language_detection.ipynb
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Dataset

Main dataset: ASL Alphabet from Roboflow (Pascal VOC XML format)
Custom annotated: 3 images annotated manually using LabelImg

Place dataset in `dataset/` folder maintaining the train/valid/test split.

## Training

```bash
python train.py
```

## Evaluation

```bash
python evaluate.py
```

## Inference

```bash
python inference.py
# or on a single image:
python inference.py --img_path path/to/image.jpg
```

## Feature Map Visualization

```bash
python visualize_features.py --img_path dataset/test/images/sample.jpg
```

## FastAPI App

```bash
python app.py
# Open browser: http://localhost:8000
```

## Model Architecture

- Backbone: ResNet-50 + FPN (pretrained on ImageNet/COCO)
- RPN: Region Proposal Network
- Head: FastRCNNPredictor (27 classes: background + 26 ASL letters)

## Annotation

Annotation is the most critical step in any detection pipeline.
Quality bounding box labels directly determine model performance.
Tool used: **LabelImg** (Pascal VOC XML format)
At least 3 images were manually annotated to demonstrate the process.
=======
# Sign-language-detection
>>>>>>> e6b1a94da2db17a224029968d7487b4601725d28
=======
# Sign Language Detection Project

This project implements a custom Sign Language Detection system for English alphabet signs using Faster R-CNN in PyTorch.

## Contents

- Custom annotated dataset
- PyTorch Faster R-CNN training pipeline
- Evaluation and inference scripts
- FastAPI web app for live detection
- Project notebook and report

## Files

- `app.py` — FastAPI application
- `train.py` — training script
- `evaluate.py` — evaluation script
- `inference.py` — inference script
- `model.py` — model definition
- `dataset.py` — dataset class
- `requirements.txt` — dependencies
- `2023304_notebook.ipynb` — full notebook
- `ASL_Detection_Report_Marwah_2023304.pdf` — report

## Notes

The trained checkpoint `best_model.pth` may be kept outside GitHub if file size exceeds GitHub limits.
>>>>>>> 79674f6149e514d5c6c147be58c012c078911ede
