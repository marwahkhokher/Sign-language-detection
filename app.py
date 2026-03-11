"""
app.py
------
Standalone FastAPI web application for Sign Language Detection
using Faster R-CNN ResNet-50 FPN.

Run:
    python app.py
Then open:
    http://127.0.0.1:8000
"""

from pathlib import Path
import base64
from io import BytesIO
from typing import List, Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from torchvision import transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pth"   # put best_model.pth in same folder as app.py
SCORE_THRESHOLD = 0.20

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASSES = [
    "__background__",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"
]
NUM_CLASSES = len(CLASSES)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────────────────────────
# App
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="ASL Sign Language Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int) -> torch.nn.Module:
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_model() -> torch.nn.Module | None:
    try:
        print("=" * 80)
        print("[App] Starting model load")
        print(f"[App] Device: {DEVICE}")
        print(f"[App] Model path: {MODEL_PATH}")
        print(f"[App] Exists: {MODEL_PATH.exists()}")

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

        model = build_model(NUM_CLASSES)
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()

        print("[App] ✅ Model loaded successfully.")
        print("=" * 80)
        return model

    except Exception as e:
        print("=" * 80)
        print(f"[App] ❌ MODEL LOAD ERROR: {e}")
        print("=" * 80)
        return None


model = load_model()

transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])


# ──────────────────────────────────────────────────────────────────────────────
# Prediction helpers
# ──────────────────────────────────────────────────────────────────────────────
def run_prediction(
    pil_img: Image.Image,
    score_thresh: float = SCORE_THRESHOLD
) -> Tuple[List[List[float]], List[str], List[float]]:
    global model

    if model is None:
        return [], [], []

    img_rgb = pil_img.convert("RGB")
    img_tensor = transform(img_rgb).to(DEVICE)

    with torch.no_grad():
        output = model([img_tensor])[0]

    boxes: List[List[float]] = []
    labels: List[str] = []
    scores: List[float] = []

    for box, lbl, score in zip(output["boxes"], output["labels"], output["scores"]):
        score_val = float(score.item())
        lbl_idx = int(lbl.item())

        if score_val < score_thresh:
            continue
        if lbl_idx < 0 or lbl_idx >= len(CLASSES):
            continue

        boxes.append(box.detach().cpu().tolist())
        labels.append(CLASSES[lbl_idx])
        scores.append(round(score_val, 3))

    return boxes, labels, scores


def draw_boxes_on_image(
    pil_img: Image.Image,
    boxes: List[List[float]],
    labels: List[str],
    scores: List[float]
) -> str:
    img_cv = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = map(int, box)

        # Bounding box
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 180), 2)

        # Label text
        text = f"{label}: {int(score * 100)}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)

        y_top = max(y1 - th - 10, 0)
        cv2.rectangle(img_cv, (x1, y_top), (x1 + tw + 8, y1), (0, 20, 10), -1)
        cv2.putText(
            img_cv,
            text,
            (x1 + 4, max(y1 - 6, th + 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 180),
            2
        )

    ok, buf = cv2.imencode(".jpg", img_cv)
    if not ok:
        return ""
    return base64.b64encode(buf).decode("utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# Frontend
# ──────────────────────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>SignSense — ASL Detector</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap" rel="stylesheet">
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --bg: #020c07;
  --bg2: #041409;
  --bg3: #071f10;
  --panel: #061209;
  --border: #0d3318;
  --border2: #164d26;
  --green: #00ff88;
  --green2: #00cc6a;
  --green3: #00ff8840;
  --green4: #00ff8815;
  --amber: #ffb800;
  --red: #ff3d5a;
  --text: #c8f0d8;
  --text-dim: #4a7a58;
  --text-mid: #7ab88a;
  --font-mono: 'Space Mono', monospace;
  --font-main: 'Syne', sans-serif;
}

html { scroll-behavior: smooth; }

body {
  font-family: var(--font-main);
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
  overflow-x: hidden;
  cursor: crosshair;
}

body::before {
  content: '';
  position: fixed; inset: 0; z-index: 999; pointer-events: none;
  background: repeating-linear-gradient(
    0deg,
    transparent,
    transparent 2px,
    rgba(0,255,136,0.015) 2px,
    rgba(0,255,136,0.015) 4px
  );
}

body::after {
  content: '';
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image:
    linear-gradient(rgba(0,255,136,0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0,255,136,0.04) 1px, transparent 1px);
  background-size: 40px 40px;
}

header {
  position: relative; z-index: 10;
  padding: 28px 36px 0;
  display: flex; align-items: flex-start; justify-content: space-between;
  flex-wrap: wrap; gap: 12px;
}

.brand {
  display: flex; flex-direction: column; gap: 4px;
}

.brand-logo {
  font-family: var(--font-main);
  font-weight: 800;
  font-size: 2.4rem;
  letter-spacing: -1px;
  color: var(--green);
  text-shadow: 0 0 30px rgba(0,255,136,0.5), 0 0 60px rgba(0,255,136,0.2);
  line-height: 1;
}

.brand-logo span { color: var(--text-dim); }

.brand-sub {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: var(--text-dim);
  letter-spacing: 3px;
  text-transform: uppercase;
}

.header-meta {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: var(--text-dim);
  text-align: right;
  line-height: 1.9;
}

.header-meta span {
  display: block;
}

.status-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 12px;
  border: 1px solid var(--border2);
  border-radius: 2px;
  font-family: var(--font-mono);
  font-size: 0.68rem;
  color: var(--green);
  background: var(--green4);
  margin-top: 4px;
}

.status-pill::before {
  content: '';
  width: 6px; height: 6px;
  border-radius: 50%;
  background: var(--green);
  box-shadow: 0 0 6px var(--green);
  animation: pulse 2s ease-in-out infinite;
}

@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.5; transform: scale(0.8); }
}

.section-label {
  font-family: var(--font-mono);
  font-size: 0.65rem;
  color: var(--text-dim);
  letter-spacing: 3px;
  text-transform: uppercase;
  margin-bottom: 12px;
  display: flex; align-items: center; gap: 10px;
}

.section-label::after {
  content: '';
  flex: 1;
  height: 1px;
  background: var(--border);
}

main {
  position: relative; z-index: 10;
  padding: 28px 36px;
  display: grid;
  grid-template-columns: 1fr 1fr;
  grid-template-rows: auto auto;
  gap: 20px;
  max-width: 1200px;
  margin: 0 auto;
}

.panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 2px;
  padding: 22px;
  position: relative;
  overflow: hidden;
  transition: border-color 0.3s;
}

.panel:hover {
  border-color: var(--border2);
}

.panel::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, transparent, var(--green), transparent);
  opacity: 0;
  transition: opacity 0.3s;
}

.panel:hover::before { opacity: 1; }

.panel::after {
  content: '';
  position: absolute;
  bottom: 0; right: 0;
  width: 18px; height: 18px;
  border-bottom: 1px solid var(--border2);
  border-right: 1px solid var(--border2);
}

.panel-tl {
  position: absolute;
  top: 0; left: 0;
  width: 18px; height: 18px;
  border-top: 1px solid var(--border2);
  border-left: 1px solid var(--border2);
}

.video-wrapper {
  position: relative;
  width: 100%;
  aspect-ratio: 4/3;
  background: #000d05;
  border: 1px solid var(--border);
  overflow: hidden;
}

video {
  width: 100%; height: 100%;
  object-fit: cover;
  display: block;
}

.video-overlay {
  position: absolute; inset: 0; pointer-events: none;
  background:
    linear-gradient(to bottom, rgba(0,255,136,0.06) 0%, transparent 30%),
    linear-gradient(to top, rgba(0,255,136,0.06) 0%, transparent 30%);
}

.video-corners {
  position: absolute; inset: 0; pointer-events: none;
}

.vc { position: absolute; width: 20px; height: 20px; }
.vc.tl { top: 8px; left: 8px; border-top: 2px solid var(--green); border-left: 2px solid var(--green); }
.vc.tr { top: 8px; right: 8px; border-top: 2px solid var(--green); border-right: 2px solid var(--green); }
.vc.bl { bottom: 8px; left: 8px; border-bottom: 2px solid var(--green); border-left: 2px solid var(--green); }
.vc.br { bottom: 8px; right: 8px; border-bottom: 2px solid var(--green); border-right: 2px solid var(--green); }

.scan-line {
  position: absolute; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, transparent, var(--green), transparent);
  opacity: 0;
  animation: scan 3s ease-in-out infinite;
}

@keyframes scan {
  0% { top: 0%; opacity: 0; }
  10% { opacity: 0.6; }
  90% { opacity: 0.6; }
  100% { top: 100%; opacity: 0; }
}

.video-idle {
  position: absolute; inset: 0;
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 10px;
  color: var(--text-dim);
  font-family: var(--font-mono);
  font-size: 0.72rem;
  letter-spacing: 2px;
}

.video-idle .icon { font-size: 2.5rem; opacity: 0.4; }

.drop-zone {
  width: 100%;
  aspect-ratio: 4/3;
  border: 1px dashed var(--border2);
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  gap: 10px;
  cursor: pointer;
  transition: all 0.25s;
  background: var(--green4);
  position: relative;
  overflow: hidden;
}

.drop-zone:hover {
  border-color: var(--green);
  background: var(--green3);
}

.drop-zone.has-image {
  border-color: var(--border);
}

.drop-zone img {
  position: absolute; inset: 0;
  width: 100%; height: 100%;
  object-fit: contain;
  background: #000d05;
}

.drop-zone-label {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: var(--text-dim);
  letter-spacing: 2px;
  text-align: center;
  pointer-events: none;
  z-index: 1;
}

.drop-zone-label .icon { font-size: 2.2rem; display: block; margin-bottom: 8px; opacity: 0.5; }
input[type=file] { display: none; }

.btn-row {
  display: flex; gap: 8px; margin-top: 14px; flex-wrap: wrap;
}

button {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 1.5px;
  text-transform: uppercase;
  padding: 10px 16px;
  border: 1px solid;
  border-radius: 2px;
  cursor: pointer;
  flex: 1;
  transition: all 0.2s;
  position: relative;
  overflow: hidden;
}

button::before {
  content: '';
  position: absolute; inset: 0;
  background: currentColor;
  opacity: 0;
  transition: opacity 0.2s;
}

button:hover::before { opacity: 0.08; }
button:active::before { opacity: 0.15; }

.btn-go {
  background: transparent;
  border-color: var(--green);
  color: var(--green);
  box-shadow: 0 0 12px rgba(0,255,136,0.15);
}

.btn-go:hover {
  box-shadow: 0 0 20px rgba(0,255,136,0.35);
}

.btn-auto {
  background: transparent;
  border-color: var(--amber);
  color: var(--amber);
}

.btn-auto.active {
  background: rgba(255,184,0,0.1);
  box-shadow: 0 0 16px rgba(255,184,0,0.2);
}

.btn-mute {
  background: transparent;
  border-color: var(--border2);
  color: var(--text-mid);
}

.btn-mute:hover { border-color: var(--text-mid); }

.btn-danger {
  background: transparent;
  border-color: var(--red);
  color: var(--red);
}

.det-readout {
  margin-top: 12px;
  padding: 10px 14px;
  background: #000d05;
  border: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--text-dim);
  min-height: 36px;
  display: flex; align-items: center; gap: 8px;
  transition: border-color 0.3s, color 0.3s;
}

.det-readout.active {
  border-color: var(--green);
  color: var(--green);
}

.det-readout .tag {
  padding: 2px 6px;
  border: 1px solid var(--border2);
  font-size: 0.65rem;
  letter-spacing: 2px;
  color: var(--text-dim);
  flex-shrink: 0;
}

.word-panel {
  grid-column: 1 / -1;
}

.word-display {
  background: #000d05;
  border: 1px solid var(--border);
  padding: 20px 28px;
  margin-bottom: 14px;
  position: relative;
  overflow: hidden;
  min-height: 80px;
  display: flex; align-items: center;
}

.word-display::before {
  content: 'OUTPUT';
  position: absolute;
  top: 8px; right: 12px;
  font-family: var(--font-mono);
  font-size: 0.6rem;
  letter-spacing: 3px;
  color: var(--text-dim);
  opacity: 0.5;
}

.word-text {
  font-family: var(--font-mono);
  font-size: 2.6rem;
  font-weight: 700;
  letter-spacing: 10px;
  color: var(--green);
  text-shadow: 0 0 20px rgba(0,255,136,0.4);
  word-break: break-all;
  line-height: 1.1;
  transition: text-shadow 0.3s;
}

.word-text.empty { color: var(--text-dim); opacity: 0.3; text-shadow: none; }

.word-text .cursor {
  display: inline-block;
  width: 3px; height: 0.85em;
  background: var(--green);
  margin-left: 4px;
  vertical-align: text-bottom;
  animation: blink 1s step-end infinite;
}

@keyframes blink {
  0%, 100% { opacity: 1; }
  50% { opacity: 0; }
}

.detected-big {
  position: fixed;
  top: 50%; left: 50%;
  transform: translate(-50%, -50%) scale(0);
  font-family: var(--font-mono);
  font-size: 20vw;
  font-weight: 700;
  color: var(--green);
  opacity: 0;
  pointer-events: none;
  z-index: 500;
  text-shadow: 0 0 80px rgba(0,255,136,0.6);
  transition: none;
}

.detected-big.flash {
  animation: bigFlash 0.6s ease-out forwards;
}

@keyframes bigFlash {
  0% { transform: translate(-50%,-50%) scale(0.4); opacity: 0.9; }
  60% { transform: translate(-50%,-50%) scale(1.1); opacity: 0.7; }
  100% { transform: translate(-50%,-50%) scale(1.4); opacity: 0; }
}

.conf-bar-wrap {
  margin-top: 10px;
  display: flex; flex-direction: column; gap: 4px;
}

.conf-row {
  display: flex; align-items: center; gap: 8px;
  font-family: var(--font-mono); font-size: 0.65rem;
}

.conf-label { width: 18px; color: var(--green); font-weight: 700; text-align: center; }

.conf-bar {
  flex: 1; height: 4px;
  background: var(--border);
  position: relative; overflow: hidden;
}

.conf-fill {
  position: absolute; left: 0; top: 0; bottom: 0;
  background: linear-gradient(90deg, var(--green2), var(--green));
  box-shadow: 0 0 6px var(--green);
  transition: width 0.4s ease;
}

.conf-pct {
  width: 36px; text-align: right;
  color: var(--text-dim);
}

footer {
  position: relative; z-index: 10;
  padding: 0 36px 24px;
  font-family: var(--font-mono);
  font-size: 0.62rem;
  color: var(--text-dim);
  display: flex; gap: 24px; flex-wrap: wrap;
  max-width: 1200px; margin: 0 auto;
}

footer span::before { content: '//  '; opacity: 0.4; }
</style>
</head>
<body>

<div class="detected-big" id="detectedBig"></div>

<header>
  <div class="brand">
    <div class="brand-logo">Sign<span>Sense</span></div>
    <div class="brand-sub">ASL detection system &nbsp;·&nbsp; Faster R-CNN</div>
    <div class="status-pill" id="modelStatus">MODEL LOADING...</div>
  </div>
  <div class="header-meta">
    <span>SIGN LANGUAGE PROJECT</span>
    <span>FASTAPI + PYTORCH</span>
    <span id="clock">--:--:--</span>
  </div>
</header>

<main>
  <div class="panel" id="camPanel">
    <div class="panel-tl"></div>
    <div class="section-label">01 &nbsp;— LIVE INPUT</div>

    <div class="video-wrapper" id="videoWrapper">
      <div class="video-idle" id="videoIdle">
        <span class="icon">◈</span>
        <span>CAMERA OFFLINE</span>
        <span style="font-size:0.6rem; opacity:0.5">PRESS INITIALISE</span>
      </div>
      <video id="video" autoplay muted playsinline style="display:none"></video>
      <div class="video-overlay"></div>
      <div class="video-corners">
        <div class="vc tl"></div><div class="vc tr"></div>
        <div class="vc bl"></div><div class="vc br"></div>
        <div class="scan-line"></div>
      </div>
    </div>

    <canvas id="canvas" style="display:none" width="640" height="480"></canvas>

    <div class="btn-row">
      <button class="btn-go" onclick="startCamera()">⬡ INITIALISE</button>
      <button class="btn-mute" onclick="captureFrame()">⊕ DETECT</button>
      <button class="btn-auto" id="autoBtn" onclick="toggleAuto()">◎ AUTO</button>
    </div>

    <div class="det-readout" id="camReadout">
      <span class="tag">CAMERA</span>
      <span id="camDetText">AWAITING SIGNAL...</span>
    </div>

    <div class="conf-bar-wrap" id="camConfBars"></div>
  </div>

  <div class="panel" id="upPanel">
    <div class="panel-tl"></div>
    <div class="section-label">02 &nbsp;— FILE INPUT</div>

    <div class="drop-zone" id="dropZone"
         onclick="document.getElementById('fileInput').click()"
         ondragover="onDragOver(event)"
         ondrop="onDrop(event)">
      <div class="drop-zone-label">
        <span class="icon">⊞</span>
        DRAG & DROP OR CLICK TO SELECT<br>
        <span style="font-size:0.6rem; opacity:0.6; letter-spacing:1px">JPG · PNG · JPEG</span>
      </div>
      <img id="outputImg" src="" alt="" style="display:none"/>
    </div>
    <input type="file" id="fileInput" accept="image/*" onchange="uploadImage(event)"/>

    <div class="btn-row">
      <button class="btn-go" onclick="document.getElementById('fileInput').click()">⊞ SELECT FILE</button>
      <button class="btn-mute" id="rerunBtn" onclick="rerunUpload()" disabled>↺ RE-RUN</button>
    </div>

    <div class="det-readout" id="upReadout">
      <span class="tag">FILE</span>
      <span id="upDetText">NO FILE LOADED...</span>
    </div>

    <div class="conf-bar-wrap" id="upConfBars"></div>
  </div>

  <div class="panel word-panel">
    <div class="panel-tl"></div>
    <div class="section-label">03 &nbsp;— WORD BUILDER</div>

    <div class="word-display">
      <div class="word-text empty" id="wordText">
        <span id="wordContent">_</span>
        <span class="cursor"></span>
      </div>
    </div>

    <div class="btn-row">
      <button class="btn-go" onclick="addLetter()">⊕ ADD LETTER</button>
      <button class="btn-mute" onclick="addSpace()">⎵ SPACE</button>
      <button class="btn-mute" onclick="backspace()">⌫ BACK</button>
      <button class="btn-danger" onclick="clearWord()">✕ CLEAR</button>
    </div>

    <div style="margin-top:10px; font-family:var(--font-mono); font-size:0.65rem;
                color:var(--text-dim); letter-spacing:1px; text-align:center;">
      DETECTED: <span id="lastLetterDisplay" style="color:var(--green); font-weight:700;">—</span>
      &nbsp;&nbsp;|&nbsp;&nbsp;
      LENGTH: <span id="wordLength" style="color:var(--amber);">0</span>
    </div>
  </div>
</main>

<footer>
  <span>Faster R-CNN + ResNet-50 FPN</span>
  <span>27 classes including background</span>
  <span>PyTorch + FastAPI</span>
  <span>Custom sign language detector</span>
</footer>

<script>
'use strict';

let lastLetter = '';
let autoInterval = null;
let autoOn = false;
let lastUploadFile = null;

function updateClock() {
  document.getElementById('clock').textContent =
    new Date().toLocaleTimeString('en-GB', {hour12: false});
}
setInterval(updateClock, 1000);
updateClock();

(async () => {
  try {
    const r = await fetch('/status');
    const d = await r.json();
    const el = document.getElementById('modelStatus');
    if (d.model_loaded) {
      el.textContent = 'MODEL READY  ·  ' + d.device.toUpperCase();
    } else {
      el.textContent = 'MODEL NOT LOADED';
      el.style.borderColor = 'var(--red)';
      el.style.color = 'var(--red)';
    }
  } catch(e) {}
})();

function startCamera() {
  navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
    .then(stream => {
      const video = document.getElementById('video');
      video.srcObject = stream;
      video.style.display = 'block';
      document.getElementById('videoIdle').style.display = 'none';
    })
    .catch(() => {
      showReadout('camReadout', 'camDetText', '⚠ CAMERA ACCESS DENIED', false);
    });
}

async function captureFrame() {
  const video = document.getElementById('video');
  const canvas = document.getElementById('canvas');

  if (!video.srcObject) {
    showReadout('camReadout', 'camDetText', '⚠ INITIALISE CAMERA FIRST', false);
    return;
  }

  canvas.getContext('2d').drawImage(video, 0, 0, 640, 480);
  const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.9));

  const form = new FormData();
  form.append('file', blob, 'frame.jpg');

  try {
    const resp = await fetch('/predict', { method: 'POST', body: form });
    const data = await resp.json();
    handleResult(data, 'camReadout', 'camDetText', 'camConfBars');
  } catch(_) {
    showReadout('camReadout', 'camDetText', '⚠ PREDICTION FAILED', false);
  }
}

function toggleAuto() {
  autoOn = !autoOn;
  const btn = document.getElementById('autoBtn');
  btn.classList.toggle('active', autoOn);
  btn.textContent = autoOn ? '◉ AUTO ON' : '◎ AUTO';

  if (autoOn) {
    autoInterval = setInterval(captureFrame, 1500);
  } else {
    clearInterval(autoInterval);
  }
}

function onDragOver(e) {
  e.preventDefault();
}

function onDrop(e) {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file) processFile(file);
}

function uploadImage(event) {
  const file = event.target.files[0];
  if (file) processFile(file);
}

async function processFile(file) {
  lastUploadFile = file;
  document.getElementById('rerunBtn').disabled = false;

  const reader = new FileReader();
  reader.onload = e => {
    const img = document.getElementById('outputImg');
    img.src = e.target.result;
    img.style.display = 'block';
    document.querySelector('.drop-zone-label').style.display = 'none';
    document.getElementById('dropZone').classList.add('has-image');
  };
  reader.readAsDataURL(file);

  const form = new FormData();
  form.append('file', file);
  showReadout('upReadout', 'upDetText', 'PROCESSING...', false);

  try {
    const resp = await fetch('/predict', { method: 'POST', body: form });
    const data = await resp.json();

    if (data.image) {
      document.getElementById('outputImg').src = 'data:image/jpeg;base64,' + data.image;
    }

    handleResult(data, 'upReadout', 'upDetText', 'upConfBars');
  } catch(_) {
    showReadout('upReadout', 'upDetText', '⚠ ERROR', false);
  }
}

async function rerunUpload() {
  if (lastUploadFile) processFile(lastUploadFile);
}

function handleResult(data, readoutId, textId, barsId) {
  if (data.detections && data.detections.length > 0) {
    lastLetter = data.detections[0].label;
    document.getElementById('lastLetterDisplay').textContent = lastLetter;

    const detStr = data.detections
      .map(d => `${d.label}:${Math.round(d.score * 100)}%`)
      .join('   ');

    showReadout(readoutId, textId, detStr, true);
    renderConfBars(barsId, data.detections.slice(0, 4));
    triggerFlash(lastLetter);
  } else {
    showReadout(readoutId, textId, 'NO SIGN DETECTED', false);
    document.getElementById(barsId).innerHTML = '';
    lastLetter = '';
    document.getElementById('lastLetterDisplay').textContent = '—';
  }
}

function showReadout(readoutId, textId, text, active) {
  const r = document.getElementById(readoutId);
  const t = document.getElementById(textId);
  t.textContent = text;
  r.classList.toggle('active', active);
}

function renderConfBars(containerId, dets) {
  const c = document.getElementById(containerId);
  c.innerHTML = dets.map(d => `
    <div class="conf-row">
      <span class="conf-label">${d.label}</span>
      <div class="conf-bar"><div class="conf-fill" style="width:${Math.round(d.score*100)}%"></div></div>
      <span class="conf-pct">${Math.round(d.score*100)}%</span>
    </div>`).join('');
}

function triggerFlash(letter) {
  const el = document.getElementById('detectedBig');
  el.textContent = letter;
  el.classList.remove('flash');
  void el.offsetWidth;
  el.classList.add('flash');
}

function updateWordDisplay() {
  const content = document.getElementById('wordContent').textContent;
  const wt = document.getElementById('wordText');
  const empty = content === '_' || content === '';
  wt.classList.toggle('empty', empty);
  document.getElementById('wordLength').textContent =
    empty ? 0 : content.replace(/_/g,'').replace(/ /g,'').length;
}

function addLetter() {
  if (!lastLetter) {
    showReadout('camReadout', 'camDetText', '⚠ DETECT A SIGN FIRST', false);
    return;
  }

  const wc = document.getElementById('wordContent');
  if (wc.textContent === '_') wc.textContent = '';
  wc.textContent += lastLetter;
  updateWordDisplay();
}

function addSpace() {
  const wc = document.getElementById('wordContent');
  if (wc.textContent && wc.textContent !== '_') {
    wc.textContent += ' ';
    updateWordDisplay();
  }
}

function clearWord() {
  document.getElementById('wordContent').textContent = '_';
  lastLetter = '';
  document.getElementById('lastLetterDisplay').textContent = '—';
  updateWordDisplay();
}

function backspace() {
  const wc = document.getElementById('wordContent');
  if (wc.textContent.length > 1) {
    wc.textContent = wc.textContent.slice(0, -1);
  } else {
    wc.textContent = '_';
  }
  updateWordDisplay();
}

updateWordDisplay();
</script>
</body>
</html>
"""


# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def homepage():
    return HTML


@app.get("/status")
async def status():
    return {
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "checkpoint": str(MODEL_PATH),
        "checkpoint_exists": MODEL_PATH.exists(),
        "score_threshold": SCORE_THRESHOLD,
        "num_classes": NUM_CLASSES,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        if model is None:
            return JSONResponse({
                "error": "Model not loaded",
                "detections": [],
                "image": "",
                "top_letter": ""
            })

        contents = await file.read()
        pil_img = Image.open(BytesIO(contents)).convert("RGB")

        boxes, labels, scores = run_prediction(pil_img, SCORE_THRESHOLD)
        img_b64 = draw_boxes_on_image(pil_img, boxes, labels, scores)

        detections: List[Dict] = [
            {
                "label": lbl,
                "score": round(scr, 3),
                "box": [int(round(x)) for x in box]
            }
            for lbl, scr, box in zip(labels, scores, boxes)
        ]

        return JSONResponse({
            "detections": detections,
            "top_letter": labels[0] if labels else "",
            "image": img_b64,
            "error": ""
        })

    except Exception as e:
        return JSONResponse({
            "error": str(e),
            "detections": [],
            "image": "",
            "top_letter": ""
        })


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)