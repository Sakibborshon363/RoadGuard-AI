# RoadGuard AI — Smart Road Damage Reporting System

A full-stack Deep Learning (**CNN + ANN**) web application for automated road surface damage classification (**Pothole**, **Crack**, **Normal**), geospatial incident mapping, and municipal complaint status tracking.

---

## Key Features

- **Deep Learning Classification (CNN + ANN):**
  - `TransferCNN_ANN`: MobileNetV3-Small CNN feature extractor + multi-layer Artificial Neural Network (ANN) dense classifier head (`Linear -> BatchNorm -> ReLU -> Dropout -> Linear`).
  - `RoadDamageCNN_ANN`: Custom 4-block Convolutional Neural Network + 3-layer ANN head.
  - `RoadDamageMLP_ANN`: Pure Multi-Layer Perceptron ANN baseline for academic comparison.
  - Exported to **ONNX Runtime** (`ml/artifacts/road_damage_cnn_ann.onnx`) for fast, low-memory CPU inference (~70 MB RAM).
- **Lightweight Dataset Pipeline (~194 MB):**
  - Built for [`lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes`](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes) (also supports **RDD2022** XML/YOLO single-country subsets).
- **Interactive Web Portal & Map:**
  - Drag-and-drop photo upload with **instant AI prediction & probability breakdown** before submission.
  - **Leaflet.js** interactive map with click-to-pin coordinates, GPS detection, and color-coded damage pins.
  - **Complaint Status Tracking & Audit Timeline** (`Submitted -> Under Review -> Scheduled -> In Progress -> Resolved`) plus an Engineer Management Panel.
- **Database Persistence:**
  - SQLAlchemy ORM supporting **SQLite** locally and **PostgreSQL** (`DATABASE_URL`) in cloud production.

---

## Project Structure (Topicwise)

```text
RoadGuard-AI/
├── ml/                         # Deep Learning (CNN + ANN) & Dataset Pipeline
│   ├── dataset_loader.py       # Kaggle 194MB & RDD2022 parser -> Normal/Crack/Pothole
│   ├── model.py                # RoadDamageCNN_ANN, TransferCNN_ANN, RoadDamageMLP_ANN
│   ├── train.py                # Training, validation, metrics & ONNX export
│   ├── evaluate.py             # CLI prediction on single images
│   └── artifacts/              # Saved ONNX/PT weights & model_metrics.json
├── backend/                    # FastAPI REST API & SQLAlchemy Database
│   ├── main.py                 # API routes, static serving & demo seeding
│   ├── predictor.py            # ONNX Runtime inference + severity estimation
│   ├── models.py               # DamageReport & ReportStatusHistory tables
│   └── schemas.py              # Pydantic request/response schemas
├── frontend/                   # Responsive SPA + Leaflet Interactive Map
│   ├── index.html
│   ├── css/styles.css
│   └── js/app.js
├── tests/                      # Automated Pytest API & Model tests
├── Dockerfile
├── render.yaml                 # Render one-click Blueprint
├── requirements.txt            # Lightweight production runtime
└── requirements-ml.txt         # Full PyTorch training dependencies
```

---

## Quick Start (Local)

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements-ml.txt
```

### 2. Train the CNN + ANN Model on the 194 MB Kaggle Dataset
```bash
python -m ml.train --source kaggle --arch transfer_cnn_ann --epochs 12
```
*(Or if you already downloaded & extracted the dataset manually to `ml/data/raw`:)*
```bash
python -m ml.train --source path --raw-dir ml/data/raw --arch transfer_cnn_ann --epochs 12
```

### 3. Run the Web Application
```bash
uvicorn backend.main:app --reload --port 8000
```
Open: `http://127.0.0.1:8000`

### 4. Run Automated Tests
```bash
pytest -v
```

---

## Deploy on Render

1. Push this repository to GitHub (`Sakibborshon363/RoadGuard-AI`).
2. In [Render Dashboard](https://dashboard.render.com), click **New + -> Blueprint** (or **Web Service**), connect your GitHub repo, and Render will automatically read `render.yaml`!
3. Health check endpoint: `/api/health`
