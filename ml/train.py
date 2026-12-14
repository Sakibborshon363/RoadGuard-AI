"""Training pipeline for RoadGuard-AI Deep Learning (CNN + ANN) classifier.

Usage examples:
  # 1) Download & train on the 194 MB Kaggle dataset:
  python -m ml.train --source kaggle --arch transfer_cnn_ann --epochs 15

  # 2) Train on a local extracted dataset folder (Kaggle or RDD2022):
  python -m ml.train --source path --raw-dir ml/data/raw --arch cnn_ann --epochs 20

  # 3) Fast offline smoke/bootstrap training on synthetic asphalt dataset:
  python -m ml.train --source synthetic --arch cnn_ann --epochs 12
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml import CLASS_NAMES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from ml.dataset_loader import (
    download_kaggle_road_damage,
    generate_synthetic_road_dataset,
    prepare_classification_dataset,
)
from ml.model import build_model


class RoadPatchDataset(Dataset):
    """PyTorch Dataset for classified road surface patches."""

    def __init__(self, samples: List[Tuple[Path, int]], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def collect_samples(processed_dir: Path, seed: int = 42) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """Split prepared class folders into 70% train, 15% val, 15% test."""
    rng = random.Random(seed)
    train_s, val_s, test_s = [], [], []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = processed_dir / cls_name
        files = sorted(p for p in cls_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        rng.shuffle(files)
        n = len(files)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        train_s.extend((p, cls_idx) for p in files[:n_train])
        val_s.extend((p, cls_idx) for p in files[n_train : n_train + n_val])
        test_s.extend((p, cls_idx) for p in files[n_train + n_val :])
    rng.shuffle(train_s)
    return train_s, val_s, test_s


def export_to_onnx(model: nn.Module, onnx_path: Path) -> None:
    """Export trained PyTorch model to ONNX for fast, low-memory production inference."""
    model.eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    export_kwargs = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    }
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, List[int], List[int]]:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).cpu().tolist()
            preds.extend(pred)
            targets.extend(y.tolist())
    acc = float(accuracy_score(targets, preds)) if targets else 0.0
    return acc, targets, preds


def train_pipeline(
    source: str = "kaggle",
    raw_dir: Path | None = None,
    processed_dir: Path = Path("ml/data/processed"),
    artifacts_dir: Path = Path("ml/artifacts"),
    arch: str = "transfer_cnn_ann",
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 8e-4,
    max_per_class: int = 1200,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Prepare dataset
    if source == "kaggle":
        downloaded = download_kaggle_road_damage()
        counts = prepare_classification_dataset(downloaded, processed_dir, max_per_class=max_per_class, seed=seed)
    elif source == "path":
        if raw_dir is None or not raw_dir.exists():
            raise FileNotFoundError("Please provide a valid --raw-dir when --source=path")
        counts = prepare_classification_dataset(raw_dir, processed_dir, max_per_class=max_per_class, seed=seed)
    elif source == "synthetic":
        counts = generate_synthetic_road_dataset(processed_dir, samples_per_class=180, seed=seed)
    else:
        raise ValueError(f"Unknown dataset source: {source}")

    print(f"[Dataset] Prepared counts: {counts}")

    train_s, val_s, test_s = collect_samples(processed_dir, seed=seed)
    train_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    train_loader = DataLoader(RoadPatchDataset(train_s, train_tf), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(RoadPatchDataset(val_s, eval_tf), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(RoadPatchDataset(test_s, eval_tf), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(arch=arch, num_classes=len(CLASS_NAMES), pretrained=(arch == "transfer_cnn_ann")).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_acc = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        train_loss = running_loss / max(1, len(train_s))
        val_acc, _, _ = evaluate_loader(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_accuracy": round(val_acc, 4)})
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")

    test_acc, y_true, y_pred = evaluate_loader(model, test_loader, torch.device("cpu"))
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    pt_path = artifacts_dir / "road_damage_cnn_ann.pt"
    onnx_path = artifacts_dir / "road_damage_cnn_ann.onnx"
    metrics_path = artifacts_dir / "model_metrics.json"

    torch.save({"arch": arch, "class_names": CLASS_NAMES, "image_size": IMAGE_SIZE, "state_dict": model.state_dict()}, pt_path)
    export_to_onnx(model, onnx_path)

    metrics = {
        "architecture": arch,
        "dataset_source": source,
        "dataset_counts": counts,
        "splits": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "classification_report": report,
        "confusion_matrix": cm,
        "history": history,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Done] Test Accuracy: {test_acc:.4f} | Saved ONNX -> {onnx_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RoadGuard-AI CNN+ANN Road Damage Classifier")
    parser.add_argument("--source", choices=["kaggle", "path", "synthetic"], default="kaggle")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=Path("ml/data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--arch", choices=["cnn_ann", "transfer_cnn_ann", "mlp_ann"], default="transfer_cnn_ann")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--max-per-class", type=int, default=1200)
    args = parser.parse_args()

    train_pipeline(
        source=args.source,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
