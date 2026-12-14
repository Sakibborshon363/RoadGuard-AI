"""Dataset preparation pipeline for RoadGuard-AI.

Supports:
1. Primary lightweight dataset (~194 MB):
   Kaggle: lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes
   YOLO classes: 0 = Pothole, 1 = Crack, 2 = Manhole
2. Optional RDD2022 single-country Pascal VOC XML or YOLO datasets
   (D00/D10/D20 -> Crack, D40 -> Pothole, clean -> Normal)
3. Synthetic fallback dataset generator for offline CI/smoke testing.
"""

from __future__ import annotations

import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter

from ml import CLASS_NAMES, IMAGE_SIZE

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_kaggle_road_damage() -> Path:
    """Download the 194 MB Road Damage Dataset (Potholes, Cracks & Manholes) via kagglehub."""
    import kagglehub

    dataset_path = Path(
        kagglehub.dataset_download("lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes")
    )
    return dataset_path


def _bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _yolo_to_xyxy(
    cx: float, cy: float, w: float, h: float, img_w: int, img_h: int, pad: float = 0.15
) -> Tuple[int, int, int, int]:
    bw = w * img_w
    bh = h * img_h
    pad_w = bw * pad
    pad_h = bh * pad
    x1 = max(0, int((cx * img_w) - (bw / 2.0) - pad_w))
    y1 = max(0, int((cy * img_h) - (bh / 2.0) - pad_h))
    x2 = min(img_w, int((cx * img_w) + (bw / 2.0) + pad_w))
    y2 = min(img_h, int((cy * img_h) + (bh / 2.0) + pad_h))
    return x1, y1, x2, y2


def _make_square_crop(img: Image.Image, box: Tuple[int, int, int, int], size: int = IMAGE_SIZE) -> Image.Image:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    img_w, img_h = img.size
    side = max(w, h, 48)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    sx1 = max(0, min(img_w - side, cx - side // 2))
    sy1 = max(0, min(img_h - side, cy - side // 2))
    sx2 = min(img_w, sx1 + side)
    sy2 = min(img_h, sy1 + side)
    crop = img.crop((sx1, sy1, sx2, sy2)).convert("RGB")
    return crop.resize((size, size), Image.Resampling.BILINEAR)


def _index_annotations(raw_dir: Path) -> Tuple[List[Path], Dict[str, Path], Dict[str, Path]]:
    images: List[Path] = []
    txt_map: Dict[str, Path] = {}
    xml_map: Dict[str, Path] = {}
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in IMAGE_EXTS:
            images.append(p)
        elif suf == ".txt" and p.name.lower() not in {"classes.txt", "readme.txt"}:
            # Prefer labels-YOLO over polygon labels/ if both exist
            prev = txt_map.get(p.stem)
            if prev is None or "yolo" in str(p.parent).lower():
                txt_map[p.stem] = p
        elif suf == ".xml":
            xml_map[p.stem] = p
    return images, txt_map, xml_map


def prepare_classification_dataset(
    raw_dir: Path,
    output_dir: Path,
    max_per_class: int = 1200,
    seed: int = 42,
) -> Dict[str, int]:
    """Convert YOLO / RDD2022 XML annotations into 3 classification folders: Normal, Crack, Pothole."""
    rng = random.Random(seed)
    for cls_name in CLASS_NAMES:
        (output_dir / cls_name).mkdir(parents=True, exist_ok=True)

    images, txt_map, xml_map = _index_annotations(raw_dir)
    if not images:
        raise FileNotFoundError(f"No images found inside {raw_dir}")

    counts = {cls_name: 0 for cls_name in CLASS_NAMES}
    rng.shuffle(images)

    for idx, img_path in enumerate(images):
        if all(counts[c] >= max_per_class for c in CLASS_NAMES):
            break

        try:
            with Image.open(img_path) as im:
                img = im.convert("RGB")
        except Exception:
            continue

        img_w, img_h = img.size
        if img_w < 64 or img_h < 64:
            continue

        damage_boxes: List[Tuple[str, Tuple[int, int, int, int]]] = []
        normal_boxes: List[Tuple[int, int, int, int]] = []

        # 1) Parse YOLO .txt if present
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            txt_path = txt_map.get(img_path.stem)

        if txt_path and txt_path.exists():
            for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    cx, cy, bw, bh = map(float, parts[1:5])
                except ValueError:
                    continue
                box = _yolo_to_xyxy(cx, cy, bw, bh, img_w, img_h)
                if box[2] - box[0] < 16 or box[3] - box[1] < 16:
                    continue
                if cls_id == 0:
                    damage_boxes.append(("Pothole", box))
                elif cls_id == 1:
                    damage_boxes.append(("Crack", box))
                elif cls_id == 2:
                    # Manholes are non-damage road fixtures; treat as Normal background class
                    normal_boxes.append(box)

        # 2) Parse RDD2022 Pascal VOC .xml if present
        xml_path = xml_map.get(img_path.stem)
        if not damage_boxes and xml_path and xml_path.exists():
            try:
                root = ET.parse(xml_path).getroot()
                for obj in root.findall("object"):
                    name = (obj.findtext("name") or "").strip().upper()
                    bnd = obj.find("bndbox")
                    if bnd is None:
                        continue
                    box = (
                        int(float(bnd.findtext("xmin", "0"))),
                        int(float(bnd.findtext("ymin", "0"))),
                        int(float(bnd.findtext("xmax", "0"))),
                        int(float(bnd.findtext("ymax", "0"))),
                    )
                    if name == "D40":
                        damage_boxes.append(("Pothole", box))
                    elif name in {"D00", "D10", "D20"}:
                        damage_boxes.append(("Crack", box))
            except ET.ParseError:
                pass

        # Save Pothole / Crack crops
        all_damage_xyxy = [b for _, b in damage_boxes]
        for b_idx, (label, box) in enumerate(damage_boxes):
            if counts[label] >= max_per_class:
                continue
            patch = _make_square_crop(img, box, IMAGE_SIZE)
            patch.save(output_dir / label / f"{idx:05d}_{b_idx}.jpg", quality=92)
            counts[label] += 1

        # Extract clean Normal road patches (lower road region with zero overlap with any damage)
        if counts["Normal"] < max_per_class:
            saved_normal = False
            for box in normal_boxes:
                if all(_bbox_iou(box, d) == 0.0 for d in all_damage_xyxy):
                    patch = _make_square_crop(img, box, IMAGE_SIZE)
                    patch.save(output_dir / "Normal" / f"{idx:05d}_manhole.jpg", quality=92)
                    counts["Normal"] += 1
                    saved_normal = True
                    break

            if not saved_normal:
                patch_size = min(img_w, img_h) // 2
                if patch_size >= 64:
                    for attempt in range(5):
                        rx = rng.randint(0, max(0, img_w - patch_size))
                        ry = rng.randint(img_h // 3, max(img_h // 3, img_h - patch_size))
                        cand = (rx, ry, rx + patch_size, ry + patch_size)
                        if all(_bbox_iou(cand, d) == 0.0 for d in all_damage_xyxy):
                            patch = img.crop(cand).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
                            patch.save(output_dir / "Normal" / f"{idx:05d}_bg_{attempt}.jpg", quality=92)
                            counts["Normal"] += 1
                            break

    return counts


def generate_synthetic_road_dataset(output_dir: Path, samples_per_class: int = 180, seed: int = 42) -> Dict[str, int]:
    """Generate realistic synthetic asphalt patches (Normal, Crack, Pothole) for smoke/bootstrap training."""
    rng = random.Random(seed)
    counts = {cls_name: 0 for cls_name in CLASS_NAMES}

    for cls_name in CLASS_NAMES:
        cls_dir = output_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_class):
            base = rng.randint(68, 108)
            img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (base, base + rng.randint(-3, 3), base + rng.randint(-4, 4)))
            draw = ImageDraw.Draw(img)

            # Asphalt grain noise
            for _ in range(900):
                px = rng.randint(0, IMAGE_SIZE - 1)
                py = rng.randint(0, IMAGE_SIZE - 1)
                delta = rng.randint(-22, 22)
                c = max(15, min(220, base + delta))
                img.putpixel((px, py), (c, c, c))

            if cls_name == "Normal":
                # Subtle road marking or clean uniform asphalt texture
                if i % 4 == 0:
                    x_line = rng.randint(20, IMAGE_SIZE - 25)
                    draw.rectangle([x_line, 0, x_line + 6, IMAGE_SIZE], fill=(215, 215, 200))
            elif cls_name == "Crack":
                # Jagged dark linear/alligator cracks across asphalt
                num_branches = rng.randint(1, 3)
                for _ in range(num_branches):
                    x = rng.randint(10, IMAGE_SIZE - 10)
                    y = rng.randint(5, 30)
                    pts = [(x, y)]
                    for _step in range(rng.randint(6, 11)):
                        x = max(4, min(IMAGE_SIZE - 4, x + rng.randint(-14, 14)))
                        y = min(IMAGE_SIZE - 4, y + rng.randint(8, 16))
                        pts.append((x, y))
                    shade = rng.randint(12, 34)
                    draw.line(pts, fill=(shade, shade, shade), width=rng.randint(2, 4))
            elif cls_name == "Pothole":
                # Deep irregular dark cavity with bright/rough outer lip
                cx = rng.randint(36, IMAGE_SIZE - 36)
                cy = rng.randint(36, IMAGE_SIZE - 36)
                rx = rng.randint(20, 38)
                ry = rng.randint(16, 32)
                rim = min(200, base + rng.randint(24, 42))
                draw.ellipse([cx - rx - 4, cy - ry - 4, cx + rx + 4, cy + ry + 4], fill=(rim, rim - 4, rim - 8))
                core = rng.randint(14, 34)
                draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(core, core, core + 2))
                # Inner shadow & gravel fragments
                for _ in range(25):
                    gx = cx + rng.randint(-rx + 5, rx - 5)
                    gy = cy + rng.randint(-ry + 5, ry - 5)
                    gv = rng.randint(35, 75)
                    draw.ellipse([gx, gy, gx + 3, gy + 3], fill=(gv, gv - 2, gv - 4))

            if i % 2 == 0:
                img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
            img.save(cls_dir / f"synth_{cls_name.lower()}_{i:04d}.jpg", quality=92)
            counts[cls_name] += 1

    return counts
