"""Standalone evaluation & single-image prediction CLI using exported ONNX model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.predictor import RoadDamagePredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RoadGuard-AI ONNX inference on a road photo")
    parser.add_argument("image", type=Path, help="Path to road image (.jpg/.png)")
    parser.add_argument("--model", type=Path, default=Path("ml/artifacts/road_damage_cnn_ann.onnx"))
    args = parser.parse_args()

    predictor = RoadDamagePredictor(model_path=args.model)
    result = predictor.predict_file(args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
