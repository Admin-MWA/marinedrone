"""Fine-tune YOLO26n on a marine creature dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/train.py` from project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from ultralytics import YOLO

from src.dataset import validate_dataset


def load_training_config(path: Path) -> dict:
  with open(path, encoding="utf-8") as f:
    return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Fine-tune YOLO26n on marine creature labels.")
  parser.add_argument(
    "--config",
    type=str,
    default="config/training.yaml",
    help="Training config YAML (default: config/training.yaml)",
  )
  parser.add_argument(
    "--data",
    type=str,
    default=None,
    help="Override dataset data.yaml path",
  )
  parser.add_argument(
    "--epochs",
    type=int,
    default=None,
    help="Override number of training epochs",
  )
  parser.add_argument(
    "--device",
    type=str,
    default=None,
    help='Override device ("cpu", "0", etc.)',
  )
  parser.add_argument(
    "--skip-validation",
    action="store_true",
    help="Skip dataset validation before training",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  config_path = Path(args.config)
  if not config_path.exists():
    raise FileNotFoundError(f"Training config not found: {config_path}")

  cfg = load_training_config(config_path)
  data_path = Path(args.data or cfg["data"])
  if not data_path.exists():
    raise FileNotFoundError(
      f"Dataset config not found: {data_path}\n"
      "Add labeled data under data/marine/ or import a Roboflow export — see data/marine/README.md"
    )

  if not args.skip_validation:
    print(f"Validating dataset: {data_path}")
    issues = validate_dataset(data_path)
    if issues:
      print("Dataset validation failed:")
      for issue in issues:
        print(f"  - {issue}")
      raise SystemExit(1)
    print("Dataset validation passed.")

  model_name = cfg.get("model", "yolo26n.pt")
  print(f"Loading base model: {model_name}")
  model = YOLO(model_name)

  train_kwargs = {
    "data": str(data_path.resolve()),
    "epochs": args.epochs or cfg.get("epochs", 100),
    "imgsz": cfg.get("imgsz", 640),
    "batch": cfg.get("batch", 16),
    "patience": cfg.get("patience", 20),
    "workers": cfg.get("workers", 4),
    "device": args.device or cfg.get("device", "cpu"),
    "optimizer": cfg.get("optimizer", "auto"),
    "lr0": cfg.get("lr0", 0.01),
    "lrf": cfg.get("lrf", 0.01),
    "momentum": cfg.get("momentum", 0.937),
    "weight_decay": cfg.get("weight_decay", 0.0005),
    "hsv_h": cfg.get("hsv_h", 0.015),
    "hsv_s": cfg.get("hsv_s", 0.7),
    "hsv_v": cfg.get("hsv_v", 0.4),
    "degrees": cfg.get("degrees", 5.0),
    "translate": cfg.get("translate", 0.1),
    "scale": cfg.get("scale", 0.5),
    "fliplr": cfg.get("fliplr", 0.5),
    "mosaic": cfg.get("mosaic", 1.0),
    "project": cfg.get("project", "runs/detect"),
    "name": cfg.get("name", "marine_yolo26n"),
    "exist_ok": cfg.get("exist_ok", False),
    "pretrained": cfg.get("pretrained", True),
    "save": cfg.get("save", True),
    "plots": cfg.get("plots", True),
  }

  print("Starting training...")
  print(f"  data:    {train_kwargs['data']}")
  print(f"  epochs:  {train_kwargs['epochs']}")
  print(f"  device:  {train_kwargs['device']}")
  print(f"  output:  {train_kwargs['project']}/{train_kwargs['name']}")

  model.train(**train_kwargs)

  best_weights = Path(train_kwargs["project"]) / train_kwargs["name"] / "weights" / "best.pt"
  print("\nTraining complete.")
  print(f"Best weights: {best_weights}")
  print("\nRun inference with the marine config:")
  print("  python main.py --config config/marine.yaml --source path/to/video.mp4")


if __name__ == "__main__":
  main()
