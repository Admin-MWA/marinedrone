"""Validate a YOLO-format dataset before training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import validate_dataset


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Validate YOLO dataset structure and labels.")
  parser.add_argument(
    "--data",
    type=str,
    default="data/marine/data.yaml",
    help="Path to dataset data.yaml",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  data_path = Path(args.data)
  issues = validate_dataset(data_path)

  if issues:
    print("Validation failed:")
    for issue in issues:
      print(f"  - {issue}")
    raise SystemExit(1)

  print(f"Dataset OK: {data_path}")


if __name__ == "__main__":
  main()
