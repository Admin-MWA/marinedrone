"""CLI entry point for marine drone detection."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import DetectionPipeline
from src.utils import load_config


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Marine Drone Detection — YOLO26n real-time object detection on drone footage.",
  )
  parser.add_argument(
    "--config",
    type=str,
    default="config/default.yaml",
    help="Path to YAML config file (default: config/default.yaml)",
  )
  parser.add_argument(
    "--source",
    type=str,
    default=None,
    help="Override video source (RTSP URL or local video file path)",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  config_path = Path(args.config)
  if not config_path.exists():
    raise FileNotFoundError(f"Config not found: {config_path}")

  config = load_config(config_path)
  pipeline = DetectionPipeline(config, source_override=args.source)
  pipeline.run()


if __name__ == "__main__":
  main()
