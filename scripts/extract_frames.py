"""Extract frames from drone video for manual labeling."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Extract frames from video for labeling in Roboflow/CVAT.",
  )
  parser.add_argument("--source", type=str, required=True, help="Video file path")
  parser.add_argument(
    "--output",
    type=str,
    default="data/marine/raw_frames",
    help="Output directory for extracted frames",
  )
  parser.add_argument(
    "--every",
    type=int,
    default=30,
    help="Save every Nth frame (default: 30)",
  )
  parser.add_argument(
    "--max-frames",
    type=int,
    default=None,
    help="Stop after saving this many frames",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  source = Path(args.source)
  if not source.exists():
    raise FileNotFoundError(f"Video not found: {source}")

  output_dir = Path(args.output)
  output_dir.mkdir(parents=True, exist_ok=True)

  cap = cv2.VideoCapture(str(source))
  if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {source}")

  fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  print(f"Source: {source}")
  print(f"FPS: {fps:.1f}, total frames: {total_frames}")
  print(f"Saving every {args.every} frame(s) to {output_dir}")

  saved = 0
  frame_idx = 0

  while True:
    ok, frame = cap.read()
    if not ok:
      break

    frame_idx += 1
    if frame_idx % args.every != 0:
      continue

    out_path = output_dir / f"{source.stem}_f{frame_idx:06d}.jpg"
    cv2.imwrite(str(out_path), frame)
    saved += 1

    if saved % 50 == 0:
      print(f"  saved {saved} frames...")

    if args.max_frames and saved >= args.max_frames:
      break

  cap.release()
  print(f"Done. Saved {saved} frames to {output_dir}")
  print("Next: upload these frames to Roboflow or CVAT, label them, export as YOLOv8, then:")
  print("  python scripts/import_roboflow.py --zip path/to/roboflow.zip")


if __name__ == "__main__":
  main()
