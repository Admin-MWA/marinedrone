"""Config loading, drawing, and detection logging utilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.detector import Detection

BOX_COLORS: dict[str, tuple[int, int, int]] = {
  "bird": (0, 200, 255),
  "default": (0, 255, 0),
}


def load_config(path: str | Path) -> dict[str, Any]:
  with open(path, encoding="utf-8") as f:
    return yaml.safe_load(f)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
  annotated = frame.copy()
  for det in detections:
    x1, y1, x2, y2 = det.bbox
    color = BOX_COLORS.get(det.class_name, BOX_COLORS["default"])
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    label = f"{det.class_name} {det.confidence:.2f}"
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(annotated, (x1, y1 - th - baseline - 4), (x1 + tw, y1), color, -1)
    cv2.putText(
      annotated,
      label,
      (x1, y1 - baseline - 2),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (0, 0, 0),
      2,
    )
  return annotated


def draw_hud(frame: np.ndarray, fps: float, inference_fps: float, det_count: int) -> np.ndarray:
  hud = frame.copy()
  text = f"Capture: {fps:.1f} FPS | Inference: {inference_fps:.1f} FPS | Detections: {det_count}"
  cv2.putText(hud, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
  cv2.putText(hud, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
  return hud


class DetectionLogger:
  """Append detection events to daily JSONL files and optionally save snapshots."""

  def __init__(self, log_dir: str | Path, save_snapshots: bool = True) -> None:
    self.log_dir = Path(log_dir)
    self.snapshot_dir = self.log_dir / "snapshots"
    self.save_snapshots = save_snapshots
    self.log_dir.mkdir(parents=True, exist_ok=True)
    if self.save_snapshots:
      self.snapshot_dir.mkdir(parents=True, exist_ok=True)

  def _log_path(self) -> Path:
    date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    return self.log_dir / f"{date_str}.jsonl"

  def log(self, detections: list[Detection], frame: np.ndarray | None = None) -> None:
    if not detections:
      return

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    snapshot_name: str | None = None

    if self.save_snapshots and frame is not None:
      snapshot_name = f"{ts.replace(':', '-').replace('+00:00', 'Z')}.jpg"
      snapshot_path = self.snapshot_dir / snapshot_name
      annotated = draw_detections(frame, detections)
      cv2.imwrite(str(snapshot_path), annotated)

    for det in detections:
      entry = {"ts": ts, **det.to_dict()}
      if snapshot_name:
        entry["snapshot"] = snapshot_name
      with open(self._log_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
