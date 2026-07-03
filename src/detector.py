"""YOLO26n detector wrapper with class filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
  class_name: str
  confidence: float
  bbox: list[int]  # [x1, y1, x2, y2]

  def to_dict(self) -> dict[str, Any]:
    return {
      "class": self.class_name,
      "conf": round(self.confidence, 4),
      "bbox": self.bbox,
    }


class MarineDetector:
  """Run YOLO inference and filter results to a class whitelist."""

  def __init__(
    self,
    model_path: str = "yolo26n.pt",
    conf: float = 0.4,
    iou: float = 0.5,
    imgsz: int = 640,
    device: str = "cpu",
    class_whitelist: list[str] | None = None,
  ) -> None:
    self.conf = conf
    self.iou = iou
    self.imgsz = imgsz
    self.device = device
    self.class_whitelist = {name.lower() for name in (class_whitelist or [])}

    self.model = YOLO(model_path)
    self._names: dict[int, str] = self.model.names

  def detect(self, frame: np.ndarray) -> list[Detection]:
    results = self.model.predict(
      frame,
      conf=self.conf,
      iou=self.iou,
      imgsz=self.imgsz,
      device=self.device,
      verbose=False,
    )

    detections: list[Detection] = []
    for result in results:
      if result.boxes is None:
        continue
      for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = self._names[class_id].lower()
        if self.class_whitelist and class_name not in self.class_whitelist:
          continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append(
          Detection(
            class_name=class_name,
            confidence=float(box.conf[0]),
            bbox=[int(x1), int(y1), int(x2), int(y2)],
          )
        )

    return detections
