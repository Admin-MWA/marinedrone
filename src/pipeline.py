"""Real-time detection pipeline: capture -> YOLO -> display/log."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.capture import VideoCapture
from src.detector import MarineDetector
from src.utils import DetectionLogger, draw_detections, draw_hud


class DetectionPipeline:
  """Wire video capture, YOLO inference, display, and logging."""

  def __init__(self, config: dict[str, Any], source_override: str | None = None) -> None:
    self.config = config
    stream_cfg = config["stream"]
    model_cfg = config["model"]
    detection_cfg = config["detection"]
    display_cfg = config["display"]

    source = source_override or stream_cfg["rtsp_url"]
    self.capture = VideoCapture(
      source=source,
      reconnect_delay_sec=stream_cfg.get("reconnect_delay_sec", 3),
      buffer_size=stream_cfg.get("buffer_size", 1),
    )

    self.detector = MarineDetector(
      model_path=model_cfg["weights"],
      conf=model_cfg.get("conf", 0.4),
      iou=model_cfg.get("iou", 0.5),
      imgsz=model_cfg.get("imgsz", 640),
      device=model_cfg.get("device", "cpu"),
      class_whitelist=detection_cfg.get("class_whitelist", []),
    )

    self.process_every_n = max(1, detection_cfg.get("process_every_n", 1))
    self.window_name = display_cfg.get("window_name", "Marine Drone Detection")
    self.save_video = display_cfg.get("save_annotated_video", False)

    self.logger = DetectionLogger(
      log_dir=detection_cfg.get("log_dir", "output/detections"),
      save_snapshots=detection_cfg.get("save_snapshots", True),
    )

    self._video_writer: cv2.VideoWriter | None = None
    self._video_path: Path | None = None
    if self.save_video:
      video_dir = Path(display_cfg.get("annotated_video_dir", "output/videos"))
      video_dir.mkdir(parents=True, exist_ok=True)
      ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
      self._video_path = video_dir / f"annotated_{ts}.mp4"

    self._last_annotated = None
    self._last_detections = []
    self._inference_times: list[float] = []

  def _init_video_writer(self, frame) -> None:
    if not self.save_video or self._video_writer is not None:
      return
    h, w = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    assert self._video_path is not None
    self._video_writer = cv2.VideoWriter(str(self._video_path), fourcc, 20.0, (w, h))

  def _inference_fps(self) -> float:
    if not self._inference_times:
      return 0.0
    avg = sum(self._inference_times[-30:]) / len(self._inference_times[-30:])
    return 1.0 / avg if avg > 0 else 0.0

  def run(self) -> None:
    frame_count = 0
    print(f"Starting pipeline. Press 'q' in the window to quit.")
    if self.save_video and self._video_path:
      print(f"Saving annotated video to: {self._video_path}")

    try:
      while True:
        frame = self.capture.read_frame()
        if frame is None:
          placeholder = self._make_placeholder("Waiting for stream...")
          cv2.imshow(self.window_name, placeholder)
          if cv2.waitKey(1) & 0xFF == ord("q"):
            break
          continue

        self._init_video_writer(frame)
        frame_count += 1
        run_inference = frame_count % self.process_every_n == 0

        if run_inference:
          t0 = time.monotonic()
          detections = self.detector.detect(frame)
          self._inference_times.append(time.monotonic() - t0)

          if detections:
            self.logger.log(detections, frame)

          self._last_detections = detections
          self._last_annotated = draw_detections(frame, detections)
        elif self._last_annotated is not None:
          self._last_annotated = draw_detections(frame, self._last_detections)
        else:
          self._last_annotated = frame.copy()

        display = draw_hud(
          self._last_annotated,
          self.capture.fps,
          self._inference_fps(),
          len(self._last_detections),
        )

        if self._video_writer is not None:
          self._video_writer.write(display)

        cv2.imshow(self.window_name, display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
          break
    finally:
      self.cleanup()

  def _make_placeholder(self, message: str) -> np.ndarray:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, message, (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    return img

  def cleanup(self) -> None:
    self.capture.release()
    if self._video_writer is not None:
      self._video_writer.release()
    cv2.destroyAllWindows()
