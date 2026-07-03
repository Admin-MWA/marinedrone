"""Video capture from RTSP streams or local video files."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np


class VideoCapture:
  """Capture frames from an RTSP URL or local video file with reconnect support."""

  def __init__(
    self,
    source: str,
    reconnect_delay_sec: float = 3.0,
    buffer_size: int = 1,
    is_rtsp: bool | None = None,
  ) -> None:
    self.source = source
    self.reconnect_delay_sec = reconnect_delay_sec
    self.buffer_size = buffer_size
    self.is_rtsp = is_rtsp if is_rtsp is not None else source.lower().startswith("rtsp://")

    self._cap: cv2.VideoCapture | None = None
    self._connected = False
    self._fps = 0.0
    self._frame_count = 0
    self._last_fps_time = time.monotonic()
    self._fps_frame_count = 0

    self._open()

  def _open(self) -> bool:
    if self._cap is not None:
      self._cap.release()

    backend = cv2.CAP_FFMPEG if self.is_rtsp else cv2.CAP_ANY
    self._cap = cv2.VideoCapture(self.source, backend)

    if self.is_rtsp and self._cap.isOpened():
      self._cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)

    self._connected = self._cap.isOpened()
    if self._connected and not self.is_rtsp:
      self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0

    return self._connected

  @property
  def is_connected(self) -> bool:
    return self._connected

  @property
  def fps(self) -> float:
    return self._fps

  def read_frame(self) -> Optional[np.ndarray]:
    """Read the next frame. Returns None if capture fails (will retry on next call)."""
    if self._cap is None or not self._connected:
      if not self._open():
        time.sleep(self.reconnect_delay_sec)
        return None

    assert self._cap is not None
    ok, frame = self._cap.read()

    if not ok or frame is None:
      self._connected = False
      self._cap.release()
      self._cap = None
      if self.is_rtsp:
        time.sleep(self.reconnect_delay_sec)
        self._open()
      return None

    self._frame_count += 1
    self._fps_frame_count += 1
    now = time.monotonic()
    elapsed = now - self._last_fps_time
    if elapsed >= 1.0:
      self._fps = self._fps_frame_count / elapsed
      self._fps_frame_count = 0
      self._last_fps_time = now

    return frame

  def release(self) -> None:
    if self._cap is not None:
      self._cap.release()
      self._cap = None
    self._connected = False

  def __enter__(self) -> VideoCapture:
    return self

  def __exit__(self, *args: object) -> None:
    self.release()
