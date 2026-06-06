"""Video ingestion and temporal windowing for fork detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VideoWindow:
    index: int
    start_sec: float
    end_sec: float
    frames: List[np.ndarray]
    frame_timestamps: List[float]


class VideoLoader:
    def __init__(
        self,
        video_path: str,
        fps_sample: float = 2.0,
        window_seconds: float = 4.0,
        stride_seconds: float = 1.0,
    ):
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        self.fps_sample = fps_sample
        self.window_seconds = window_seconds
        self.stride_seconds = stride_seconds

        cap = cv2.VideoCapture(str(self.video_path))
        self._native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_sec = self._frame_count / self._native_fps if self._native_fps else 0.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    def sample_frames(
        self, start_sec: float = 0.0, end_sec: Optional[float] = None
    ) -> Tuple[List[np.ndarray], List[float]]:
        end_sec = end_sec if end_sec is not None else self.duration_sec
        cap = cv2.VideoCapture(str(self.video_path))
        interval = 1.0 / self.fps_sample
        timestamps: List[float] = []
        frames: List[np.ndarray] = []

        t = start_sec
        while t <= end_sec:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamps.append(t)
            t += interval

        cap.release()
        return frames, timestamps

    def iter_windows(self) -> Generator[VideoWindow, None, None]:
        idx = 0
        start = 0.0
        while start < self.duration_sec:
            end = min(start + self.window_seconds, self.duration_sec)
            frames, ts = self.sample_frames(start, end)
            if frames:
                yield VideoWindow(index=idx, start_sec=start, end_sec=end, frames=frames, frame_timestamps=ts)
            start += self.stride_seconds
            idx += 1

    def get_frame_at(self, timestamp_sec: float) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(str(self.video_path))
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
        ok, frame = cap.read()
        cap.release()
        if ok:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None
