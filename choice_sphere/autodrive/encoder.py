"""High-quality video encoder — Full HD / 4K export via FFmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# Presets: (width, height, crf, preset, bitrate_hint)
QUALITY_PRESETS = {
    "1080p": (1920, 1080, 16, "slow", "12M"),
    "4k": (3840, 2160, 14, "slow", "45M"),
}


class HDVideoEncoder:
    """Encode frames to H.264 MP4 with Lanczos upscale and sharpening."""

    def __init__(
        self,
        output_path: str,
        fps: float,
        source_size: Tuple[int, int],
        quality: str = "4k",
    ):
        self.output_path = output_path
        self.fps = fps
        self.src_w, self.src_h = source_size
        preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["4k"])
        self.out_w, self.out_h, self.crf, self.preset, self.bitrate = preset
        self._proc: Optional[subprocess.Popen] = None
        self._start()

    def _start(self) -> None:
        Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
        vf = (
            f"scale={self.out_w}:{self.out_h}:flags=lanczos,"
            f"unsharp=5:5:0.6:5:5:0.0,"
            f"eq=contrast=1.05:brightness=0.02:saturation=1.08"
        )
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{self.src_w}x{self.src_h}", "-pix_fmt", "bgr24",
            "-r", str(self.fps), "-i", "pipe:0",
            "-vf", vf,
            "-c:v", "libx264", "-preset", self.preset,
            "-crf", str(self.crf),
            "-b:v", self.bitrate, "-maxrate", self.bitrate, "-bufsize", "90M",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            self.output_path,
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

    def write(self, bgr_frame: np.ndarray) -> None:
        if self._proc and self._proc.stdin:
            if bgr_frame.shape[1] != self.src_w or bgr_frame.shape[0] != self.src_h:
                bgr_frame = cv2.resize(
                    bgr_frame, (self.src_w, self.src_h), interpolation=cv2.INTER_LANCZOS4
                )
            self._proc.stdin.write(bgr_frame.tobytes())

    def close(self) -> None:
        if self._proc:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait()
            self._proc = None
