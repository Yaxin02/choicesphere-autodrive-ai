#!/usr/bin/env python3
"""Generate a synthetic demo video and run ChoiceSphere analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from choice_sphere.pipeline.analyzer import ChoiceSphereAnalyzer


def create_synthetic_choice_video(output_path: str, duration_sec: float = 12.0, fps: int = 24) -> str:
    """Create a video with simulated decision moments (scene changes + motion bursts)."""
    w, h = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    total_frames = int(duration_sec * fps)
    scenes = [
        (0, 3, (30, 60, 120), "navigation"),
        (3, 6, (180, 40, 40), "dialogue"),
        (6, 9, (40, 160, 60), "moral"),
        (9, 12, (160, 40, 160), "strategic"),
    ]

    for frame_idx in range(total_frames):
        t = frame_idx / fps
        bg = (20, 20, 30)
        label = "idle"

        for start, end, color, name in scenes:
            if start <= t < end:
                bg = color
                label = name
                break

        frame = np.full((h, w, 3), bg, dtype=np.uint8)

        # Motion burst at scene transitions
        for start, _, _, _ in scenes:
            if abs(t - start) < 0.3:
                offset = int(30 * np.sin(frame_idx * 0.8))
                frame = np.roll(frame, offset, axis=1)

        # Choice UI overlay
        cv2.rectangle(frame, (50, 250), (590, 330), (255, 255, 255), 2)
        cv2.putText(frame, f"CHOICE: {label}", (60, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"t={t:.1f}s", (60, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "[A] Option A  [B] Option B", (60, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        out.write(frame)

    out.release()
    return output_path


def main():
    demo_dir = ROOT / "demo"
    demo_dir.mkdir(exist_ok=True)
    video_path = str(demo_dir / "synthetic_choices.mp4")

    print("Creating synthetic choice video...")
    create_synthetic_choice_video(video_path)

    print("Running ChoiceSphere analysis...")
    analyzer = ChoiceSphereAnalyzer()
    report = analyzer.analyze(video_path, output_dir=str(demo_dir / "output"), enable_audio=False)

    print("\n" + "=" * 60)
    print(report.summary)
    print("=" * 60)
    print(f"\nDemo outputs: {demo_dir / 'output'}/")


if __name__ == "__main__":
    main()
