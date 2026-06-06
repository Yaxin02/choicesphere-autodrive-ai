#!/usr/bin/env python3
"""Generate synthetic dashcam video and run AutoDrive AI overlay demo."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from choice_sphere.autodrive.analyzer import AutoDriveAnalyzer


def create_driving_video(output_path: str, duration_sec: float = 15.0, fps: int = 24) -> str:
    """Synthetic forward-facing dashcam — road, lanes, vehicle ahead, traffic light."""
    w, h = 1920, 1080
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    total = int(duration_sec * fps)

    for i in range(total):
        t = i / fps
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Sky gradient
        for y in range(int(h * 0.42)):
            frame[y, :] = (30 + y // 4, 60 + y // 3, 120 + y // 5)

        # Road
        road_top = int(h * 0.42)
        frame[road_top:, :] = (55, 55, 60)

        # Perspective lane lines
        scroll = (t * 80) % 60
        for lane_x, color in [(int(w * 0.32), (200, 200, 80)), (int(w * 0.68), (200, 200, 80))]:
            for seg in range(8):
                y1 = road_top + int((seg * 60 + scroll) % (h - road_top))
                y2 = min(y1 + 30, h - 1)
                top_x = int(w / 2 + (lane_x - w / 2) * (y1 / h))
                bot_x = int(w / 2 + (lane_x - w / 2) * (y2 / h))
                cv2.line(frame, (top_x, y1), (bot_x, y2), color, 3)

        # Vehicle ahead (gets closer then stabilizes)
        car_dist = max(0.3, 1.0 - t * 0.04)
        car_w = int(90 * car_dist)
        car_h = int(70 * car_dist)
        car_x = w // 2 - car_w // 2
        car_y = int(h * 0.42 + (h * 0.35) * (1 - car_dist))
        cv2.rectangle(frame, (car_x, car_y), (car_x + car_w, car_y + car_h), (30, 30, 40), -1)
        cv2.rectangle(frame, (car_x + 10, car_y + 5), (car_x + car_w - 10, car_y + car_h // 2), (80, 120, 160), -1)
        # Tail lights
        cv2.circle(frame, (car_x + 15, car_y + car_h - 8), 5, (0, 0, 220), -1)
        cv2.circle(frame, (car_x + car_w - 15, car_y + car_h - 8), 5, (0, 0, 220), -1)

        # Traffic light sequence: green 0-8s, red 8-11s, green 11+
        if 8 < t < 11:
            light_color = (0, 0, 255)
            light_label = "RED"
        else:
            light_color = (0, 255, 0)
            light_label = "GREEN"
        lx, ly = int(w * 0.76), int(h * 0.16)
        cv2.rectangle(frame, (lx - 18, ly - 40), (lx + 18, ly + 40), (30, 30, 30), -1)
        glow_y = ly - 18 if light_label == "RED" else ly + 18
        cv2.circle(frame, (lx, glow_y), 16, light_color, -1)
        cv2.circle(frame, (lx, glow_y), 20, light_color, 2)
        cv2.putText(frame, light_label, (lx - 22, ly + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, light_color, 1)

        # Roadside trees (motion parallax)
        for tx in [int(w * 0.08), int(w * 0.92)]:
            ty = int(h * 0.38 + (scroll * 2) % 40)
            cv2.circle(frame, (tx, ty), 18, (20, 80, 30), -1)

        out.write(frame)

    out.release()
    return output_path


def main():
    demo_dir = ROOT / "demo" / "autodrive"
    demo_dir.mkdir(parents=True, exist_ok=True)
    video_path = str(demo_dir / "dashcam_input.mp4")

    print("=" * 60)
    print("  AutoDrive AI — Tesla/BYD Style Autonomous Driving Demo")
    print("=" * 60)
    print("\n[1/3] Creating synthetic dashcam video...")
    create_driving_video(video_path)

    print("[2/3] Running AI perception + autopilot decision engine...")
    analyzer = AutoDriveAnalyzer(target_speed_kmh=60.0, autopilot=True, output_quality="4k")
    report = analyzer.analyze(video_path, output_dir=str(demo_dir / "output"))

    print("[3/3] Done!\n")
    print(report.summary)
    print(f"\n  Input:  {video_path}")
    print(f"  Output: {report.output_video}")
    print(f"  Report: {demo_dir / 'output' / 'autodrive_report.json'}")
    print("\n  Open autodrive_output.mp4 to see AI driving words on screen.")
    print("  Banner: AUTOPILOT | AI DRIVING | NO HUMAN REQUIRED")
    print("=" * 60)


if __name__ == "__main__":
    main()
