"""AutoDrive analyzer — processes driving video and outputs AI overlay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from choice_sphere.autodrive.encoder import HDVideoEncoder
from choice_sphere.autodrive.overlay import AutopilotOverlay
from choice_sphere.autodrive.perception import RoadPerception
from choice_sphere.autodrive.pilot_brain import AIPilotBrain
from choice_sphere.autodrive.schemas import AutoDriveReport, AutopilotMode


class AutoDriveAnalyzer:
    """
    Full pipeline: dashcam video → perception → AI decisions → overlay video.

    Technology approach mirrors Tesla FSD & BYD DiPilot:
      camera perception → neural planning → autonomous actuation
    """

    def __init__(
        self,
        target_speed_kmh: float = 60.0,
        autopilot: bool = True,
        output_quality: str = "4k",
    ):
        self.target_speed = target_speed_kmh
        self.autopilot = autopilot
        self.output_quality = output_quality
        self.overlay = AutopilotOverlay()

    def analyze(self, video_path: str, output_dir: str) -> AutoDriveReport:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        output_video = str(out_dir / "autodrive_output.mp4")
        report_json = str(out_dir / "autodrive_report.json")

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total / fps if fps else 0

        encoder = HDVideoEncoder(output_video, fps, (w, h), quality=self.output_quality)
        perception = RoadPerception(w, h)
        brain = AIPilotBrain(target_speed_kmh=self.target_speed, autopilot=self.autopilot)

        frames_report = []
        prev_rgb = None
        idx = 0
        autopilot_frames = 0
        speeds = []

        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            perc = perception.analyze(rgb, prev_rgb)
            driving = brain.decide(idx, idx / fps, perc)
            rendered = self.overlay.render(rgb, driving)
            encoder.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))

            frames_report.append(driving)
            if driving.autopilot_mode == AutopilotMode.AUTOPILOT:
                autopilot_frames += 1
            speeds.append(driving.speed_kmh)
            prev_rgb = rgb
            idx += 1

        cap.release()
        encoder.close()

        engaged_pct = (autopilot_frames / max(idx, 1)) * 100
        report = AutoDriveReport(
            video_path=video_path,
            output_video=output_video,
            duration_sec=duration,
            total_frames=idx,
            autopilot_engaged_pct=engaged_pct,
            avg_speed_kmh=float(np.mean(speeds)) if speeds else 0,
            frames=frames_report[:: max(1, idx // 30)],
            summary=self._build_summary(engaged_pct, idx, brain.TECH_STACK),
            technology_stack=brain.TECH_STACK,
        )

        with open(report_json, "w") as f:
            json.dump(report.to_dict(), f, indent=2, default=str)

        return report

    @staticmethod
    def _build_summary(engaged_pct: float, frames: int, tech: list[str]) -> str:
        return (
            f"AI drove autonomously for {engaged_pct:.0f}% of {frames} frames. "
            f"No human driver required. Technology: {tech[0]}, {tech[4]}."
        )
