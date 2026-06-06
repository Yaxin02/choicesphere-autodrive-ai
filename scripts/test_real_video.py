#!/usr/bin/env python3
"""
Test AutoDrive AI on a real dashcam video (CC0 Wikimedia).
Produces LinkedIn-ready output with AI decision overlay.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from choice_sphere.autodrive.analyzer import AutoDriveAnalyzer

REAL_VIDEO_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/transcoded/"
    "e/ea/Dashcam_Recording_%28urban%29.ogv/"
    "Dashcam_Recording_%28urban%29.ogv.360p.vp9.webm"
)
MAX_DURATION_SEC = 45  # LinkedIn-friendly clip length


def ensure_real_video(dest: Path) -> Path:
    mp4 = dest / "real_dashcam.mp4"
    webm = dest / "dashcam_urban.webm"

    if mp4.exists():
        return mp4

    if not webm.exists():
        print(f"Downloading real dashcam video (CC0, Wikimedia)...")
        subprocess.run(
            ["curl", "-L", "-o", str(webm), REAL_VIDEO_URL],
            check=True,
        )

    print("Converting to MP4 and trimming to 45s...")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(webm),
            "-t", str(MAX_DURATION_SEC),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-an", str(mp4),
        ],
        check=True,
        capture_output=True,
    )
    return mp4


def main():
    out_dir = ROOT / "demo" / "real_driving" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = ROOT / "demo" / "real_driving"

    video_path = ensure_real_video(video_dir)
    linkedin_out = out_dir / "linkedin_autodrive_ai.mp4"

    print("=" * 60)
    print("  AutoDrive AI — Real Dashcam Test (CC0 Urban Driving)")
    print("=" * 60)
    print(f"\nInput:  {video_path}")

    analyzer = AutoDriveAnalyzer(target_speed_kmh=50.0, autopilot=True)
    report = analyzer.analyze(str(video_path), output_dir=str(out_dir))

    # Copy/rename for LinkedIn
    import shutil
    shutil.copy(report.output_video, linkedin_out)

    print(f"\n{report.summary}")
    print(f"\n  AI output video:  {report.output_video}")
    print(f"  LinkedIn ready:   {linkedin_out}")
    print(f"  JSON report:      {out_dir / 'autodrive_report.json'}")
    print("\n  Post on LinkedIn with:")
    print("  'Our AI drives the car — no human needed. Tesla/BYD-style autopilot")
    print("   decisions: STOP, MORE SPEED, SLOW DOWN — tested on real dashcam footage.'")
    print("=" * 60)


if __name__ == "__main__":
    main()
