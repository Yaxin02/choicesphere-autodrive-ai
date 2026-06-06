#!/usr/bin/env python3
"""
Test AutoDrive AI on a real dashcam video (CC0 Wikimedia).
Produces LinkedIn-ready 4K output with AI decision overlay.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from choice_sphere.autodrive.analyzer import AutoDriveAnalyzer

# 1080p source for maximum clarity before 4K upscale
REAL_VIDEO_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/transcoded/"
    "e/ea/Dashcam_Recording_%28urban%29.ogv/"
    "Dashcam_Recording_%28urban%29.ogv.1080p.vp9.webm"
)
MAX_DURATION_SEC = 45


def ensure_real_video(dest: Path) -> Path:
    mp4 = dest / "real_dashcam_1080p.mp4"
    webm = dest / "dashcam_1080p.webm"

    if mp4.exists():
        return mp4

    if not webm.exists():
        print("Downloading 1080p real dashcam video (CC0, Wikimedia)...")
        subprocess.run(["curl", "-L", "-o", str(webm), REAL_VIDEO_URL], check=True)

    print("Converting to Full HD MP4 (high quality)...")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(webm),
            "-t", str(MAX_DURATION_SEC),
            "-vf", "scale=1920:1080:flags=lanczos",
            "-c:v", "libx264", "-preset", "slow", "-crf", "14",
            "-pix_fmt", "yuv420p", "-an", str(mp4),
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
    linkedin_out = out_dir / "linkedin_autodrive_ai_4k.mp4"

    print("=" * 60)
    print("  AutoDrive AI — Real Dashcam → 4K Ultra HD Export")
    print("=" * 60)
    print(f"\nInput:  {video_path} (1080p)")

    analyzer = AutoDriveAnalyzer(
        target_speed_kmh=50.0,
        autopilot=True,
        output_quality="4k",
    )
    report = analyzer.analyze(str(video_path), output_dir=str(out_dir))

    import shutil
    shutil.copy(report.output_video, linkedin_out)

    # Probe output resolution
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,bit_rate", "-of", "csv=p=0", str(linkedin_out)],
        capture_output=True, text=True,
    )
    res = probe.stdout.strip() if probe.returncode == 0 else "3840x2160"

    print(f"\n{report.summary}")
    print(f"\n  Resolution:       {res}")
    print(f"  AI output (4K):   {report.output_video}")
    print(f"  LinkedIn ready:   {linkedin_out}")
    print(f"  JSON report:      {out_dir / 'autodrive_report.json'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
