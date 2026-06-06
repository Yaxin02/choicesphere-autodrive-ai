"""Schemas for autonomous driving AI decisions."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class AutopilotMode(str, Enum):
    MANUAL = "manual"
    ASSIST = "assist"           # BYD DiPilot L2 / Tesla Basic Autopilot
    AUTOPILOT = "autopilot"     # Full self-driving engaged
    PARK = "park"


class DrivingAction(str, Enum):
    STEER_LEFT = "steer_left"
    STEER_RIGHT = "steer_right"
    STEER_CENTER = "steer_center"
    ACCELERATE = "accelerate"
    MAINTAIN_SPEED = "maintain_speed"
    DECELERATE = "decelerate"
    BRAKE = "brake"
    STOP = "stop"
    LANE_CHANGE_LEFT = "lane_change_left"
    LANE_CHANGE_RIGHT = "lane_change_right"
    YIELD = "yield"
    FOLLOW_VEHICLE = "follow_vehicle"


class DetectedObject(BaseModel):
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    distance_m: Optional[float] = None


class DrivingFrame(BaseModel):
    frame_index: int
    timestamp_sec: float
    speed_kmh: float
    target_speed_kmh: float = 0.0
    autopilot_mode: AutopilotMode
    primary_action: DrivingAction
    decision_command: str = Field(description="Big on-screen AI command, e.g. STOP, MORE SPEED")
    decision_detail: str = Field(description="Secondary explanation of the decision")
    ai_messages: List[str]
    detected_objects: List[DetectedObject]
    lane_offset: float = Field(description="-1 left, 0 center, +1 right")
    road_clear: bool = True
    human_required: bool = False


class AutoDriveReport(BaseModel):
    video_path: str
    output_video: str
    duration_sec: float
    total_frames: int
    autopilot_engaged_pct: float
    avg_speed_kmh: float
    frames: List[DrivingFrame]
    summary: str
    technology_stack: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
