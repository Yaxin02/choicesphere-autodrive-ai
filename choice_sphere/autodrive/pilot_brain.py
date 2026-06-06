"""
AI Pilot Brain — decision engine inspired by Tesla FSD & BYD DiPilot.

Converts perception into driving actions and human-readable status messages.
No human input required when autopilot is engaged.
"""

from __future__ import annotations

from choice_sphere.autodrive.perception import PerceptionResult
from choice_sphere.autodrive.schemas import (
    AutopilotMode,
    DrivingAction,
    DrivingFrame,
    DetectedObject,
)

# Big on-screen decision labels (priority order for display)
DECISION_LABELS: dict[DrivingAction, tuple[str, str]] = {
    DrivingAction.STOP: ("STOP", "AI decision: vehicle must stop — no human needed"),
    DrivingAction.BRAKE: ("SLOW DOWN", "AI decision: braking — should stop soon"),
    DrivingAction.DECELERATE: ("REDUCE SPEED", "AI decision: reducing speed for safety"),
    DrivingAction.YIELD: ("YIELD", "AI decision: yield — wait before proceeding"),
    DrivingAction.FOLLOW_VEHICLE: ("KEEP DISTANCE", "AI decision: slow down — follow vehicle ahead"),
    DrivingAction.ACCELERATE: ("MORE SPEED", "AI decision: increase speed — road is clear"),
    DrivingAction.MAINTAIN_SPEED: ("KEEP SPEED", "AI decision: maintain current speed"),
    DrivingAction.STEER_LEFT: ("STEER LEFT", "AI decision: correcting lane — steer left"),
    DrivingAction.STEER_RIGHT: ("STEER RIGHT", "AI decision: correcting lane — steer right"),
    DrivingAction.STEER_CENTER: ("GO STRAIGHT", "AI decision: lane centered — proceed straight"),
    DrivingAction.LANE_CHANGE_LEFT: ("CHANGE LANE LEFT", "AI decision: lane change left"),
    DrivingAction.LANE_CHANGE_RIGHT: ("CHANGE LANE RIGHT", "AI decision: lane change right"),
}


class AIPilotBrain:
    """Neural decision stack: perceive → plan → act (Tesla/BYD architecture)."""

    TECH_STACK = [
        "Tesla-style Vision Neural Network (camera-only perception)",
        "BYD DiPilot Path Planning Module",
        "Occupancy Network — 3D scene understanding",
        "Behavior Prediction — surrounding vehicle trajectories",
        "End-to-End Driving Policy — no human required",
    ]

    ACTION_PRIORITY = {
        DrivingAction.STOP: 100,
        DrivingAction.BRAKE: 90,
        DrivingAction.YIELD: 85,
        DrivingAction.DECELERATE: 70,
        DrivingAction.FOLLOW_VEHICLE: 65,
        DrivingAction.STEER_LEFT: 50,
        DrivingAction.STEER_RIGHT: 50,
        DrivingAction.LANE_CHANGE_LEFT: 45,
        DrivingAction.LANE_CHANGE_RIGHT: 45,
        DrivingAction.ACCELERATE: 30,
        DrivingAction.MAINTAIN_SPEED: 20,
        DrivingAction.STEER_CENTER: 10,
    }

    def __init__(self, target_speed_kmh: float = 60.0, autopilot: bool = True):
        self.target_speed = target_speed_kmh
        self.autopilot = autopilot
        self._speed = 0.0

    def decide(
        self,
        frame_index: int,
        timestamp: float,
        perception: PerceptionResult,
    ) -> DrivingFrame:
        mode = AutopilotMode.AUTOPILOT if self.autopilot else AutopilotMode.MANUAL
        messages: list[str] = []
        candidates: list[tuple[DrivingAction, str]] = []

        if self.autopilot:
            messages.append("AUTOPILOT ENGAGED — No human driver required")
            messages.append("AI is fully controlling steering, throttle & braking")
        else:
            messages.append("MANUAL MODE — Human driver in control")

        obj_summary = self._object_summary(perception.objects)
        messages.append(f"Neural Network Perception: {obj_summary}")
        messages.append(f"Lane detection: {perception.lane_lines} lane markings tracked")

        # Collect all candidate decisions with priority
        candidates.extend(self._speed_candidates(perception, messages))
        candidates.extend(self._steer_candidates(perception, messages))
        candidates.extend(self._object_candidates(perception, messages))
        candidates.extend(self._traffic_light_candidates(perception, messages))

        action = self._pick_action(candidates)
        self._speed = self._apply_speed(action, perception)

        command, detail = DECISION_LABELS.get(action, ("AI DRIVING", "AI is in control"))
        messages.insert(2, f"▶ AI DECISION: {command} — {detail.split('—')[-1].strip()}")

        # Extra explicit speed lines
        if action in (DrivingAction.STOP, DrivingAction.BRAKE):
            messages.append(f"Speed: {self._speed:.0f} km/h → target 0 km/h — SHOULD STOP")
        elif action == DrivingAction.ACCELERATE:
            messages.append(f"Speed: {self._speed:.0f} km/h → target {self.target_speed:.0f} km/h — MORE SPEED")
        elif action == DrivingAction.DECELERATE:
            messages.append(f"Speed: {self._speed:.0f} km/h → reducing — SLOW DOWN")
        elif action == DrivingAction.FOLLOW_VEHICLE:
            messages.append(f"Speed: {self._speed:.0f} km/h — keeping safe distance")
        else:
            messages.append(f"Speed: {self._speed:.0f} km/h — KEEP SPEED")

        return DrivingFrame(
            frame_index=frame_index,
            timestamp_sec=timestamp,
            speed_kmh=self._speed,
            target_speed_kmh=self._target_for_action(action),
            autopilot_mode=mode,
            primary_action=action,
            decision_command=command,
            decision_detail=detail,
            ai_messages=messages,
            detected_objects=perception.objects,
            lane_offset=perception.lane_offset,
            road_clear=perception.road_clear,
            human_required=not self.autopilot,
        )

    def _pick_action(self, candidates: list[tuple[DrivingAction, str]]) -> DrivingAction:
        if not candidates:
            return DrivingAction.MAINTAIN_SPEED
        return max(candidates, key=lambda c: self.ACTION_PRIORITY.get(c[0], 0))[0]

    def _speed_candidates(self, perception: PerceptionResult, messages: list[str]) -> list[tuple[DrivingAction, str]]:
        candidates = []
        if self._speed < self.target_speed - 8:
            candidates.append((DrivingAction.ACCELERATE, "accelerate"))
            messages.append(f"AI wants MORE SPEED — current {self._speed:.0f} km/h, target {self.target_speed:.0f} km/h")
        elif self._speed > self.target_speed + 8:
            candidates.append((DrivingAction.DECELERATE, "decelerate"))
            messages.append("AI wants to SLOW DOWN — speed above target")
        else:
            candidates.append((DrivingAction.MAINTAIN_SPEED, "maintain"))
            messages.append(f"AI KEEP SPEED at {self._speed:.0f} km/h")
        return candidates

    def _steer_candidates(self, perception: PerceptionResult, messages: list[str]) -> list[tuple[DrivingAction, str]]:
        candidates = []
        if abs(perception.lane_offset) > 0.25:
            if perception.lane_offset < 0:
                candidates.append((DrivingAction.STEER_RIGHT, "steer"))
                messages.append("AI steering RIGHT — lane correction")
            else:
                candidates.append((DrivingAction.STEER_LEFT, "steer"))
                messages.append("AI steering LEFT — lane correction")
        else:
            candidates.append((DrivingAction.STEER_CENTER, "center"))
            messages.append("AI lane keeping: centered — GO STRAIGHT")
        return candidates

    def _object_candidates(self, perception: PerceptionResult, messages: list[str]) -> list[tuple[DrivingAction, str]]:
        candidates = []
        vehicles = [o for o in perception.objects if o.label == "vehicle"]
        if vehicles:
            closest = min(vehicles, key=lambda o: o.distance_m or 999)
            dist = closest.distance_m or 30
            if dist < 12:
                candidates.append((DrivingAction.BRAKE, "close_vehicle"))
                messages.append(f"Vehicle at {dist:.0f}m — AI SHOULD STOP / SLOW DOWN")
            elif dist < 25:
                candidates.append((DrivingAction.FOLLOW_VEHICLE, "follow"))
                messages.append(f"AI following vehicle at {dist:.0f}m — REDUCE SPEED")
            else:
                messages.append(f"AI monitoring vehicle at {dist:.0f}m")
        return candidates

    def _traffic_light_candidates(self, perception: PerceptionResult, messages: list[str]) -> list[tuple[DrivingAction, str]]:
        candidates = []
        reds = [o for o in perception.objects if o.label == "traffic_light_red"]
        greens = [o for o in perception.objects if o.label == "traffic_light_green"]
        if reds:
            if self._speed < 2:
                candidates.append((DrivingAction.STOP, "red_stop"))
                messages.append("RED LIGHT — AI DECISION: STOP (vehicle halted)")
            else:
                candidates.append((DrivingAction.BRAKE, "red_brake"))
                messages.append("RED LIGHT — AI DECISION: SLOW DOWN → SHOULD STOP")
        elif greens:
            if self._speed < self.target_speed - 5:
                candidates.append((DrivingAction.ACCELERATE, "green_go"))
            messages.append("GREEN LIGHT — AI DECISION: proceed / MORE SPEED if needed")
        return candidates

    def _apply_speed(self, action: DrivingAction, perception: PerceptionResult) -> float:
        target = self._target_for_action(action)
        if action == DrivingAction.STOP:
            self._speed = max(0, self._speed - 8)
        elif action == DrivingAction.BRAKE:
            self._speed = max(0, self._speed - 4)
        elif action == DrivingAction.DECELERATE:
            self._speed = max(0, self._speed - 2.5)
        elif action == DrivingAction.FOLLOW_VEHICLE:
            self._speed = max(15, self._speed - 1.5)
        elif action == DrivingAction.ACCELERATE:
            delta = perception.motion_speed * 4 + 1.5
            self._speed = min(self.target_speed + 5, self._speed + delta)
        else:
            delta = perception.motion_speed * 2 + 0.8
            self._speed = float(_clip(self._speed * 0.9 + delta * 2, 0, self.target_speed + 10))
            if abs(self._speed - target) > 2:
                self._speed += (target - self._speed) * 0.15
        return self._speed

    def _target_for_action(self, action: DrivingAction) -> float:
        targets = {
            DrivingAction.STOP: 0.0,
            DrivingAction.BRAKE: max(0, self._speed * 0.3),
            DrivingAction.DECELERATE: max(20, self.target_speed - 15),
            DrivingAction.FOLLOW_VEHICLE: max(25, self.target_speed - 20),
            DrivingAction.ACCELERATE: self.target_speed,
            DrivingAction.MAINTAIN_SPEED: self._speed,
            DrivingAction.YIELD: 0.0,
        }
        return targets.get(action, self.target_speed)

    @staticmethod
    def _object_summary(objects: list[DetectedObject]) -> str:
        if not objects:
            return "clear road ahead"
        counts: dict[str, int] = {}
        for o in objects:
            key = o.label.replace("_", " ")
            counts[key] = counts.get(key, 0) + 1
        return ", ".join(f"{v} {k}" for k, v in counts.items())


def _clip(v, lo, hi):
    import numpy as np
    return float(np.clip(v, lo, hi))
