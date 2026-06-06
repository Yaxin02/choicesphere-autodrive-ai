"""Tesla/BYD-style HUD overlay — shows AI driving decisions on video."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from choice_sphere.autodrive.schemas import DrivingAction, DrivingFrame, DetectedObject


COLORS = {
    "bg": (12, 14, 18),
    "panel": (22, 26, 34),
    "autopilot": (0, 200, 120),
    "text": (230, 235, 245),
    "accent": (0, 160, 255),
    "warning": (255, 180, 0),
    "vehicle": (255, 80, 80),
    "lane": (0, 220, 255),
    "green_light": (0, 255, 100),
    "red_light": (255, 60, 60),
    "stop": (220, 40, 40),
    "brake": (255, 120, 0),
    "accel": (0, 220, 100),
    "maintain": (0, 180, 255),
}

DECISION_COLORS = {
    DrivingAction.STOP: COLORS["stop"],
    DrivingAction.BRAKE: COLORS["brake"],
    DrivingAction.DECELERATE: COLORS["brake"],
    DrivingAction.YIELD: COLORS["warning"],
    DrivingAction.FOLLOW_VEHICLE: COLORS["warning"],
    DrivingAction.ACCELERATE: COLORS["accel"],
    DrivingAction.MAINTAIN_SPEED: COLORS["maintain"],
    DrivingAction.STEER_LEFT: COLORS["accent"],
    DrivingAction.STEER_RIGHT: COLORS["accent"],
    DrivingAction.STEER_CENTER: COLORS["autopilot"],
    DrivingAction.LANE_CHANGE_LEFT: COLORS["accent"],
    DrivingAction.LANE_CHANGE_RIGHT: COLORS["accent"],
}


class AutopilotOverlay:
    def render(self, frame: np.ndarray, driving: DrivingFrame) -> np.ndarray:
        out = frame.copy()
        self._draw_lanes(out, driving)
        self._draw_objects(out, driving.detected_objects)
        self._draw_decision_badge(out, driving)
        self._draw_hud_panel(out, driving)
        self._draw_autopilot_banner(out, driving)
        self._draw_speed(out, driving)
        self._draw_speed_arrow(out, driving)
        return out

    def _draw_decision_badge(self, frame: np.ndarray, d: DrivingFrame) -> None:
        """Large center-bottom AI decision — STOP / MORE SPEED / SLOW DOWN etc."""
        h, w = frame.shape[:2]
        command = d.decision_command.upper()
        color = DECISION_COLORS.get(d.primary_action, COLORS["accent"])

        # Pulsing red border for STOP
        thickness = 4 if d.primary_action == DrivingAction.STOP else 3
        badge_w, badge_h = 420, 90
        x1 = (w - badge_w) // 2
        y1 = h - 160
        x2, y2 = x1 + badge_w, y1 + badge_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 10, 14), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Big decision word
        font_scale = 1.4 if len(command) <= 12 else 1.0
        text_size = cv2.getTextSize(command, cv2.FONT_HERSHEY_DUPLEX, font_scale, 3)[0]
        tx = x1 + (badge_w - text_size[0]) // 2
        ty = y1 + 48
        cv2.putText(frame, command, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, font_scale, color, 3, cv2.LINE_AA)

        # Detail line
        detail = d.decision_detail.replace("AI decision: ", "")
        cv2.putText(
            frame, detail[:55], (x1 + 12, y1 + 78),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLORS["text"], 1, cv2.LINE_AA,
        )

    def _draw_speed_arrow(self, frame: np.ndarray, d: DrivingFrame) -> None:
        """Arrow showing speed direction: up=more speed, down=slow/stop."""
        h, w = frame.shape[:2]
        cx, cy = w - 55, h - 120
        action = d.primary_action

        if action in (DrivingAction.STOP, DrivingAction.BRAKE, DrivingAction.DECELERATE, DrivingAction.YIELD):
            label, arrow_color, dy = "▼ SLOW", COLORS["brake"], 18
        elif action == DrivingAction.ACCELERATE:
            label, arrow_color, dy = "▲ FASTER", COLORS["accel"], -18
        elif action == DrivingAction.FOLLOW_VEHICLE:
            label, arrow_color, dy = "▼ DIST", COLORS["warning"], 14
        else:
            label, arrow_color, dy = "═ HOLD", COLORS["maintain"], 0

        cv2.putText(frame, label, (cx - 38, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.38, arrow_color, 1, cv2.LINE_AA)
        if dy != 0:
            cv2.arrowedLine(frame, (cx, cy + 10), (cx, cy + 10 + dy), arrow_color, 2, tipLength=0.4)

    def _draw_autopilot_banner(self, frame: np.ndarray, d: DrivingFrame) -> None:
        h, w = frame.shape[:2]
        if d.autopilot_mode.value == "autopilot":
            text = "AUTOPILOT  |  AI DRIVING  |  NO HUMAN REQUIRED"
            color = COLORS["autopilot"]
        else:
            text = "MANUAL MODE  |  HUMAN DRIVER"
            color = COLORS["warning"]

        cv2.rectangle(frame, (0, 0), (w, 36), COLORS["bg"], -1)
        cv2.putText(frame, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    def _draw_speed(self, frame: np.ndarray, d: DrivingFrame) -> None:
        h, w = frame.shape[:2]
        speed_text = f"{d.speed_kmh:.0f}"
        ring_color = COLORS["stop"] if d.speed_kmh < 2 and d.primary_action == DrivingAction.STOP else COLORS["accent"]
        cv2.circle(frame, (w - 55, h - 55), 42, COLORS["panel"], -1)
        cv2.circle(frame, (w - 55, h - 55), 42, ring_color, 2)
        cv2.putText(frame, speed_text, (w - 80, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["text"], 2)
        cv2.putText(frame, "km/h", (w - 78, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.35, ring_color, 1)
        if d.target_speed_kmh >= 0:
            cv2.putText(frame, f"→{d.target_speed_kmh:.0f}", (w - 82, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, COLORS["text"], 1)

    def _draw_hud_panel(self, frame: np.ndarray, d: DrivingFrame) -> None:
        h, w = frame.shape[:2]
        panel_h = min(200, 32 + len(d.ai_messages[:7]) * 22)
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 44), (w - 8, 44 + panel_h), COLORS["panel"], -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        action_color = DECISION_COLORS.get(d.primary_action, COLORS["accent"])
        cv2.putText(
            frame, f"AI Decision: {d.decision_command}", (16, 66),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, action_color, 2, cv2.LINE_AA,
        )

        for i, msg in enumerate(d.ai_messages[:7]):
            lower = msg.lower()
            if "stop" in lower or "should stop" in lower:
                color = COLORS["stop"]
            elif "more speed" in lower or "accelerat" in lower:
                color = COLORS["accel"]
            elif "slow" in lower or "reduc" in lower or "brak" in lower:
                color = COLORS["brake"]
            elif "no human" in lower or "autonomous" in lower:
                color = COLORS["autopilot"]
            else:
                color = COLORS["text"]
            cv2.putText(frame, f"› {msg[:72]}", (16, 92 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    def _draw_lanes(self, frame: np.ndarray, d: DrivingFrame) -> None:
        h, w = frame.shape[:2]
        left_x = int(w * 0.32 + d.lane_offset * w * 0.05)
        right_x = int(w * 0.68 + d.lane_offset * w * 0.05)
        pts_left = self._perspective_line(left_x, h, w)
        pts_right = self._perspective_line(right_x, h, w)
        cv2.polylines(frame, [pts_left], False, COLORS["lane"], 2, cv2.LINE_AA)
        cv2.polylines(frame, [pts_right], False, COLORS["lane"], 2, cv2.LINE_AA)

    def _draw_objects(self, frame: np.ndarray, objects: List[DetectedObject]) -> None:
        h, w = frame.shape[:2]
        color_map = {
            "vehicle": COLORS["vehicle"],
            "traffic_light_red": COLORS["red_light"],
            "traffic_light_green": COLORS["green_light"],
            "pedestrian": COLORS["warning"],
        }
        for obj in objects:
            x1, y1, x2, y2 = obj.bbox
            px1, py1 = int(x1 * w), int(y1 * h)
            px2, py2 = int(x2 * w), int(y2 * h)
            color = color_map.get(obj.label, COLORS["accent"])
            cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
            label = obj.label.replace("_", " ")
            if obj.distance_m:
                label += f" {obj.distance_m:.0f}m"
            cv2.putText(frame, label, (px1, py1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    @staticmethod
    def _perspective_line(base_x: int, h: int, w: int) -> np.ndarray:
        top_x = int(w / 2 + (base_x - w / 2) * 0.3)
        return np.array([[base_x, h], [top_x, int(h * 0.42)]], dtype=np.int32)
