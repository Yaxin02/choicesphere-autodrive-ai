"""Tesla/BYD-style HUD overlay — shows AI driving decisions on video."""

from __future__ import annotations

from typing import List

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
    """HUD overlay — UI scales automatically for 1080p / 4K frames."""

    def render(self, frame: np.ndarray, driving: DrivingFrame) -> np.ndarray:
        out = frame.copy()
        h = out.shape[0]
        s = h / 720.0  # scale factor vs 720p reference

        self._draw_lanes(out, driving, s)
        self._draw_objects(out, driving.detected_objects, s)
        self._draw_decision_badge(out, driving, s)
        self._draw_hud_panel(out, driving, s)
        self._draw_autopilot_banner(out, driving, s)
        self._draw_speed(out, driving, s)
        self._draw_speed_arrow(out, driving, s)
        return out

    def _draw_decision_badge(self, frame: np.ndarray, d: DrivingFrame, s: float) -> None:
        h, w = frame.shape[:2]
        command = d.decision_command.upper()
        color = DECISION_COLORS.get(d.primary_action, COLORS["accent"])

        thickness = max(2, int(4 * s))
        badge_w, badge_h = int(420 * s), int(90 * s)
        x1 = (w - badge_w) // 2
        y1 = h - int(160 * s)
        x2, y2 = x1 + badge_w, y1 + badge_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 10, 14), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        font_scale = (1.4 if len(command) <= 12 else 1.0) * s
        thick = max(2, int(3 * s))
        text_size = cv2.getTextSize(command, cv2.FONT_HERSHEY_DUPLEX, font_scale, thick)[0]
        tx = x1 + (badge_w - text_size[0]) // 2
        ty = y1 + int(48 * s)
        cv2.putText(frame, command, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thick, cv2.LINE_AA)

        detail = d.decision_detail.replace("AI decision: ", "")
        cv2.putText(
            frame, detail[:55], (x1 + int(12 * s), y1 + int(78 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42 * s, COLORS["text"], max(1, int(s)), cv2.LINE_AA,
        )

    def _draw_speed_arrow(self, frame: np.ndarray, d: DrivingFrame, s: float) -> None:
        h, w = frame.shape[:2]
        cx, cy = w - int(55 * s), h - int(120 * s)
        action = d.primary_action

        if action in (DrivingAction.STOP, DrivingAction.BRAKE, DrivingAction.DECELERATE, DrivingAction.YIELD):
            label, arrow_color, dy = "▼ SLOW", COLORS["brake"], int(18 * s)
        elif action == DrivingAction.ACCELERATE:
            label, arrow_color, dy = "▲ FASTER", COLORS["accel"], -int(18 * s)
        elif action == DrivingAction.FOLLOW_VEHICLE:
            label, arrow_color, dy = "▼ DIST", COLORS["warning"], int(14 * s)
        else:
            label, arrow_color, dy = "═ HOLD", COLORS["maintain"], 0

        cv2.putText(frame, label, (cx - int(38 * s), cy), cv2.FONT_HERSHEY_SIMPLEX, 0.38 * s, arrow_color, max(1, int(s)), cv2.LINE_AA)
        if dy != 0:
            cv2.arrowedLine(frame, (cx, cy + int(10 * s)), (cx, cy + int(10 * s) + dy), arrow_color, max(1, int(2 * s)), tipLength=0.4)

    def _draw_autopilot_banner(self, frame: np.ndarray, d: DrivingFrame, s: float) -> None:
        h, w = frame.shape[:2]
        if d.autopilot_mode.value == "autopilot":
            text = "AUTOPILOT  |  AI DRIVING  |  NO HUMAN REQUIRED"
            color = COLORS["autopilot"]
        else:
            text = "MANUAL MODE  |  HUMAN DRIVER"
            color = COLORS["warning"]

        cv2.rectangle(frame, (0, 0), (w, int(36 * s)), COLORS["bg"], -1)
        cv2.putText(frame, text, (int(12 * s), int(24 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, color, max(1, int(2 * s)), cv2.LINE_AA)

    def _draw_speed(self, frame: np.ndarray, d: DrivingFrame, s: float) -> None:
        h, w = frame.shape[:2]
        speed_text = f"{d.speed_kmh:.0f}"
        ring_color = COLORS["stop"] if d.speed_kmh < 2 and d.primary_action == DrivingAction.STOP else COLORS["accent"]
        r = int(42 * s)
        cx, cy = w - int(55 * s), h - int(55 * s)
        cv2.circle(frame, (cx, cy), r, COLORS["panel"], -1)
        cv2.circle(frame, (cx, cy), r, ring_color, max(1, int(2 * s)))
        cv2.putText(frame, speed_text, (cx - int(25 * s), cy - int(7 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, COLORS["text"], max(1, int(2 * s)))
        cv2.putText(frame, "km/h", (cx - int(23 * s), cy + int(13 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * s, ring_color, max(1, int(s)))
        if d.target_speed_kmh >= 0:
            cv2.putText(frame, f"→{d.target_speed_kmh:.0f}", (cx - int(27 * s), cy + int(28 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.32 * s, COLORS["text"], max(1, int(s)))

    def _draw_hud_panel(self, frame: np.ndarray, d: DrivingFrame, s: float) -> None:
        h, w = frame.shape[:2]
        panel_h = min(int(200 * s), int(32 * s) + len(d.ai_messages[:7]) * int(22 * s))
        overlay = frame.copy()
        cv2.rectangle(overlay, (int(8 * s), int(44 * s)), (w - int(8 * s), int(44 * s) + panel_h), COLORS["panel"], -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        action_color = DECISION_COLORS.get(d.primary_action, COLORS["accent"])
        cv2.putText(
            frame, f"AI Decision: {d.decision_command}", (int(16 * s), int(66 * s)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52 * s, action_color, max(1, int(2 * s)), cv2.LINE_AA,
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
            cv2.putText(
                frame, f"› {msg[:72]}", (int(16 * s), int(92 * s) + i * int(22 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38 * s, color, max(1, int(s)), cv2.LINE_AA,
            )

    def _draw_lanes(self, frame: np.ndarray, d: DrivingFrame, s: float) -> None:
        h, w = frame.shape[:2]
        left_x = int(w * 0.32 + d.lane_offset * w * 0.05)
        right_x = int(w * 0.68 + d.lane_offset * w * 0.05)
        pts_left = self._perspective_line(left_x, h, w)
        pts_right = self._perspective_line(right_x, h, w)
        cv2.polylines(frame, [pts_left], False, COLORS["lane"], max(1, int(2 * s)), cv2.LINE_AA)
        cv2.polylines(frame, [pts_right], False, COLORS["lane"], max(1, int(2 * s)), cv2.LINE_AA)

    def _draw_objects(self, frame: np.ndarray, objects: List[DetectedObject], s: float) -> None:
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
            cv2.rectangle(frame, (px1, py1), (px2, py2), color, max(1, int(2 * s)))
            label = obj.label.replace("_", " ")
            if obj.distance_m:
                label += f" {obj.distance_m:.0f}m"
            cv2.putText(frame, label, (px1, py1 - int(4 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * s, color, max(1, int(s)))

    @staticmethod
    def _perspective_line(base_x: int, h: int, w: int) -> np.ndarray:
        top_x = int(w / 2 + (base_x - w / 2) * 0.3)
        return np.array([[base_x, h], [top_x, int(h * 0.42)]], dtype=np.int32)
