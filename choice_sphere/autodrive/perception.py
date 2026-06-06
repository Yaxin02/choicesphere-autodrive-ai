"""
Vision perception — Tesla/BYD-style camera-based road understanding.

Uses classical CV (lane edges, motion, color blobs) as a lightweight stand-in for
neural network perception stacks (Tesla HydraNet / BYD DiPilot vision).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from choice_sphere.autodrive.schemas import DetectedObject


@dataclass
class PerceptionResult:
    lane_lines: int
    lane_offset: float
    road_clear: bool
    motion_speed: float
    objects: List[DetectedObject]
    horizon_y: float


class RoadPerception:
    def __init__(self, frame_width: int, frame_height: int):
        self.w = frame_width
        self.h = frame_height

    def analyze(self, frame: np.ndarray, prev_frame: np.ndarray | None = None) -> PerceptionResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape

        lane_lines, lane_offset = self._detect_lanes(frame, gray)
        objects = self._detect_objects(frame)
        motion = self._estimate_motion(frame, prev_frame)
        road_clear = len([o for o in objects if o.label in ("vehicle", "pedestrian") and (o.distance_m or 99) < 30]) == 0
        horizon_y = h * 0.42

        return PerceptionResult(
            lane_lines=lane_lines,
            lane_offset=lane_offset,
            road_clear=road_clear,
            motion_speed=motion,
            objects=objects,
            horizon_y=horizon_y,
        )

    def _detect_lanes(self, frame: np.ndarray, gray: np.ndarray) -> Tuple[int, float]:
        h, w = gray.shape
        roi = gray[int(h * 0.55) :, :]
        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=20)

        if lines is None:
            return 0, 0.0

        left_x, right_x = [], []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(x2 - x1) < 10:
                continue
            slope = (y2 - y1) / (x2 - x1 + 1e-6)
            cx = (x1 + x2) / 2
            if slope < -0.3:
                left_x.append(cx)
            elif slope > 0.3:
                right_x.append(cx)

        lane_count = min(len(left_x), len(right_x)) * 2 + max(0, len(left_x) - len(right_x)) + max(0, len(right_x) - len(left_x))
        lane_count = min(lane_count, 4)

        center = w / 2
        offset = 0.0
        if left_x and right_x:
            lane_center = (np.mean(left_x) + np.mean(right_x)) / 2
            offset = float(np.clip((lane_center - center) / (w / 2), -1, 1))
        elif left_x:
            offset = -0.4
        elif right_x:
            offset = 0.4

        return lane_count, offset

    def _detect_objects(self, frame: np.ndarray) -> List[DetectedObject]:
        h, w = frame.shape[:2]
        objects: List[DetectedObject] = []
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

        objects.extend(self._detect_traffic_lights(frame, hsv, w, h))

        # Vehicle-like dark rectangles in mid-lower frame
        lower = frame[int(h * 0.35) : int(h * 0.85), :]
        gray = cv2.cvtColor(lower, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
        objects.extend(self._blobs_to_objects(thresh, "vehicle", w, h, y_offset=0.35, max_blobs=3))

        return objects[:8]

    def _detect_traffic_lights(
        self, frame: np.ndarray, hsv: np.ndarray, w: int, h: int
    ) -> List[DetectedObject]:
        """Detect traffic light blobs in top-right sky (compact saturated circles)."""
        objects: List[DetectedObject] = []
        y1, y2 = 0, int(h * 0.30)
        x1, x2 = int(w * 0.62), int(w * 0.92)
        roi_hsv = hsv[y1:y2, x1:x2]
        if roi_hsv.size == 0:
            return objects

        red_mask = (
            cv2.inRange(roi_hsv, (0, 150, 150), (10, 255, 255))
            | cv2.inRange(roi_hsv, (170, 150, 150), (180, 255, 255))
        )
        green_mask = cv2.inRange(roi_hsv, (40, 150, 150), (80, 255, 255))

        red_blob = self._largest_blob_area(red_mask, min_area=120)
        green_blob = self._largest_blob_area(green_mask, min_area=120)

        if red_blob > green_blob and red_blob >= 120:
            objects.append(DetectedObject(
                label="traffic_light_red",
                confidence=min(0.98, 0.7 + red_blob / 800),
                bbox=(0.72, 0.10, 0.82, 0.26),
                distance_m=40.0,
            ))
        elif green_blob >= 120:
            objects.append(DetectedObject(
                label="traffic_light_green",
                confidence=min(0.98, 0.7 + green_blob / 800),
                bbox=(0.72, 0.10, 0.82, 0.26),
                distance_m=40.0,
            ))

        return objects

    @staticmethod
    def _largest_blob_area(mask: np.ndarray, min_area: int = 100) -> float:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        return float(max(cv2.contourArea(c) for c in contours))

    def _blobs_to_objects(
        self,
        mask: np.ndarray,
        label: str,
        frame_w: int,
        frame_h: int,
        y_max: float = 1.0,
        y_offset: float = 0.0,
        max_blobs: int = 2,
    ) -> List[DetectedObject]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        objects = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:max_blobs]:
            area = cv2.contourArea(cnt)
            if area < 200:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cy = (y / mask.shape[0] + y_offset)
            if cy > y_max:
                continue
            dist = 80 - (cy * 60)
            objects.append(
                DetectedObject(
                    label=label,
                    confidence=min(0.95, 0.5 + area / 5000),
                    bbox=(x / frame_w, (y / mask.shape[0] + y_offset), (x + bw) / frame_w, (y + bh) / mask.shape[0] + y_offset),
                    distance_m=max(5, dist),
                )
            )
        return objects

    @staticmethod
    def _estimate_motion(frame: np.ndarray, prev: np.ndarray | None) -> float:
        if prev is None:
            return 0.0
        a = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY).astype(np.float32)
        b = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        flow = np.mean(np.abs(a - b))
        return float(np.clip(flow / 8.0, 0, 1))
