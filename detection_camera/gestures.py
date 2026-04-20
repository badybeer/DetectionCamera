from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import hypot, sqrt

import cv2
import mediapipe as mp


class GestureName(str, Enum):
    NONE = "none"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    OPEN_PALM = "open_palm"


@dataclass(slots=True)
class DetectionResult:
    gesture: GestureName
    annotated_frame: cv2.typing.MatLike
    metrics: "GestureMetrics | None" = None


@dataclass(slots=True)
class GestureMetrics:
    extended_count: int
    thumb_is_extended: bool
    thumb_distance: float
    thumb_vec_y: float
    thumb_vs_index_y: float
    thumb_lateral: float
    spread_ratio: float
    palm_facing_score: float
    avg_tip_to_palm: float
    thumb_tip_to_palm: float
    thumb_tip_to_index_tip: float
    thumb_tip_to_middle_tip: float


@dataclass(slots=True)
class GestureClassifierProfile:
    thumb_away_min: float = 0.52
    thumb_lateral_min: float = 0.2
    thumb_clear_index_min: float = 0.3
    thumb_clear_middle_min: float = 0.34
    thumb_prominent_ratio: float = 1.05
    thumb_up_vertical_min: float = 0.18
    thumb_down_vertical_min: float = 0.18
    open_palm_spread_min: float = 1.35
    open_palm_face_min: float = 0.45

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "GestureClassifierProfile":
        return cls(
            thumb_away_min=float(data.get("thumb_away_min", 0.52)),
            thumb_lateral_min=float(data.get("thumb_lateral_min", 0.2)),
            thumb_clear_index_min=float(data.get("thumb_clear_index_min", 0.3)),
            thumb_clear_middle_min=float(data.get("thumb_clear_middle_min", 0.34)),
            thumb_prominent_ratio=float(data.get("thumb_prominent_ratio", 1.05)),
            thumb_up_vertical_min=float(data.get("thumb_up_vertical_min", 0.18)),
            thumb_down_vertical_min=float(data.get("thumb_down_vertical_min", 0.18)),
            open_palm_spread_min=float(data.get("open_palm_spread_min", 1.35)),
            open_palm_face_min=float(data.get("open_palm_face_min", 0.45)),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "thumb_away_min": self.thumb_away_min,
            "thumb_lateral_min": self.thumb_lateral_min,
            "thumb_clear_index_min": self.thumb_clear_index_min,
            "thumb_clear_middle_min": self.thumb_clear_middle_min,
            "thumb_prominent_ratio": self.thumb_prominent_ratio,
            "thumb_up_vertical_min": self.thumb_up_vertical_min,
            "thumb_down_vertical_min": self.thumb_down_vertical_min,
            "open_palm_spread_min": self.open_palm_spread_min,
            "open_palm_face_min": self.open_palm_face_min,
        }

    @classmethod
    def calibrated_from_samples(
        cls,
        samples: dict[GestureName, list[GestureMetrics]],
    ) -> "GestureClassifierProfile":
        default = cls()
        open_palm_samples = samples.get(GestureName.OPEN_PALM, [])
        thumbs_up_samples = samples.get(GestureName.THUMBS_UP, [])
        thumbs_down_samples = samples.get(GestureName.THUMBS_DOWN, [])

        def avg(values: list[float], fallback: float) -> float:
            return sum(values) / len(values) if values else fallback

        open_palm_spread = avg([sample.spread_ratio for sample in open_palm_samples], default.open_palm_spread_min)
        open_palm_face = avg([sample.palm_facing_score for sample in open_palm_samples], default.open_palm_face_min)
        thumbs_up_away = avg([sample.thumb_distance for sample in thumbs_up_samples], default.thumb_away_min)
        thumbs_down_away = avg([sample.thumb_distance for sample in thumbs_down_samples], default.thumb_away_min)
        thumb_lateral = avg(
            [sample.thumb_lateral for sample in thumbs_up_samples + thumbs_down_samples],
            default.thumb_lateral_min,
        )
        thumb_clear_index = avg(
            [sample.thumb_tip_to_index_tip for sample in thumbs_up_samples + thumbs_down_samples],
            default.thumb_clear_index_min,
        )
        thumb_clear_middle = avg(
            [sample.thumb_tip_to_middle_tip for sample in thumbs_up_samples + thumbs_down_samples],
            default.thumb_clear_middle_min,
        )
        thumb_prominent = avg(
            [sample.thumb_tip_to_palm / max(sample.avg_tip_to_palm, 0.001) for sample in thumbs_up_samples + thumbs_down_samples],
            default.thumb_prominent_ratio,
        )
        thumb_up_vertical = avg(
            [max(-sample.thumb_vec_y, -sample.thumb_vs_index_y) for sample in thumbs_up_samples],
            default.thumb_up_vertical_min,
        )
        thumb_down_vertical = avg(
            [max(sample.thumb_vec_y, sample.thumb_vs_index_y) for sample in thumbs_down_samples],
            default.thumb_down_vertical_min,
        )

        return cls(
            thumb_away_min=max(0.35, min(0.9, min(thumbs_up_away, thumbs_down_away) * 0.72)),
            thumb_lateral_min=max(0.12, min(0.5, thumb_lateral * 0.7)),
            thumb_clear_index_min=max(0.18, min(0.7, thumb_clear_index * 0.72)),
            thumb_clear_middle_min=max(0.2, min(0.8, thumb_clear_middle * 0.72)),
            thumb_prominent_ratio=max(0.95, min(1.4, thumb_prominent * 0.92)),
            thumb_up_vertical_min=max(0.1, min(0.45, thumb_up_vertical * 0.72)),
            thumb_down_vertical_min=max(0.1, min(0.45, thumb_down_vertical * 0.72)),
            open_palm_spread_min=max(1.05, min(2.4, open_palm_spread * 0.82)),
            open_palm_face_min=max(0.25, min(0.9, open_palm_face * 0.78)),
        )


class HandGestureDetector:
    def __init__(
        self,
        max_num_hands: int,
        min_detection_confidence: float,
        min_tracking_confidence: float,
        gesture_profile: GestureClassifierProfile | None = None,
    ) -> None:
        self._hands = mp.solutions.hands.Hands(
            model_complexity=1,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._drawing = mp.solutions.drawing_utils
        self._styles = mp.solutions.drawing_styles
        self._landmarks = mp.solutions.hands.HandLandmark
        self._connections = mp.solutions.hands.HAND_CONNECTIONS
        self._profile = gesture_profile or GestureClassifierProfile()

    def update_profile(self, gesture_profile: GestureClassifierProfile) -> None:
        self._profile = gesture_profile

    def process(self, frame: cv2.typing.MatLike) -> DetectionResult:
        mirrored_frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(mirrored_frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb_frame)
        gesture = GestureName.NONE

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            self._drawing.draw_landmarks(
                mirrored_frame,
                hand_landmarks,
                self._connections,
                self._styles.get_default_hand_landmarks_style(),
                self._styles.get_default_hand_connections_style(),
            )
            metrics = self._extract_metrics(hand_landmarks)
            gesture = self._classify(metrics)
        else:
            metrics = None

        return DetectionResult(gesture=gesture, annotated_frame=mirrored_frame, metrics=metrics)

    def close(self) -> None:
        self._hands.close()

    def _extract_metrics(self, hand_landmarks: mp.framework.formats.landmark_pb2.NormalizedLandmarkList) -> GestureMetrics:
        points = hand_landmarks.landmark
        wrist = points[self._landmarks.WRIST]
        thumb_tip = points[self._landmarks.THUMB_TIP]
        thumb_mcp = points[self._landmarks.THUMB_MCP]
        thumb_ip = points[self._landmarks.THUMB_IP]
        index_mcp = points[self._landmarks.INDEX_FINGER_MCP]
        middle_mcp = points[self._landmarks.MIDDLE_FINGER_MCP]
        pinky_mcp = points[self._landmarks.PINKY_MCP]

        index_extended = self._is_finger_extended(points, self._landmarks.INDEX_FINGER_TIP, self._landmarks.INDEX_FINGER_PIP, wrist)
        middle_extended = self._is_finger_extended(points, self._landmarks.MIDDLE_FINGER_TIP, self._landmarks.MIDDLE_FINGER_PIP, wrist)
        ring_extended = self._is_finger_extended(points, self._landmarks.RING_FINGER_TIP, self._landmarks.RING_FINGER_PIP, wrist)
        pinky_extended = self._is_finger_extended(points, self._landmarks.PINKY_TIP, self._landmarks.PINKY_PIP, wrist)
        extended_count = sum((index_extended, middle_extended, ring_extended, pinky_extended))
        folded_fingers = extended_count <= 2

        hand_scale = max(0.06, self._distance_2d(wrist, middle_mcp))
        thumb_distance = max(
            self._distance_2d(thumb_tip, index_mcp),
            self._distance_2d(thumb_tip, pinky_mcp),
        ) / hand_scale
        thumb_is_away = thumb_distance > 0.52
        thumb_is_extended = self._distance_2d(thumb_tip, thumb_mcp) > self._distance_2d(thumb_ip, thumb_mcp) * 1.1

        # Use relative movement along camera Y but allow diagonal hand pose (not strict vertical).
        thumb_vec_y = (thumb_tip.y - wrist.y) / hand_scale
        thumb_vs_index_y = (thumb_tip.y - index_mcp.y) / hand_scale
        palm_width = max(0.05, self._distance_2d(index_mcp, pinky_mcp))
        thumb_lateral = abs(thumb_tip.x - wrist.x) / palm_width
        thumb_far_enough = thumb_lateral > 0.2

        index_tip = points[self._landmarks.INDEX_FINGER_TIP]
        middle_tip = points[self._landmarks.MIDDLE_FINGER_TIP]
        ring_tip = points[self._landmarks.RING_FINGER_TIP]
        pinky_tip = points[self._landmarks.PINKY_TIP]
        palm_center_x = (wrist.x + index_mcp.x + middle_mcp.x + pinky_mcp.x) / 4.0
        palm_center_y = (wrist.y + index_mcp.y + middle_mcp.y + pinky_mcp.y) / 4.0
        palm_center = type(wrist)(x=palm_center_x, y=palm_center_y, z=0.0)
        tip_to_palm = [
            self._distance_2d(index_tip, palm_center),
            self._distance_2d(middle_tip, palm_center),
            self._distance_2d(ring_tip, palm_center),
            self._distance_2d(pinky_tip, palm_center),
        ]
        avg_tip_to_palm = sum(tip_to_palm) / len(tip_to_palm)
        thumb_tip_to_palm = self._distance_2d(thumb_tip, palm_center)
        fist_like = (
            extended_count == 0
            and not thumb_is_extended
            and avg_tip_to_palm < palm_width * 0.78
            and thumb_tip_to_palm < palm_width * 0.95
        )

        thumb_tip_to_index_tip = self._distance_2d(thumb_tip, index_tip) / hand_scale
        thumb_tip_to_middle_tip = self._distance_2d(thumb_tip, middle_tip) / hand_scale
        spread_ratio = (
            self._distance_2d(index_tip, middle_tip)
            + self._distance_2d(middle_tip, ring_tip)
            + self._distance_2d(ring_tip, pinky_tip)
            + self._distance_2d(index_tip, pinky_tip)
        ) / max(0.05, palm_width)
        palm_facing_score = self._palm_facing_score(wrist, index_mcp, pinky_mcp)

        return GestureMetrics(
            extended_count=extended_count,
            thumb_is_extended=thumb_is_extended,
            thumb_distance=thumb_distance,
            thumb_vec_y=thumb_vec_y,
            thumb_vs_index_y=thumb_vs_index_y,
            thumb_lateral=thumb_lateral,
            spread_ratio=spread_ratio,
            palm_facing_score=palm_facing_score,
            avg_tip_to_palm=avg_tip_to_palm,
            thumb_tip_to_palm=thumb_tip_to_palm,
            thumb_tip_to_index_tip=thumb_tip_to_index_tip,
            thumb_tip_to_middle_tip=thumb_tip_to_middle_tip,
        )

    def _classify(self, metrics: GestureMetrics) -> GestureName:
        profile = self._profile
        folded_fingers = metrics.extended_count <= 2
        fist_like = (
            metrics.extended_count == 0
            and not metrics.thumb_is_extended
            and metrics.avg_tip_to_palm < profile.thumb_lateral_min * 3.9
            and metrics.thumb_tip_to_palm < profile.thumb_lateral_min * 4.75
        )
        thumb_clear_of_fingers = (
            metrics.thumb_tip_to_index_tip > profile.thumb_clear_index_min
            and metrics.thumb_tip_to_middle_tip > profile.thumb_clear_middle_min
        )
        thumb_prominent = metrics.thumb_tip_to_palm > metrics.avg_tip_to_palm * profile.thumb_prominent_ratio

        if (
            not fist_like
            and folded_fingers
            and metrics.thumb_distance > profile.thumb_away_min
            and metrics.thumb_is_extended
            and metrics.thumb_lateral > profile.thumb_lateral_min
            and thumb_clear_of_fingers
            and thumb_prominent
            and (
                metrics.thumb_vec_y < -profile.thumb_up_vertical_min
                or metrics.thumb_vs_index_y < -profile.thumb_up_vertical_min
            )
        ):
            return GestureName.THUMBS_UP

        if (
            not fist_like
            and folded_fingers
            and metrics.thumb_distance > profile.thumb_away_min
            and metrics.thumb_is_extended
            and metrics.thumb_lateral > profile.thumb_lateral_min
            and thumb_clear_of_fingers
            and thumb_prominent
            and (
                metrics.thumb_vec_y > profile.thumb_down_vertical_min
                or metrics.thumb_vs_index_y > profile.thumb_down_vertical_min
            )
        ):
            return GestureName.THUMBS_DOWN

        open_palm = metrics.extended_count >= 3
        if (
            open_palm
            and metrics.spread_ratio > profile.open_palm_spread_min
            and metrics.palm_facing_score > profile.open_palm_face_min
        ):
            return GestureName.OPEN_PALM

        return GestureName.NONE

    @staticmethod
    def _distance_2d(a, b) -> float:
        return hypot(a.x - b.x, a.y - b.y)

    @staticmethod
    def _palm_facing_score(wrist, index_mcp, pinky_mcp) -> float:
        ax = index_mcp.x - wrist.x
        ay = index_mcp.y - wrist.y
        az = index_mcp.z - wrist.z
        bx = pinky_mcp.x - wrist.x
        by = pinky_mcp.y - wrist.y
        bz = pinky_mcp.z - wrist.z

        cross_x = ay * bz - az * by
        cross_y = az * bx - ax * bz
        cross_z = ax * by - ay * bx
        norm = sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z)
        if norm <= 1e-6:
            return 0.0
        return abs(cross_z) / norm

    @staticmethod
    def _is_finger_extended(points, tip_index, pip_index, wrist) -> bool:
        # Distance-to-wrist is more tolerant to hand roll/tilt than raw y-comparison.
        tip = points[tip_index]
        pip = points[pip_index]
        tip_wrist = hypot(tip.x - wrist.x, tip.y - wrist.y)
        pip_wrist = hypot(pip.x - wrist.x, pip.y - wrist.y)
        return tip_wrist > pip_wrist * 1.08
