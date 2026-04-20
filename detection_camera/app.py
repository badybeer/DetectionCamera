from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import sys
import time
from pathlib import Path

# Disable stdout buffering for real-time logging
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

import cv2

from detection_camera.actions import ActionExecutor
from detection_camera.config import load_settings, save_gesture_profile, save_timing_settings
from detection_camera.gestures import (
    GestureClassifierProfile,
    GestureMetrics,
    GestureName,
    HandGestureDetector,
)


@dataclass(slots=True)
class GestureStabilizer:
    hold_seconds: float
    cooldown_seconds: float
    current_gesture: GestureName = GestureName.NONE
    gesture_started_at: float = 0.0
    cooldown_until: float = 0.0

    def update(self, gesture: GestureName, now: float) -> GestureName | None:
        if now < self.cooldown_until:
            return None

        if gesture == GestureName.NONE:
            self.current_gesture = GestureName.NONE
            self.gesture_started_at = 0.0
            return None

        if gesture != self.current_gesture:
            self.current_gesture = gesture
            self.gesture_started_at = now
            return None

        if self.gesture_started_at and (now - self.gesture_started_at) >= self.hold_seconds:
            self.cooldown_until = now + self.cooldown_seconds
            self.current_gesture = GestureName.NONE
            self.gesture_started_at = 0.0
            return gesture

        return None

    def progress(self, now: float) -> float:
        if self.current_gesture == GestureName.NONE or self.gesture_started_at <= 0.0:
            return 0.0
        return min(1.0, max(0.0, (now - self.gesture_started_at) / max(self.hold_seconds, 0.001)))

    def cooldown_remaining(self, now: float) -> float:
        return max(0.0, self.cooldown_until - now)


@dataclass(slots=True)
class GestureHistory:
    maxlen: int = 120
    _items: deque[GestureName] = field(default_factory=lambda: deque(maxlen=120))

    def push(self, gesture: GestureName) -> None:
        self._items.append(gesture)

    def ratio(self, gesture: GestureName) -> float:
        if not self._items:
            return 0.0
        count = sum(1 for item in self._items if item == gesture)
        return count / len(self._items)


@dataclass(slots=True)
class ActionHistory:
    maxlen: int = 6
    _items: deque[str] = field(default_factory=lambda: deque(maxlen=6))

    def push(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self._items.appendleft(f"{stamp}  {text}")

    def items(self) -> list[str]:
        return list(self._items)


@dataclass(slots=True)
class CalibrationWizard:
    duration_target: float = 0.8
    drop_tolerance_seconds: float = 0.25
    sample_slots: int = 3
    active: bool = False
    _sequence: tuple[GestureName, ...] = (
        GestureName.THUMBS_UP,
        GestureName.THUMBS_DOWN,
        GestureName.OPEN_PALM,
    )
    _sequence_index: int = 0
    _samples: dict[GestureName, list[float]] = field(
        default_factory=lambda: {
            GestureName.THUMBS_UP: [],
            GestureName.THUMBS_DOWN: [],
            GestureName.OPEN_PALM: [],
        }
    )
    _hold_started_at: float = 0.0
    _last_logged_at: float = 0.0
    _last_update_at: float = 0.0
    _matched_duration: float = 0.0
    _drop_duration: float = 0.0
    suggested_hold_seconds: float | None = None
    suggested_cooldown_seconds: float | None = None

    def start(self) -> str:
        self.active = True
        self._sequence_index = 0
        self._hold_started_at = 0.0
        self._last_logged_at = 0.0
        self._last_update_at = 0.0
        self._matched_duration = 0.0
        self._drop_duration = 0.0
        self.suggested_hold_seconds = None
        self.suggested_cooldown_seconds = None
        for key in self._samples:
            self._samples[key].clear()
        msg = "Wizard started: show thumbs_up"
        print(f"\n>>> {msg}")
        return msg

    def stop(self) -> str:
        msg = "Wizard stopped"
        self.active = False
        print(f">>> {msg}")
        return msg

    def expected_gesture(self) -> GestureName | None:
        if not self.active or self._sequence_index >= len(self._sequence):
            return None
        return self._sequence[self._sequence_index]

    def expected_progress(self) -> float:
        expected = self.expected_gesture()
        if expected is None:
            return 1.0
        captured = len(self._samples[expected])
        return captured / self.sample_slots

    def update(self, gesture: GestureName, now: float) -> str | None:
        if not self.active:
            return None

        expected = self.expected_gesture()
        if expected is None:
            return self._finish()

        if self._last_update_at <= 0.0:
            self._last_update_at = now
            return None

        dt = max(0.0, now - self._last_update_at)
        self._last_update_at = now

        if gesture == expected:
            self._matched_duration += dt
            self._drop_duration = 0.0
        else:
            self._drop_duration += dt
            if self._drop_duration > self.drop_tolerance_seconds:
                self._matched_duration = 0.0

        if self._matched_duration >= self.duration_target:
            held_duration = self._matched_duration
            self._samples[expected].append(held_duration)
            sample_count = len(self._samples[expected])
            msg = f"Wizard: captured {expected.value} sample {sample_count}/{self.sample_slots}"
            print(f">>> {msg}")
            self._matched_duration = 0.0
            self._drop_duration = 0.0

            if sample_count >= self.sample_slots:
                self._sequence_index += 1
                self._hold_started_at = 0.0
                self._last_update_at = 0.0
                next_gesture = self.expected_gesture()
                if next_gesture is None:
                    return self._finish()
                msg = f"Wizard: {expected.value} done, now show {next_gesture.value}"
                print(f">>> {msg}")
                return msg
            return msg

        return None

    def _finish(self) -> str:
        self.active = False
        all_samples: list[float] = []
        for values in self._samples.values():
            all_samples.extend(values)

        if not all_samples:
            msg = "Wizard finished with no samples"
            print(f">>> {msg}")
            return msg

        all_samples.sort()
        median_sample = all_samples[len(all_samples) // 2]
        hold = min(1.6, max(0.35, median_sample * 0.65))
        cooldown = min(3.5, max(0.6, hold * 1.6))

        self.suggested_hold_seconds = round(hold, 2)
        self.suggested_cooldown_seconds = round(cooldown, 2)
        msg = (
            f"Wizard finished. Suggested hold={self.suggested_hold_seconds:.2f}s cooldown={self.suggested_cooldown_seconds:.2f}s. "
            "Press a to apply and save."
        )
        print(f">>> {msg}")
        return msg


@dataclass(slots=True)
class GestureProfileCalibrator:
    capture_seconds: float = 1.4
    active: bool = False
    _sequence: tuple[GestureName, ...] = (
        GestureName.OPEN_PALM,
        GestureName.THUMBS_UP,
        GestureName.THUMBS_DOWN,
    )
    _sequence_index: int = 0
    _capture_started_at: float = 0.0
    _samples: dict[GestureName, list[GestureMetrics]] = field(
        default_factory=lambda: {
            GestureName.OPEN_PALM: [],
            GestureName.THUMBS_UP: [],
            GestureName.THUMBS_DOWN: [],
        }
    )
    _completed_profile: GestureClassifierProfile | None = None

    def start(self) -> str:
        self.active = True
        self._sequence_index = 0
        self._capture_started_at = 0.0
        self._completed_profile = None
        for key in self._samples:
            self._samples[key].clear()
        return "Gesture calibration: show open_palm"

    def stop(self) -> str:
        self.active = False
        self._capture_started_at = 0.0
        return "Gesture calibration stopped"

    def expected_gesture(self) -> GestureName | None:
        if not self.active or self._sequence_index >= len(self._sequence):
            return None
        return self._sequence[self._sequence_index]

    def progress(self, now: float) -> float:
        if self._capture_started_at <= 0.0:
            return 0.0
        return min(1.0, max(0.0, (now - self._capture_started_at) / self.capture_seconds))

    def update(self, metrics: GestureMetrics | None, now: float) -> str | None:
        if not self.active:
            return None

        expected = self.expected_gesture()
        if expected is None:
            return self._finish()

        if metrics is None:
            self._capture_started_at = 0.0
            return None

        if self._capture_started_at <= 0.0:
            self._capture_started_at = now
            self._samples[expected].clear()

        self._samples[expected].append(metrics)

        if (now - self._capture_started_at) < self.capture_seconds:
            return None

        self._sequence_index += 1
        self._capture_started_at = 0.0

        next_gesture = self.expected_gesture()
        if next_gesture is None:
            return self._finish()
        return f"Gesture calibration: now show {next_gesture.value}"

    def consume_completed_profile(self) -> GestureClassifierProfile | None:
        profile = self._completed_profile
        self._completed_profile = None
        return profile

    def _finish(self) -> str:
        self.active = False
        self._completed_profile = GestureClassifierProfile.calibrated_from_samples(self._samples)
        return "Gesture calibration finished and applied"


def run() -> None:
    settings = load_settings(Path("settings.json"))
    gesture_profile = (
        GestureClassifierProfile.from_dict(settings.gesture_profile)
        if settings.gesture_profile
        else None
    )
    detector = HandGestureDetector(
        max_num_hands=settings.max_num_hands,
        min_detection_confidence=settings.min_detection_confidence,
        min_tracking_confidence=settings.min_tracking_confidence,
        gesture_profile=gesture_profile,
    )
    actions = ActionExecutor(settings)
    stabilizer = GestureStabilizer(
        hold_seconds=settings.hold_seconds,
        cooldown_seconds=settings.cooldown_seconds,
    )
    history = GestureHistory()
    action_history = ActionHistory()
    wizard = CalibrationWizard()
    profile_calibrator = GestureProfileCalibrator()

    # Try to open camera with fallback
    camera = None
    candidate_indices = list(dict.fromkeys([settings.camera_index, 0, 1, 2]))

    def _try_open_camera(index: int) -> cv2.VideoCapture | None:
        # Prefer DirectShow on Windows for better stability with USB webcams.
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]

        for backend in backends:
            cam = cv2.VideoCapture(index, backend)
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cam.isOpened():
                cam.release()
                continue

            # Warm-up reads: some cameras fail on first frames right after open.
            for _ in range(20):
                ret, test_frame = cam.read()
                if ret and test_frame is not None:
                    return cam
                time.sleep(0.03)

            cam.release()

        return None

    for attempt_idx in candidate_indices:
        print(f"Attempting to open camera with index {attempt_idx}...")
        cam = _try_open_camera(attempt_idx)
        if cam is not None:
            print(f"✓ Successfully opened camera at index {attempt_idx}")
            camera = cam
            break
        print(f"✗ Camera not available at index {attempt_idx}")

    if camera is None:
        detector.close()
        raise RuntimeError(
            "Could not open any webcam. "
            "Check that a camera is connected and no other app is using it."
        )

    status_text = "Ready"
    calibration_mode = True
    last_confirmed_text = ""
    last_confirmed_until = 0.0
    last_logged_gesture = GestureName.NONE
    frame_count = 0

    try:
        while True:
            frame_count += 1
            success, frame = camera.read()
            if not success:
                status_text = "Camera read failed"
                break

            detection = detector.process(frame)
            current_time = time.monotonic()
            
            # Log gesture changes for debugging
            if detection.gesture != last_logged_gesture or (wizard.active and frame_count % 10 == 0):
                print(f"[Frame {frame_count}] Gesture: {detection.gesture.value}")
                last_logged_gesture = detection.gesture
            
            history.push(detection.gesture)

            profile_message = profile_calibrator.update(detection.metrics, current_time)
            if profile_message:
                status_text = profile_message

            completed_profile = profile_calibrator.consume_completed_profile()
            if completed_profile is not None:
                detector.update_profile(completed_profile)
                save_gesture_profile(completed_profile.to_dict(), Path("settings.json"))
                status_text = "Gesture profile calibrated and saved"

            wizard_message = wizard.update(detection.gesture, current_time)
            if wizard_message:
                status_text = wizard_message

            confirmed_gesture = stabilizer.update(detection.gesture, current_time)

            if confirmed_gesture is not None and not wizard.active and not profile_calibrator.active:
                status_text = actions.perform(confirmed_gesture)
                action_history.push(status_text)
                last_confirmed_text = confirmed_gesture.value
                last_confirmed_until = current_time + 1.5

            _draw_overlay(
                frame=detection.annotated_frame,
                gesture=detection.gesture,
                status_text=status_text,
                hold_seconds=stabilizer.hold_seconds,
                cooldown_seconds=stabilizer.cooldown_seconds,
                progress=stabilizer.progress(current_time),
                cooldown_remaining=stabilizer.cooldown_remaining(current_time),
                calibration_mode=calibration_mode,
                history=history,
                action_history=action_history,
                wizard=wizard,
                profile_calibrator=profile_calibrator,
                confirmed_gesture_text=(
                    last_confirmed_text if current_time < last_confirmed_until else ""
                ),
            )
            cv2.imshow("DetectionCamera", detection.annotated_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("c"):
                calibration_mode = not calibration_mode
                status_text = f"Calibration {'on' if calibration_mode else 'off'}"
            if key == ord("w"):
                status_text = wizard.start() if not wizard.active else wizard.stop()
            if key == ord("k"):
                status_text = (
                    profile_calibrator.start()
                    if not profile_calibrator.active
                    else profile_calibrator.stop()
                )
            if key == ord("["):
                stabilizer.hold_seconds = max(0.2, stabilizer.hold_seconds - 0.1)
                status_text = f"Hold {stabilizer.hold_seconds:.2f}s"
            if key == ord("]"):
                stabilizer.hold_seconds = min(3.0, stabilizer.hold_seconds + 0.1)
                status_text = f"Hold {stabilizer.hold_seconds:.2f}s"
            if key == ord("-"):
                stabilizer.cooldown_seconds = max(0.1, stabilizer.cooldown_seconds - 0.1)
                status_text = f"Cooldown {stabilizer.cooldown_seconds:.2f}s"
            if key == ord("="):
                stabilizer.cooldown_seconds = min(5.0, stabilizer.cooldown_seconds + 0.1)
                status_text = f"Cooldown {stabilizer.cooldown_seconds:.2f}s"
            if key == ord("s"):
                save_timing_settings(
                    hold_seconds=stabilizer.hold_seconds,
                    cooldown_seconds=stabilizer.cooldown_seconds,
                    config_path=Path("settings.json"),
                )
                status_text = "Saved timing to settings.json"
            if key == ord("a") and wizard.suggested_hold_seconds is not None and wizard.suggested_cooldown_seconds is not None:
                stabilizer.hold_seconds = wizard.suggested_hold_seconds
                stabilizer.cooldown_seconds = wizard.suggested_cooldown_seconds
                save_timing_settings(
                    hold_seconds=stabilizer.hold_seconds,
                    cooldown_seconds=stabilizer.cooldown_seconds,
                    config_path=Path("settings.json"),
                )
                status_text = "Applied wizard timings and saved"
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


def _draw_overlay(
    frame,
    gesture: GestureName,
    status_text: str,
    hold_seconds: float,
    cooldown_seconds: float,
    progress: float,
    cooldown_remaining: float,
    calibration_mode: bool,
    history: GestureHistory,
    action_history: ActionHistory,
    wizard: CalibrationWizard,
    profile_calibrator: GestureProfileCalibrator,
    confirmed_gesture_text: str,
) -> None:
    frame_h, frame_w = frame.shape[:2]
    border_color = {
        GestureName.NONE: (70, 70, 70),
        GestureName.THUMBS_UP: (80, 210, 90),
        GestureName.THUMBS_DOWN: (60, 110, 240),
        GestureName.OPEN_PALM: (40, 200, 220),
    }[gesture]
    cv2.rectangle(frame, (6, 6), (frame_w - 6, frame_h - 6), border_color, thickness=3)

    cv2.rectangle(frame, (12, 12), (690, 205), (18, 18, 18), thickness=-1)
    cv2.putText(
        frame,
        f"Gesture: {gesture.value}",
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    status_display = status_text[:50] if len(status_text) > 50 else status_text
    cv2.putText(
        frame,
        f"Status: {status_display}",
        (24, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if confirmed_gesture_text:
        cv2.putText(
            frame,
            f"Confirmed: {confirmed_gesture_text}",
            (24, 182),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (120, 255, 120),
            2,
            cv2.LINE_AA,
        )

    gesture_badge = gesture.value.upper()
    cv2.putText(
        frame,
        gesture_badge,
        (frame_w // 2 - 140, 40),
        cv2.FONT_HERSHEY_DUPLEX,
        0.9,
        border_color,
        2,
        cv2.LINE_AA,
    )

    bar_x, bar_y, bar_w, bar_h = 24, 96, 260, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 70), 1)
    fill_w = int(bar_w * progress)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 180, 255), -1)
    cv2.putText(
        frame,
        f"Hold progress: {int(progress * 100)}%",
        (24, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Cooldown left: {cooldown_remaining:.2f}s",
        (24, 152),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    _draw_history_panel(frame, history)
    _draw_action_panel(frame, action_history)

    if calibration_mode:
        cv2.putText(
            frame,
            f"Calibrate: [/] hold={hold_seconds:.2f}s  -/= cooldown={cooldown_seconds:.2f}s  s=save  c=toggle",
            (300, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (130, 255, 130),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Wizard: w timing wizard  k gesture calibration  a apply suggestion",
            (300, 152),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (130, 255, 130),
            1,
            cv2.LINE_AA,
        )

    if profile_calibrator.active:
        expected = profile_calibrator.expected_gesture()
        expected_text = expected.value if expected is not None else "done"
        cv2.rectangle(frame, (12, frame_h - 156), (560, frame_h - 92), (28, 24, 50), -1)
        cv2.putText(
            frame,
            f"Gesture calibration: {expected_text}",
            (24, frame_h - 128),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (210, 190, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Hold steady: {int(profile_calibrator.progress(time.monotonic()) * 100)}%",
            (24, frame_h - 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (210, 190, 255),
            1,
            cv2.LINE_AA,
        )

    if wizard.active:
        expected = wizard.expected_gesture()
        expected_text = expected.value if expected is not None else "done"
        cv2.rectangle(frame, (12, frame_h - 80), (560, frame_h - 12), (20, 40, 20), -1)
        cv2.putText(
            frame,
            f"Wizard target: {expected_text}",
            (24, frame_h - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (180, 255, 180),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Wizard progress: {int(wizard.expected_progress() * 100)}%",
            (24, frame_h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (180, 255, 180),
            1,
            cv2.LINE_AA,
        )


def _draw_history_panel(frame, history: GestureHistory) -> None:
    panel_x = frame.shape[1] - 300
    panel_y = 12
    panel_w = 280
    panel_h = 150
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (18, 18, 18), -1)
    cv2.putText(
        frame,
        "Detection history",
        (panel_x + 12, panel_y + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    rows = [
        (GestureName.THUMBS_UP, (80, 210, 90)),
        (GestureName.THUMBS_DOWN, (60, 110, 240)),
        (GestureName.OPEN_PALM, (40, 200, 220)),
    ]

    for idx, (gesture, color) in enumerate(rows):
        y = panel_y + 44 + idx * 34
        ratio = history.ratio(gesture)
        cv2.putText(
            frame,
            gesture.value,
            (panel_x + 12, y + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        bar_x = panel_x + 112
        bar_w = 150
        bar_h = 16
        cv2.rectangle(frame, (bar_x, y), (bar_x + bar_w, y + bar_h), (70, 70, 70), 1)
        fill_w = int(bar_w * ratio)
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, y), (bar_x + fill_w, y + bar_h), color, -1)
        cv2.putText(
            frame,
            f"{int(ratio * 100)}%",
            (bar_x + bar_w + 8, y + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )


def _draw_action_panel(frame, action_history: ActionHistory) -> None:
    panel_x = frame.shape[1] - 300
    panel_y = 170
    panel_w = 280
    panel_h = 170
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (18, 18, 18), -1)
    cv2.putText(
        frame,
        "Action log",
        (panel_x + 12, panel_y + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    entries = action_history.items()
    if not entries:
        cv2.putText(
            frame,
            "No actions yet",
            (panel_x + 12, panel_y + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        return

    for idx, entry in enumerate(entries[:6]):
        y = panel_y + 48 + idx * 20
        text = entry[:44]
        lowered = entry.lower()
        if "approved" in lowered:
            color = (90, 220, 90)
        elif "denied" in lowered or "deny" in lowered:
            color = (90, 90, 240)
        elif "activated" in lowered or "switch" in lowered:
            color = (240, 190, 80)
        else:
            color = (210, 210, 210)
        cv2.putText(
            frame,
            text,
            (panel_x + 12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            color,
            1,
            cv2.LINE_AA,
        )