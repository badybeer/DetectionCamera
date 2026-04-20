from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class AppSettings:
    camera_index: int = 0  # Use index 0 for default camera
    max_num_hands: int = 1
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    hold_seconds: float = 0.8
    cooldown_seconds: float = 1.5
    gesture_profile: dict[str, float] = field(default_factory=dict)
    gesture_actions: dict[str, str] = field(
        default_factory=lambda: {
            "thumbs_up": "key:enter",
            "thumbs_down": "key:esc",
            "open_palm": "switch_window",
        }
    )
    target_window_keywords: tuple[str, str] = field(
        default_factory=lambda: ("Visual Studio Code", "Windsurf")
    )


def load_settings(config_path: str | Path = "settings.json") -> AppSettings:
    settings = AppSettings()
    path = Path(config_path)

    if not path.exists():
        return settings

    data = json.loads(path.read_text(encoding="utf-8"))

    if "camera_index" in data:
        settings.camera_index = int(data["camera_index"])
    if "max_num_hands" in data:
        settings.max_num_hands = int(data["max_num_hands"])
    if "min_detection_confidence" in data:
        settings.min_detection_confidence = float(data["min_detection_confidence"])
    if "min_tracking_confidence" in data:
        settings.min_tracking_confidence = float(data["min_tracking_confidence"])
    if "hold_seconds" in data:
        settings.hold_seconds = float(data["hold_seconds"])
    if "cooldown_seconds" in data:
        settings.cooldown_seconds = float(data["cooldown_seconds"])
    gesture_profile = data.get("gesture_profile")
    if isinstance(gesture_profile, dict):
        settings.gesture_profile = {
            str(key): float(value)
            for key, value in gesture_profile.items()
            if isinstance(value, (int, float))
        }

    gesture_actions = data.get("gesture_actions")
    if isinstance(gesture_actions, dict):
        settings.gesture_actions = {
            str(gesture): str(action)
            for gesture, action in gesture_actions.items()
        }

    target_window_keywords = data.get("target_window_keywords")
    if isinstance(target_window_keywords, list):
        settings.target_window_keywords = tuple(str(item) for item in target_window_keywords)

    return settings


def save_timing_settings(
    hold_seconds: float,
    cooldown_seconds: float,
    config_path: str | Path = "settings.json",
) -> None:
    _update_settings_file(
        {
            "hold_seconds": round(float(hold_seconds), 3),
            "cooldown_seconds": round(float(cooldown_seconds), 3),
        },
        config_path,
    )


def save_gesture_profile(
    gesture_profile: dict[str, float],
    config_path: str | Path = "settings.json",
) -> None:
    _update_settings_file(
        {
            "gesture_profile": {
                str(key): round(float(value), 4)
                for key, value in gesture_profile.items()
            }
        },
        config_path,
    )


def _update_settings_file(
    updates: dict[str, object],
    config_path: str | Path = "settings.json",
) -> None:
    path = Path(config_path)
    data: dict[str, object] = {}

    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except json.JSONDecodeError:
            data = {}

    data.update(updates)

    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
