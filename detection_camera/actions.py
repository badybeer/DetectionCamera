from __future__ import annotations

import time

import pyautogui
import pygetwindow as gw

from detection_camera.config import AppSettings
from detection_camera.gestures import GestureName


class ActionExecutor:
    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._last_switch_time = 0.0

    def perform(self, gesture: GestureName) -> str:
        action = self._settings.gesture_actions.get(gesture.value, "none")

        try:
            return self._perform_action(action)
        except Exception as exc:
            # Never let window automation exceptions crash the main loop.
            return f"Action failed: {exc.__class__.__name__}"

    def _perform_action(self, action: str) -> str:

        if action == "none":
            return "No action"

        if action == "switch_window":
            return self._switch_between_apps()

        if action == "ide:approve":
            return self._perform_ide_approve()

        if action == "ide:deny":
            return self._perform_ide_deny()

        if action.startswith("key:"):
            return self._press_key_spec(action.removeprefix("key:"))

        return f"Unknown action: {action}"

    def _press_key_spec(self, key_spec: str) -> str:
        keys = [part.strip() for part in key_spec.split("+") if part.strip()]
        if not keys:
            return "Invalid key mapping"

        if len(keys) == 1:
            pyautogui.press(keys[0])
            return f"Pressed {keys[0]}"

        pyautogui.hotkey(*keys)
        return f"Pressed {'+'.join(keys)}"

    def _perform_ide_approve(self) -> str:
        """Send approve signal to the active IDE."""
        focused_window = self._ensure_target_window_focused()
        if focused_window is None:
            return "No VS Code or Windsurf window found"

        time.sleep(0.12)
        
        # Detect which IDE is active and send appropriate shortcut
        window_title = focused_window.title.lower()
        if "windsurf" in window_title:
            self._press_key_spec("alt+enter")
            return f"Approved in {focused_window.title} (Alt+Enter)"
        else:  # VS Code and fallback
            self._press_key_spec("ctrl+enter")
            return f"Approved in {focused_window.title} (Ctrl+Enter)"

    def _perform_ide_deny(self) -> str:
        """Send deny signal to the active IDE."""
        focused_window = self._ensure_target_window_focused()
        if focused_window is None:
            return "No VS Code or Windsurf window found"

        time.sleep(0.12)
        
        # Detect which IDE is active and send appropriate shortcut
        window_title = focused_window.title.lower()
        if "windsurf" in window_title:
            self._press_key_spec("ctrl+enter")
            return f"Denied in {focused_window.title} (Ctrl+Enter)"
        else:  # VS Code and fallback
            self._press_key_spec("ctrl+alt+enter")
            return f"Denied in {focused_window.title} (Ctrl+Alt+Enter)"

    def _perform_ide_key(self, key_spec: str, verb: str) -> str:
        focused_window = self._ensure_target_window_focused()
        if focused_window is None:
            return "No VS Code or Windsurf window found"

        # Small settle time after activation avoids lost keypresses on Windows.
        time.sleep(0.12)
        self._press_key_spec(key_spec)
        return f"{verb} in {focused_window.title}"

    def _switch_between_apps(self) -> str:
        now = time.monotonic()
        if now - self._last_switch_time < 0.5:
            return "Switch ignored"

        self._last_switch_time = now
        windows = self._find_target_windows()
        if not windows:
            return "No VS Code or Windsurf window found"

        active_window = gw.getActiveWindow()
        active_title = active_window.title.lower() if active_window and active_window.title else ""

        for window in windows:
            if window.title and window.title.lower() != active_title:
                if self._safe_activate_window(window):
                    return f"Activated {window.title}"

        if self._safe_activate_window(windows[0]):
            return f"Activated {windows[0].title}"
        return "Switch failed"

    def _ensure_target_window_focused(self) -> gw.Win32Window | None:
        windows = self._find_target_windows()
        if not windows:
            return None

        active_window = gw.getActiveWindow()
        active_title = active_window.title.lower() if active_window and active_window.title else ""

        for window in windows:
            if window.title and window.title.lower() == active_title:
                return window

        target = windows[0]
        if self._safe_activate_window(target):
            return target
        return None

    def _safe_activate_window(self, window: gw.Win32Window) -> bool:
        try:
            window.activate()
            return True
        except Exception:
            # Some Windows builds throw inconsistent activation errors.
            try:
                if hasattr(window, "isMinimized") and window.isMinimized:
                    window.restore()
                window.activate()
                return True
            except Exception:
                return False

    def _find_target_windows(self) -> list[gw.Win32Window]:
        matches: list[gw.Win32Window] = []
        seen_titles: set[str] = set()

        for keyword in self._settings.target_window_keywords:
            for window in gw.getWindowsWithTitle(keyword):
                title = window.title.strip()
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                matches.append(window)

        return matches
