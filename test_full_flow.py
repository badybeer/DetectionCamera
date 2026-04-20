#!/usr/bin/env python3
"""Test gesture detection and app flow without needing OpenCV window."""

import time
from detection_camera.app import CalibrationWizard, GestureStabilizer, GestureHistory
from detection_camera.gestures import GestureName

def test_full_flow():
    """Simulate full app flow with gesture simulation."""
    print("\n=== Full App Flow Test ===\n")
    
    wizard = CalibrationWizard()
    stabilizer = GestureStabilizer(hold_seconds=0.8, cooldown_seconds=1.5)
    history = GestureHistory()
    
    # Test 1: Wizard with real gestures (should work)
    print("Test 1: Wizard with simulated THUMBS_UP")
    wizard.start()
    print(f"  Expected gesture: {wizard.expected_gesture().value}")
    print(f"  Progress: {int(wizard.expected_progress() * 100)}%")
    
    now = time.monotonic()
    result = wizard.update(GestureName.THUMBS_UP, now)
    print(f"  After 1st update: {result}")
    
    # Move time forward to reach duration_target
    now += wizard.duration_target + 0.1
    result = wizard.update(GestureName.THUMBS_UP, now)
    print(f"  After hold: {result}")
    print(f"  Progress: {int(wizard.expected_progress() * 100)}%\n")
    
    # Test 2: Stabilizer trigger
    print("Test 2: Gesture stabilizer trigger")
    now = time.monotonic()
    
    # Show THUMBS_DOWN
    print(f"  Detected: THUMBS_DOWN")
    status = "standby"
    for i in range(10):
        confirmed = stabilizer.update(GestureName.THUMBS_DOWN, now)
        prog = int(stabilizer.progress(now) * 100)
        cooldown = stabilizer.cooldown_remaining(now)
        print(f"    Frame {i}: progress={prog}% confirmed={confirmed}")
        now += 0.1
        if confirmed:
            status = "GESTURE TRIGGERED!"
            break
    
    print(f"  Result: {status}\n")
    
    # Test 3: Gesture history
    print("Test 3: Gesture history tracking")
    for gesture in [GestureName.THUMBS_UP, GestureName.THUMBS_UP, GestureName.OPEN_PALM]:
        history.push(gesture)
    
    print(f"  Tracked 3 gestures:")
    for gesture in [GestureName.THUMBS_UP, GestureName.THUMBS_DOWN, GestureName.OPEN_PALM]:
        ratio = history.ratio(gesture)
        print(f"    {gesture.value}: {int(ratio * 100)}%\n")

if __name__ == "__main__":
    test_full_flow()
