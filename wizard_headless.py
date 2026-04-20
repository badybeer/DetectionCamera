#!/usr/bin/env python3
"""Headless wizard calibration for detection camera."""

import sys
import time
from pathlib import Path

print("Starting wizard_headless...", flush=True)

from detection_camera.gestures import HandGestureDetector, GestureName
print("Imported gestures", flush=True)

from detection_camera.config import load_settings
print("Imported config", flush=True)

from detection_camera.app import CalibrationWizard
print("Imported app", flush=True)

import cv2
print("Imported cv2", flush=True)

def run_wizard_headless():
    """Run calibration wizard with live camera feed but no visualization."""
    print("\n" + "="*60)
    print("DetectionCamera - Headless Wizard Calibration")
    print("="*60)
    print()
    
    settings = load_settings(Path("settings.json"))
    detector = HandGestureDetector(
        max_num_hands=settings.max_num_hands,
        min_detection_confidence=settings.min_detection_confidence,
        min_tracking_confidence=settings.min_tracking_confidence,
    )
    
    # Open camera with fallback - try index 0, then 1, 2
    camera = None
    for attempt_idx in [0, 1, 2]:
        print(f"Attempting camera index {attempt_idx}...", end=" ", flush=True)
        cam = cv2.VideoCapture(attempt_idx)
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if cam.isOpened():
            ret, frame = cam.read()
            if ret and frame is not None:
                print("✓ OK")
                camera = cam
                break
            else:
                print("✗ (can't read)")
                cam.release()
        else:
            print("✗ (not available)")
    
    if camera is None:
        detector.close()
        print("\nERROR: Could not open webcam!")
        sys.exit(1)
    
    wizard = CalibrationWizard()
    
    print("\n" + "-"*60)
    print("Instructions:")
    print("-"*60)
    print("1. When prompted, show the gesture to the camera")
    print("2. Hold the gesture steadily for ~1.2 seconds")
    print("3. Repeat for all 3 samples of each gesture")
    print("4. Close the window when done")
    print()
    
    wizard.start()
    last_gesture = GestureName.NONE
    frame_count = 0
    no_detection_count = 0
    
    try:
        while wizard.active:
            success, frame = camera.read()
            if not success:
                print("ERROR: Failed to read frame")
                break
            
            frame_count += 1
            detection = detector.process(frame)
            current_time = time.monotonic()
            
            # Log gesture changes
            if detection.gesture != last_gesture:
                print(f"[Frame {frame_count}] Gesture detected: {detection.gesture.value}")
                last_gesture = detection.gesture
                no_detection_count = 0
            elif detection.gesture == GestureName.NONE:
                no_detection_count += 1
                if no_detection_count % 30 == 0:  # Log every 30 frames of NONE
                    print(f"[Frame {frame_count}] Still no gesture detected...")
            
            # Update wizard
            msg = wizard.update(detection.gesture, current_time)
            if msg:
                print(f">>> {msg}")
            
            # Show progress
            expected = wizard.expected_gesture()
            progress = int(wizard.expected_progress() * 100)
            if frame_count % 10 == 0:  # Every 10 frames
                if expected:
                    print(f"  Current: {detection.gesture.value:12} | "
                          f"Expected: {expected.value:12} | "
                          f"Progress: {progress}%")
            
            # Small delay to avoid CPU thrashing
            time.sleep(0.01)
        
        print(f"\n✓ Calibration completed after {frame_count} frames")
        
        if wizard.suggested_hold_seconds:
            print(f"\nSuggested timing:")
            print(f"  hold_seconds: {wizard.suggested_hold_seconds:.2f}s")
            print(f"  cooldown_seconds: {wizard.suggested_cooldown_seconds:.2f}s")
            
            # Option to save
            response = input("\nSave these settings? (y/n): ").strip().lower()
            if response == 'y':
                settings.hold_seconds = wizard.suggested_hold_seconds
                settings.cooldown_seconds = wizard.suggested_cooldown_seconds
                from detection_camera.config import save_timing_settings
                save_timing_settings(
                    Path("settings.json"),
                    wizard.suggested_hold_seconds,
                    wizard.suggested_cooldown_seconds,
                )
                print("✓ Settings saved!")
    
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_wizard_headless()
