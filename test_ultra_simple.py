#!/usr/bin/env python3
"""Ultra-simple test to check detection."""

print("1. Starting test", flush=True)

print("2. Importing gestures module...", flush=True)
from detection_camera.gestures import HandGestureDetector, GestureName
print("   OK", flush=True)

print("3. Creating detector...", flush=True)
detector = HandGestureDetector(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)
print("   OK", flush=True)

print("4. Importing opencv...", flush=True)
import cv2
print("   OK", flush=True)

print("5. Opening camera with index 0...", flush=True)
camera = cv2.VideoCapture(0)
if camera.isOpened():
    print("   OK - camera opened", flush=True)
else:
    print("   FAILED - camera not opened", flush=True)
    exit(1)

print("6. Reading frame...", flush=True)
success, frame = camera.read()
if success:
    print(f"   OK - frame shape: {frame.shape}", flush=True)
else:
    print("   FAILED - can't read frame", flush=True)
    exit(1)

print("7. Processing frame...", flush=True)
detection = detector.process(frame)
print(f"   OK - detected gesture: {detection.gesture.value}", flush=True)

print("8. Test complete!", flush=True)

camera.release()
detector.close()
cv2.destroyAllWindows()
