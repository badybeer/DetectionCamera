#!/usr/bin/env python3
"""Test webcam availability and camera indices."""

import cv2

print("Testing webcam access...")

# Try indices 0-5
for idx in range(6):
    cap = cv2.VideoCapture(idx)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✓ Camera {idx}: OK ({frame.shape[1]}x{frame.shape[0]})")
        else:
            print(f"✗ Camera {idx}: Opened but can't read frame")
        cap.release()
    else:
        print(f"✗ Camera {idx}: Not available")

print("\nDone.")
