#!/usr/bin/env python3
"""Scan available camera indices."""

import cv2

print("Scanning for available cameras...\n")

for idx in range(-1, 10):
    print(f"Index {idx:2d}: ", end="", flush=True)
    try:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                print(f"✓ OK ({w}x{h})")
            else:
                print("✗ (opened but can't read)")
            cap.release()
        else:
            print("✗ (not available)")
    except Exception as e:
        print(f"✗ (error: {e})")

print("\nDone.")
