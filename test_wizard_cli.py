#!/usr/bin/env python3
"""CLI tool to test calibration wizard in headless mode."""

import time
from detection_camera.app import CalibrationWizard
from detection_camera.gestures import GestureName

def simulate_wizard_test():
    """Simulate user showing gestures for calibration."""
    print("\n=== Wizard Headless Test ===\n")
    
    wizard = CalibrationWizard()
    print("Starting wizard...")
    msg = wizard.start()
    print(f"  {msg}\n")
    
    now = time.monotonic()
    
    # Simulate each gesture
    for gesture_idx, gesture in enumerate([
        GestureName.THUMBS_UP,
        GestureName.THUMBS_DOWN,
        GestureName.OPEN_PALM,
    ]):
        print(f"\n--- Simulating {gesture.value} ({gesture_idx + 1}/3) ---")
        
        for sample in range(3):
            print(f"  Sample {sample + 1}/3:")
            
            # Simulate holding gesture for duration_target seconds
            hold_duration = wizard.duration_target + 0.1
            hold_end = now + hold_duration
            
            # Send gesture to wizard every 0.05 sec
            while now < hold_end:
                msg = wizard.update(gesture, now)
                if msg:
                    print(f"    {msg}")
                
                now += 0.05
            
            # Break between samples
            now += 0.5
    
    # Finish wizard
    print("\n--- Finishing wizard ---")
    finish_msg = wizard._finish()
    print(f"  {finish_msg}\n")
    
    if wizard.suggested_hold_seconds:
        print(f"✓ Suggested timing:")
        print(f"  hold_seconds: {wizard.suggested_hold_seconds}")
        print(f"  cooldown_seconds: {wizard.suggested_cooldown_seconds}\n")

if __name__ == "__main__":
    simulate_wizard_test()
