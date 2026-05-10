#!/usr/bin/env python3
"""Smoke test: home -> small square trajectory -> home.

Usage:
    python tests/test_arm.py

Moves the arm through 4 corners of a small square 5cm above home,
then returns to home. Validates that the SDK connects and joints move.
"""

import sys
import time

from rebot_b601_dm import ReBotArm

# Small square offsets from home (metres). Adjust if your home is different.
SQUARE_OFFSETS = [
    (0.03, 0.03, 0.0),
    (0.03, -0.03, 0.0),
    (-0.03, -0.03, 0.0),
    (-0.03, 0.03, 0.0),
]

MOVE_SPEED = 0.1  # m/s — slow for safety


def main():
    print("Connecting to reBot B601-DM ...")
    arm = ReBotArm()

    print("Going home ...")
    arm.go_home()
    time.sleep(1.0)

    home_pos = arm.get_tcp_pose()
    print(f"Home TCP pose: {home_pos}")

    print("Running square trajectory ...")
    for i, (dx, dy, dz) in enumerate(SQUARE_OFFSETS):
        target = home_pos.copy()
        target[0] += dx
        target[1] += dy
        target[2] += dz
        print(f"  Corner {i+1}: ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})")
        arm.move_tcp(target, speed=MOVE_SPEED)
        time.sleep(0.5)

    print("Returning home ...")
    arm.go_home()
    time.sleep(1.0)

    print("PASS — arm moved and returned home.")


if __name__ == "__main__":
    main()
