#!/usr/bin/env python3
"""Main demo loop: type a hint, arm picks the object.

Usage:
    python demo.py

Requires:
    - RealSense D435i streaming (fixed mount)
    - reBot B601-DM connected
    - calibration/T_base_cam.npy produced by calibrate_handeye.py
    - HF_TOKEN set in .env or environment
"""

import datetime
import os
import sys

# .env loading
env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(env_path):
    for line in open(env_path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import cv2
import numpy as np
import pyrealsense2 as rs
from rebot_b601_dm import ReBotArm

from lib.geometry import (
    camera_to_base,
    check_pick_zone,
    load_transform,
    pixel_to_camera,
)
from lib.grounding import ground

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# Scripted pick heights (metres, base frame Z)
PRE_GRASP_Z = 0.12   # hover above object
GRASP_Z = 0.02        # close to table surface
LIFT_Z = 0.20          # lift after grasp
PRESENT_POS = None     # set after arm init (home + lift)


def capture_frame(pipe, align):
    """Grab one aligned RGB+depth frame pair."""
    frames = pipe.wait_for_frames()
    frames = align.process(frames)
    color = frames.get_color_frame()
    depth = frames.get_depth_frame()
    if not color or not depth:
        raise RuntimeError("Failed to capture frame from RealSense")
    return color, depth


def save_annotated(color_frame, px, py, hint, log_dir):
    """Save RGB frame with grounded point for debugging."""
    img = np.asanyarray(color_frame.get_data())
    cv2.circle(img, (px, py), 12, (0, 255, 0), 3)
    cv2.putText(img, hint, (px + 15, py - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(log_dir, f"{ts}.jpg")
    cv2.imwrite(path, img)
    return path


def scripted_pick(arm, target_base):
    """Top-down pick: pre-grasp -> grasp -> lift -> present -> home."""
    arm.open_gripper()

    # Pre-grasp: above the object
    pre = target_base.copy()
    pre[2] = PRE_GRASP_Z
    print(f"  Pre-grasp: {pre}")
    arm.move_tcp(pre, speed=0.15)

    # Grasp: descend
    grasp = target_base.copy()
    grasp[2] = GRASP_Z
    print(f"  Grasp: {grasp}")
    arm.move_tcp(grasp, speed=0.08)
    arm.close_gripper()

    # Lift
    lift = target_base.copy()
    lift[2] = LIFT_Z
    print(f"  Lift: {lift}")
    arm.move_tcp(lift, speed=0.10)

    # Present (go home with object)
    print("  Presenting ...")
    arm.go_home()


def main():
    print("=== Mind-Reading Dinner Robot ===\n")

    # --- Init hardware ---
    print("Loading hand-eye transform ...")
    T_base_cam = load_transform()

    print("Connecting to arm ...")
    arm = ReBotArm()
    arm.go_home()

    print("Starting RealSense ...")
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    align = rs.align(rs.stream.color)
    profile = pipe.start(cfg)

    # Get depth intrinsics for deprojection
    depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    intrinsics = depth_profile.get_intrinsics()

    print("Ready!\n")

    try:
        while True:
            hint = input("What should I pick? (or 'q' to quit): ").strip()
            if hint.lower() in ("q", "quit", "exit"):
                break
            if not hint:
                continue

            # 1. Capture frame
            color_frame, depth_frame = capture_frame(pipe, align)

            # Save RGB to temp file for Molmo
            tmp_path = os.path.join(LOG_DIR, "_current.jpg")
            cv2.imwrite(tmp_path, np.asanyarray(color_frame.get_data()))

            # 2. Ground the hint via Molmo
            print(f"Grounding '{hint}' ...")
            try:
                px, py = ground(tmp_path, hint)
            except Exception as e:
                print(f"ERROR grounding: {e}")
                continue
            print(f"  Molmo says: pixel ({px}, {py})")

            # 3. Depth lookup
            depth_mm = depth_frame.get_distance(px, py) * 1000
            if depth_mm <= 0:
                print(f"ERROR: invalid depth {depth_mm:.0f}mm at ({px}, {py}). Skipping.")
                continue
            print(f"  Depth: {depth_mm:.0f} mm")

            # 4. 2D+depth -> 3D camera frame
            point_cam = pixel_to_camera(px, py, depth_mm, intrinsics)
            print(f"  Camera frame: {point_cam}")

            # 5. Camera -> base frame
            point_base = camera_to_base(point_cam, T_base_cam)
            print(f"  Base frame: {point_base}")

            # 6. Safety check
            try:
                check_pick_zone(point_base)
            except ValueError as e:
                print(f"REFUSED: {e}")
                continue

            # 7. Log annotated frame
            log_path = save_annotated(color_frame, px, py, hint, LOG_DIR)
            print(f"  Logged: {log_path}")

            # 8. Pick it
            print("  Picking ...")
            scripted_pick(arm, point_base)
            print("  Done! Object presented.\n")

            # Return home for next pick
            arm.open_gripper()
            arm.go_home()

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        pipe.stop()
        arm.go_home()
        print("Shutdown complete.")


if __name__ == "__main__":
    main()
