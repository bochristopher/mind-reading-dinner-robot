#!/usr/bin/env python3
"""Hardware-free unit tests for lib/geometry.py.

Run:
    python tests/test_geometry.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lib.geometry import (
    CameraIntrinsics,
    camera_to_base,
    check_pick_zone,
    pixel_to_camera,
)


def assert_close(a, b, atol=1e-6, msg=""):
    a, b = np.asarray(a), np.asarray(b)
    if not np.allclose(a, b, atol=atol):
        raise AssertionError(f"{msg}: {a} != {b}")


def test_pixel_to_camera_principal_point():
    intr = CameraIntrinsics(fx=600, fy=600, cx=320, cy=240, width=640, height=480)
    p = pixel_to_camera(320, 240, depth_mm=500, intr=intr)
    assert_close(p, [0.0, 0.0, 0.5], msg="principal-point pixel should map to (0,0,z)")


def test_pixel_to_camera_offset():
    intr = CameraIntrinsics(fx=600, fy=600, cx=320, cy=240, width=640, height=480)
    p = pixel_to_camera(320 + 60, 240 + 60, depth_mm=1000, intr=intr)
    assert_close(p, [0.1, 0.1, 1.0], atol=1e-6,
                 msg="60px right/down at 1m -> (0.1, 0.1, 1.0)")


def test_camera_to_base_identity():
    T = np.eye(4)
    p_cam = np.array([0.1, 0.2, 0.3])
    assert_close(camera_to_base(p_cam, T), p_cam, msg="identity transform")


def test_camera_to_base_translation():
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 3.0]
    p_cam = np.array([0.1, 0.2, 0.3])
    assert_close(camera_to_base(p_cam, T), [1.1, 2.2, 3.3], msg="pure translation")


def test_camera_to_base_rotation_z90():
    """+x in cam frame -> +y in base frame after 90 deg rotation about z."""
    T = np.eye(4)
    T[:3, :3] = np.array(
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float
    )  # Rz(90)
    p_cam = np.array([1.0, 0.0, 0.0])
    assert_close(camera_to_base(p_cam, T), [0.0, 1.0, 0.0],
                 msg="Rz(90) maps +x -> +y")


def test_check_pick_zone_inside():
    check_pick_zone(np.array([0.30, 0.0, 0.05]))  # should not raise


def test_check_pick_zone_outside():
    try:
        check_pick_zone(np.array([1.0, 0.0, 0.0]))
    except ValueError:
        return
    raise AssertionError("check_pick_zone should have raised on far point")


TESTS = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
