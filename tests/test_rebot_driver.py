"""Hardware-free smoke tests for the native reBot driver (mock backend).

Run:
    python -m pytest tests/test_rebot_driver.py
or:
    python tests/test_rebot_driver.py

Covers:
  * RebotRobot(mock=True) instantiates with no hardware
  * observe()/act()/reset()/disconnect() behave as expected
  * Mock camera produces RGB+depth at the expected shape
  * Joint limits clip out-of-range commands instead of crashing
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware import RebotRobot  # noqa: E402
from lib.config import load_rebot_config  # noqa: E402


def _new_robot() -> RebotRobot:
    cfg = load_rebot_config()
    cfg.hardware["mock"] = True
    return RebotRobot(cfg)


def test_observe_shape() -> None:
    robot = _new_robot()
    try:
        obs = robot.reset()
        assert "positions" in obs and "velocities" in obs
        assert obs["positions"].shape == (robot.config.action_dim,)
        assert obs["velocities"].shape == (robot.config.action_dim,)
        assert "rgb" in obs and obs["rgb"].shape[-1] == 3
        assert "depth" in obs
    finally:
        robot.disconnect()


def test_act_moves_state() -> None:
    robot = _new_robot()
    try:
        robot.reset()
        before = robot.observe()["positions"].copy()
        target = np.array([0.5, -1.0, -1.0, 0.0, 0.0, 0.0, 0.5], dtype=np.float32)[
            : robot.config.action_dim
        ]
        robot.act(target)
        after = robot.observe()["positions"]
        assert not np.allclose(before, after), "act() should change observed positions"
    finally:
        robot.disconnect()


def test_joint_limits_clip() -> None:
    """Commanding way past joint limits should clip, not crash."""
    robot = _new_robot()
    try:
        robot.reset()
        absurd = np.array([100.0, -100.0, -100.0, 100.0, 100.0, 100.0, 10.0], dtype=np.float32)[
            : robot.config.action_dim
        ]
        for _ in range(3):
            robot.act(absurd)
        state = robot.observe()["positions"]
        for q, j in zip(state, robot.config.joints[: robot.config.action_dim], strict=True):
            assert j.position_min - 1e-6 <= q <= j.position_max + 1e-6, (
                f"{j.name}: {q} not in [{j.position_min}, {j.position_max}]"
            )
    finally:
        robot.disconnect()


def test_camera_intrinsics() -> None:
    robot = _new_robot()
    try:
        cam = robot.camera
        assert cam is not None
        intr = cam.intrinsics()
        assert intr.fx > 0 and intr.fy > 0
        assert intr.width > 0 and intr.height > 0
        rgb, depth = cam.capture()
        assert rgb.shape == (intr.height, intr.width, 3)
        assert depth.shape == (intr.height, intr.width)
        assert depth.dtype == np.float32
        assert (depth > 0).all(), "Mock depth should be positive everywhere"
    finally:
        robot.disconnect()


if __name__ == "__main__":
    import inspect

    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and len(inspect.signature(fn).parameters) == 0:
            try:
                fn()
                print(f"  ok   {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"  FAIL {name}: {exc!r}")
                import traceback
                traceback.print_exc()
    if failures:
        print(f"\n{failures} test(s) failed")
        sys.exit(1)
    print("\nAll mock-driver tests passed.")
