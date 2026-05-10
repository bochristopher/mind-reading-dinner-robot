"""Hardware-free smoke tests for the reBot driver (mock backend).

Run:
    python -m pytest tests/test_rebot_driver.py
or:
    python tests/test_rebot_driver.py

Covers:
  * Driver registers with rfx.drivers
  * RealRobot resolves robot_type='rebot_b601_dm' to RebotBackend
  * observe()/act()/reset()/disconnect() all behave per the rfx contract
  * Mock camera produces RGB+depth at the expected shape
  * Joint limits clip out-of-range commands instead of crashing
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# Make the repo root importable when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hardware  # noqa: E402  side-effect: registers driver
import rfx  # noqa: E402

from lib.config import load_rebot_config  # noqa: E402


def _new_robot():
    cfg = load_rebot_config()
    cfg.hardware["mock"] = True
    return rfx.RealRobot(cfg, robot_type="rebot_b601_dm")


def test_driver_registered() -> None:
    assert "rebot_b601_dm" in rfx.list_drivers(), rfx.list_drivers()


def test_observe_shape() -> None:
    robot = _new_robot()
    try:
        obs = robot.reset()
        assert "state" in obs
        assert obs["state"].shape == (1, robot.config.max_state_dim)
        assert "images" in obs
        assert obs["images"].shape[-1] == 3  # H, W, 3
    finally:
        robot.disconnect()


def test_act_moves_state() -> None:
    robot = _new_robot()
    try:
        robot.reset()
        before = robot.observe()["state"][0, : robot.config.action_dim].clone()
        target = torch.tensor([[0.5, -1.0, -1.0, 0.0, 0.0, 0.0, 0.5]])
        robot.act(target)
        after = robot.observe()["state"][0, : robot.config.action_dim]
        assert not torch.allclose(before, after), "act() should change observed state"
    finally:
        robot.disconnect()


def test_joint_limits_clip() -> None:
    """Commanding way past joint limits should clip, not crash."""
    robot = _new_robot()
    try:
        robot.reset()
        absurd = torch.tensor([[100.0, -100.0, -100.0, 100.0, 100.0, 100.0, 10.0]])
        robot.act(absurd)
        state = robot.observe()["state"][0, : robot.config.action_dim].numpy()
        for q, j in zip(state, robot.config.joints[: robot.config.action_dim], strict=True):
            assert j.position_min - 1e-6 <= q <= j.position_max + 1e-6, (
                f"{j.name}: {q} not in [{j.position_min}, {j.position_max}]"
            )
    finally:
        robot.disconnect()


def test_camera_intrinsics() -> None:
    robot = _new_robot()
    try:
        cam = robot._backend.camera if hasattr(robot._backend, "camera") else robot._backend._inner._camera
        intr = cam.intrinsics()
        assert intr.fx > 0 and intr.fy > 0
        assert intr.width > 0 and intr.height > 0
        rgb, depth = cam.capture()
        assert rgb.shape == (intr.height, intr.width, 3)
        assert depth.shape == (intr.height, intr.width)
        assert depth.dtype == torch.float32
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
            except Exception as exc:
                failures += 1
                print(f"  FAIL {name}: {exc!r}")
                import traceback
                traceback.print_exc()
    if failures:
        print(f"\n{failures} test(s) failed")
        sys.exit(1)
    else:
        print("\nAll mock-driver tests passed.")
