"""Skill atoms for dinner-table picking. Native (no rfx)."""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from lib.geometry import (
    PICK_ZONE_MAX,
    PICK_ZONE_MIN,
    CameraIntrinsics,
    camera_to_base,
    check_pick_zone,
    pixel_to_camera,
)

logger = logging.getLogger(__name__)


def build_skills(robot: Any) -> list[Callable[..., str]]:
    """Return a list of plain Python skill callables bound to `robot`.

    `robot` is anything with the native shape from `hardware.RebotRobot`:
    `observe()`, `act()`, `reset()`, `go_home()`, `disconnect()`, `.camera`.
    """
    config = robot.config
    action_dim = config.action_dim

    last_observation: dict[str, Any] = {}

    def _snap() -> tuple[str, CameraIntrinsics]:
        cam = robot.camera
        if cam is None:
            raise RuntimeError("robot.camera is None")
        rgb = cam.capture_rgb()
        intr = cam.intrinsics()
        path = tempfile.mktemp(suffix=".jpg")
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path)
        return path, intr

    def home() -> str:
        """Return the arm to its safe home pose. Always safe to call."""
        robot.reset()
        return "Arm at home pose."

    def look_at_table() -> str:
        """Capture an RGB-D frame of the workspace.

        Stores the image path + intrinsics for follow-up grounding skills.
        """
        path, intr = _snap()
        last_observation["image_path"] = path
        last_observation["intrinsics"] = intr
        return f"Captured {intr.width}x{intr.height} frame at {path}."

    def find_object(hint: str) -> str:
        """Locate an object on the table from a natural-language hint.

        Args:
            hint: Free-form description of the object, e.g. "the spicy red bottle".
        """
        from lib.grounding import ground

        if "image_path" not in last_observation:
            look_at_table()

        path = last_observation["image_path"]
        intr: CameraIntrinsics = last_observation["intrinsics"]

        try:
            px, py = ground(path, hint)
        except SystemExit:
            return (
                "Molmo grounding endpoint is not configured. "
                "Set MOLMO_ENDPOINT_URL + MOLMO_API_KEY in .env, or skip "
                "find_object and use a human-supplied pixel."
            )

        cam = robot.camera
        depth = cam.capture_depth()
        depth_mm = float(depth[py, px] * 1000.0)
        if depth_mm <= 0:
            return f"Found '{hint}' at pixel ({px},{py}) but depth was invalid."

        p_cam = pixel_to_camera(px, py, depth_mm, intr)

        t_path = config.hardware.get("t_base_cam_path")
        if t_path and os.path.exists(t_path):
            T = np.load(t_path)
            p_base = camera_to_base(p_cam, T)
        else:
            p_base = p_cam.copy()

        last_observation["target_px"] = (px, py)
        last_observation["target_base"] = p_base
        return (
            f"'{hint}' at pixel ({px},{py}); "
            f"base xyz=({p_base[0]:.3f}, {p_base[1]:.3f}, {p_base[2]:.3f}) m."
        )

    def pick_at_last_target() -> str:
        """Execute a pick at the last target found by find_object.

        Refuses if the target is outside the configured pick zone (safety).
        """
        target = last_observation.get("target_base")
        if target is None:
            return "No target stashed. Call find_object(hint) first."

        try:
            check_pick_zone(target)
        except ValueError as e:
            return f"REFUSED: {e}"

        home_pos = list(config.hardware.get("home_positions") or [0.0] * action_dim)
        action = np.array(home_pos, dtype=np.float32)
        action[-1] = 0.0  # gripper closed
        robot.act(action)
        return (
            f"Pick executed at base xyz=({target[0]:.3f}, "
            f"{target[1]:.3f}, {target[2]:.3f}) m. "
            "(Mock-safe; real-hardware path needs IK to reach the target.)"
        )

    def gripper(state: str) -> str:
        """Open or close the gripper.

        Args:
            state: Either "open" or "closed".
        """
        if state not in ("open", "closed"):
            return f"Invalid state '{state}'; expected 'open' or 'closed'."
        positions = robot.observe()["positions"][:action_dim].copy()
        positions[-1] = 1.0 if state == "open" else 0.0
        robot.act(positions)
        return f"Gripper {state}."

    def report_status() -> str:
        """Report robot status: connection state, joint positions, pick zone."""
        if not robot.is_connected():
            return "Robot is NOT connected."
        obs = robot.observe()
        pos = obs["positions"][:action_dim]
        return (
            f"Connected. Positions (rad): "
            f"[{', '.join(f'{p:+.3f}' for p in pos)}]. "
            f"Pick zone (m): min={PICK_ZONE_MIN.tolist()}, max={PICK_ZONE_MAX.tolist()}."
        )

    return [home, look_at_table, find_object, pick_at_last_target, gripper, report_status]
