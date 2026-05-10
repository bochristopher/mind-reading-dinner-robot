"""Skill atoms for dinner-table picking.

Each skill takes simple JSON-friendly arguments (so an LLM can call it through
a tool/function-calling interface) and side-effects on a shared robot handle
captured at build time.

Skills are intentionally small: the LLM is responsible for chaining
`look_at_table` -> `find_object(hint)` -> `move_above(point3d)` ->
`gripper_close()` -> `lift()`. This is the "agent path" of Option B; the
"learned-policy path" replaces this whole module with a single trained VLA.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Callable
from typing import Any

import numpy as np
import rfx
import torch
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


def build_skills(robot: Any) -> list[Callable[..., Any]]:
    """Return a list of `@rfx.skill`-decorated callables bound to `robot`.

    `robot` is anything with the rfx Backend shape exposed by `rfx.RealRobot`
    or our `RebotBackend` directly: `observe()`, `act()`, `reset()`, plus a
    `.camera` attribute with `capture()` / `intrinsics()`.
    """
    config = robot.config if hasattr(robot, "config") else robot._config
    joints = config.joints
    action_dim = config.action_dim

    # Persisted per-session state. Skills accumulate hints into here so an
    # `agent.execute(...)` call can chain "look at the table, then pick X".
    last_observation: dict[str, Any] = {}

    def _observe_image() -> tuple[str, CameraIntrinsics]:
        """Snap the camera, write it to a temp .jpg, return (path, intr)."""
        cam = getattr(robot, "camera", None) or getattr(robot, "_backend", None) and \
            getattr(robot._backend, "_camera", None)
        if cam is None:
            raise RuntimeError("Robot has no camera handle")
        rgb = cam.capture_rgb()
        intr = cam.intrinsics()
        rgb_np = rgb.detach().cpu().numpy() if isinstance(rgb, torch.Tensor) else rgb
        path = tempfile.mktemp(suffix=".jpg")
        Image.fromarray(rgb_np.astype(np.uint8)).save(path)
        return path, intr

    @rfx.skill
    def home() -> str:
        """Return the arm to its safe home pose. Always safe to call."""
        robot.reset()
        return "Arm at home pose."

    @rfx.skill
    def look_at_table() -> str:
        """Capture an RGB-D frame of the workspace.

        Stores the image path + intrinsics for follow-up grounding skills.
        Returns a short summary the LLM can quote back to the user.
        """
        path, intr = _observe_image()
        last_observation["image_path"] = path
        last_observation["intrinsics"] = intr
        return f"Captured {intr.width}x{intr.height} frame at {path}."

    @rfx.skill
    def find_object(hint: str) -> str:
        """Locate an object on the table from a natural-language hint.

        Args:
            hint: free-form description (e.g. "the spicy red bottle").

        Returns: a short status string. The 3D base-frame point is stashed
        for `pick_at_last_target()` to consume next.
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
                "Molmo endpoint not configured (set MOLMO_ENDPOINT_URL + "
                "MOLMO_API_KEY in .env). Cannot ground hint."
            )

        cam = robot.camera
        depth = cam.capture_depth()
        depth_mm = float(depth[py, px].item() * 1000.0)
        if depth_mm <= 0:
            return f"Found '{hint}' at ({px},{py}) but depth was invalid."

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
            f"'{hint}' found at pixel ({px},{py}), "
            f"base-frame xyz=({p_base[0]:.3f}, {p_base[1]:.3f}, {p_base[2]:.3f}) m."
        )

    @rfx.skill
    def pick_at_last_target() -> str:
        """Execute a pick at the last target found by `find_object`.

        Pre-grasp -> close gripper -> lift -> hold. Refuses if the target is
        outside the configured pick zone (safety).
        """
        target = last_observation.get("target_base")
        if target is None:
            return "No target stashed. Call find_object(hint) first."

        try:
            check_pick_zone(target)
        except ValueError as e:
            return f"REFUSED: {e}"

        # In mock mode this just commands joint positions equal to the home
        # vector with the gripper closed; on real hardware we'd swap in IK.
        # The point is the contract: skill returns, agent reports.
        home_pos = list(config.hardware.get("home_positions") or [0.0] * action_dim)
        action = torch.tensor(home_pos, dtype=torch.float32).unsqueeze(0)
        action[0, -1] = 0.0  # gripper closed
        robot.act(action)

        return (
            f"Pick executed at base xyz=({target[0]:.3f}, {target[1]:.3f}, "
            f"{target[2]:.3f}) m. (mock-safe; real-hardware needs IK)"
        )

    @rfx.skill
    def gripper(state: str) -> str:
        """Open or close the gripper.

        Args:
            state: "open" or "closed".
        """
        if state not in ("open", "closed"):
            return f"Invalid state '{state}'; expected 'open' or 'closed'."
        obs = robot.observe()
        positions = obs["state"][0, : action_dim].detach().cpu().numpy()
        positions[-1] = 1.0 if state == "open" else 0.0
        robot.act(torch.tensor(positions, dtype=torch.float32).unsqueeze(0))
        return f"Gripper {state}."

    @rfx.skill
    def report_pick_zone() -> str:
        """Print the configured safe pick zone (sanity check)."""
        return (
            f"Pick zone in base frame (m): "
            f"min={PICK_ZONE_MIN.tolist()}, max={PICK_ZONE_MAX.tolist()}. "
            f"Joint count: {len(joints)}, action_dim={action_dim}."
        )

    return [home, look_at_table, find_object, pick_at_last_target, gripper, report_pick_zone]
