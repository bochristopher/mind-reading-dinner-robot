"""Project-level config loader (Intel-Mac branch — no rfx dependency).

Pure-Python dataclass mirror of `configs/rebot_b601_dm.yaml`. The `main` branch
mirrors this onto rfx's RobotConfig; here we keep things native so we don't
have to install torch / rfx-sdk on a platform where they don't ship wheels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REBOT_CONFIG = REPO_ROOT / "configs" / "rebot_b601_dm.yaml"


@dataclass(frozen=True)
class JointConfig:
    name: str
    index: int
    position_min: float = -3.14159
    position_max: float = 3.14159
    velocity_max: float = 10.0
    effort_max: float = 100.0
    motor_id: int | None = None
    feedback_id: int | None = None
    model: str | None = None
    vendor: str = "damiao"


@dataclass(frozen=True)
class CameraConfig:
    name: str = "camera"
    width: int = 640
    height: int = 480
    fps: int = 30
    device_id: int | str = 0


@dataclass
class RobotConfig:
    name: str = "robot"
    urdf_path: str | None = None
    state_dim: int = 12
    action_dim: int = 6
    max_state_dim: int = 64
    max_action_dim: int = 64
    cameras: list[CameraConfig] = field(default_factory=list)
    joints: list[JointConfig] = field(default_factory=list)
    control_freq_hz: int = 50
    hardware: dict[str, Any] = field(default_factory=dict)


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    return value


def load_rebot_config(path: str | Path | None = None) -> RobotConfig:
    """Load and return the reBot RobotConfig.

    Resolution rules:
      * `urdf_path` is expanded with the current env (`$REBOT_URDF`). If the
        result is empty or doesn't exist, it's set to None — mock-mode runs
        and motor-only bring-up don't need kinematics.
      * `hardware.t_base_cam_path` is resolved relative to the repo root when
        given as a relative path.
    """
    import yaml

    cfg_path = Path(path) if path else DEFAULT_REBOT_CONFIG
    with open(cfg_path) as f:
        data = yaml.safe_load(f)

    urdf = _expand(data.get("urdf_path"))
    if urdf and Path(urdf).expanduser().is_file():
        urdf_path = str(Path(urdf).expanduser())
    else:
        urdf_path = None

    hardware = {k: _expand(v) for k, v in (data.get("hardware") or {}).items()}
    t_path = hardware.get("t_base_cam_path")
    if t_path and not Path(t_path).is_absolute():
        hardware["t_base_cam_path"] = str(REPO_ROOT / t_path)

    cameras = [CameraConfig(**c) for c in data.get("cameras", [])]
    joints = []
    for jdata in data.get("joints", []):
        joints.append(JointConfig(
            name=jdata["name"],
            index=jdata["index"],
            position_min=jdata.get("position_min", -3.14159),
            position_max=jdata.get("position_max", 3.14159),
            velocity_max=jdata.get("velocity_max", 10.0),
            effort_max=jdata.get("effort_max", 100.0),
            motor_id=jdata.get("motor_id"),
            feedback_id=jdata.get("feedback_id"),
            model=jdata.get("model"),
            vendor=jdata.get("vendor", "damiao"),
        ))

    return RobotConfig(
        name=data["name"],
        urdf_path=urdf_path,
        state_dim=data.get("state_dim", 12),
        action_dim=data.get("action_dim", len(joints)),
        max_state_dim=data.get("max_state_dim", 64),
        max_action_dim=data.get("max_action_dim", 64),
        cameras=cameras,
        joints=joints,
        control_freq_hz=data.get("control_freq_hz", 50),
        hardware=hardware,
    )
