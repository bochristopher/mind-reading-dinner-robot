"""Project-level config loader.

Wraps `rfx.RobotConfig.from_yaml` with two small extensions:

  * `${VAR}` substitution against environment variables for the `urdf_path`
    field. Lets `configs/rebot_b601_dm.yaml` ship without a hardcoded path.
  * Repo-relative resolution of `t_base_cam_path`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rfx.robot.config import RobotConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REBOT_CONFIG = REPO_ROOT / "configs" / "rebot_b601_dm.yaml"


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    return value


def _expand_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: _expand(v) for k, v in d.items()}


def load_rebot_config(path: str | Path | None = None) -> "RobotConfig":
    """Load and return the rfx RobotConfig for the reBot.

    Resolution rules:
      * `urdf_path` is expanded with the current env (`$REBOT_URDF` etc).
        If the resulting path is empty or doesn't exist, it's set to None
        — mock-mode runs don't need kinematics and shouldn't fail here.
      * `hardware.t_base_cam_path` is resolved relative to the repo root
        when given as a relative path.
    """
    import yaml

    from rfx.robot.config import RobotConfig

    cfg_path = Path(path) if path else DEFAULT_REBOT_CONFIG
    with open(cfg_path) as f:
        data = yaml.safe_load(f)

    urdf = _expand(data.get("urdf_path"))
    if urdf and Path(urdf).expanduser().is_file():
        data["urdf_path"] = str(Path(urdf).expanduser())
    else:
        data["urdf_path"] = None

    hardware = data.get("hardware") or {}
    hardware = _expand_dict(hardware)
    t_path = hardware.get("t_base_cam_path")
    if t_path and not Path(t_path).is_absolute():
        hardware["t_base_cam_path"] = str(REPO_ROOT / t_path)
    data["hardware"] = hardware

    return RobotConfig.from_dict(data)
