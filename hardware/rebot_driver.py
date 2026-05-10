"""reBot B601-DM hardware driver, plugged into rfx via `register_driver`.

This module implements the same Backend shape that `rfx.real.so101.So101Backend`
uses, so `rfx.RealRobot(rebot_config)` resolves to it through the
`rfx.drivers` fallback registry.

Two backends behind the same surface:

* `MotorbridgeBackend` — real CAN bus over Seeed's Motorbridge SDK + Orbbec
  Gemini 2 camera. Loads lazily; raises only when something is actually missing.
* `MockBackend`        — pure Python, no I/O. Used by tests, the smoke-test
  agent, and any time the YAML config has `hardware.mock: true` (the default).

The Backend interface (matches `So101Backend`):

    observe()       -> dict[str, torch.Tensor]    # "state" (1, max_state_dim), "images" optional
    act(action)     -> None                       # action shape (1, action_dim)
    reset()         -> dict[str, torch.Tensor]    # go home, return first observation
    go_home()       -> None
    is_connected()  -> bool
    disconnect()    -> None
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

from rfx.observation import make_observation
from rfx.robot.config import RobotConfig

from .orbbec_camera import make_camera

logger = logging.getLogger(__name__)


class _BackendBase:
    def __init__(self, config: RobotConfig):
        self.config = config
        self.num_joints = config.action_dim
        self._home = self._coerce_home(config)
        self._camera = None

    @staticmethod
    def _coerce_home(config: RobotConfig) -> list[float]:
        home = list(config.hardware.get("home_positions") or [])
        if len(home) != config.action_dim:
            home = [0.0] * config.action_dim
        return home

    def _build_observation(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
    ) -> "dict[str, torch.Tensor]":
        import torch

        raw = torch.tensor(
            np.concatenate([positions, velocities]).astype(np.float32),
        ).unsqueeze(0)
        obs = make_observation(
            state=raw,
            state_dim=self.config.state_dim,
            max_state_dim=self.config.max_state_dim,
            device="cpu",
        )
        if self._camera is not None:
            rgb = self._camera.capture_rgb()
            obs["images"] = rgb.unsqueeze(0).unsqueeze(0)
        return obs


class MockBackend(_BackendBase):
    """In-memory simulator: positions are integrated from commands.

    Velocity is computed as a forward difference each step. This is enough to
    exercise every code path in skills/, agent.py, and recorder.py without the
    arm or camera being plugged in.
    """

    def __init__(self, config: RobotConfig, camera: Any | None = None):
        super().__init__(config)
        self._positions = np.array(self._home, dtype=np.float32)
        self._last_positions = self._positions.copy()
        self._last_t = time.monotonic()
        self._connected = True
        self._camera = camera or make_camera(
            mock=True,
            width=config.cameras[0].width if config.cameras else 640,
            height=config.cameras[0].height if config.cameras else 480,
        )

    def is_connected(self) -> bool:
        return self._connected

    def observe(self) -> "dict[str, torch.Tensor]":
        now = time.monotonic()
        dt = max(now - self._last_t, 1e-3)
        velocities = (self._positions - self._last_positions) / dt
        self._last_t = now
        return self._build_observation(self._positions, velocities.astype(np.float32))

    def act(self, action: "torch.Tensor") -> None:
        target = action[0, : self.config.action_dim].detach().cpu().numpy().astype(np.float32)
        self._last_positions = self._positions.copy()
        # Cheap first-order tracker so observed positions can lag a tiny bit
        # behind commands, like a real motor would.
        self._positions = 0.7 * target + 0.3 * self._positions
        self._clip_to_limits()

    def reset(self) -> "dict[str, torch.Tensor]":
        self._positions = np.array(self._home, dtype=np.float32)
        self._last_positions = self._positions.copy()
        return self.observe()

    def go_home(self) -> None:
        self._positions = np.array(self._home, dtype=np.float32)

    def disconnect(self) -> None:
        if self._camera is not None:
            self._camera.release()
        self._connected = False

    def _clip_to_limits(self) -> None:
        for i, j in enumerate(self.config.joints[: self.config.action_dim]):
            self._positions[i] = float(
                np.clip(self._positions[i], j.position_min, j.position_max)
            )


class MotorbridgeBackend(_BackendBase):
    """Real Motorbridge-driven reBot B601-DM.

    Lazy-imports `motorbridge` so the rest of this module is importable even
    on machines that don't have the Damiao CAN stack installed.
    """

    def __init__(
        self,
        config: RobotConfig,
        port: str = "auto",
        baudrate: int = 1_000_000,
        motor_ids: list[int] | None = None,
    ):
        super().__init__(config)
        try:
            import motorbridge  # type: ignore[import-not-found]
        except ImportError as err:
            raise ImportError(
                "motorbridge is not installed. Install per "
                "https://motorbridge.seeedstudio.com or set "
                "hardware.mock: true in configs/rebot_b601_dm.yaml."
            ) from err

        self._mb = motorbridge
        self._motor_ids = motor_ids or [1, 2, 3, 4, 5, 6, 7]
        if len(self._motor_ids) != self.num_joints:
            raise ValueError(
                f"Expected {self.num_joints} motor IDs, got {len(self._motor_ids)}"
            )

        self._bus = motorbridge.CanBus(port=port, baudrate=baudrate)
        self._bus.open()
        self._motors = [motorbridge.Motor(self._bus, mid) for mid in self._motor_ids]
        for m in self._motors:
            m.enable()

        self._camera = make_camera(
            mock=False,
            width=config.cameras[0].width if config.cameras else 640,
            height=config.cameras[0].height if config.cameras else 480,
            fps=config.cameras[0].fps if config.cameras else 30,
        )

    def is_connected(self) -> bool:
        return getattr(self._bus, "is_open", True)

    def observe(self) -> "dict[str, torch.Tensor]":
        positions = np.array([m.read_position() for m in self._motors], dtype=np.float32)
        velocities = np.array([m.read_velocity() for m in self._motors], dtype=np.float32)
        return self._build_observation(positions, velocities)

    def act(self, action: "torch.Tensor") -> None:
        target = action[0, : self.num_joints].detach().cpu().numpy().tolist()
        for motor, q in zip(self._motors, target, strict=True):
            motor.set_position(float(q))

    def reset(self) -> "dict[str, torch.Tensor]":
        self.go_home()
        return self.observe()

    def go_home(self) -> None:
        for motor, q in zip(self._motors, self._home, strict=True):
            motor.set_position(float(q))
        time.sleep(1.0)

    def disconnect(self) -> None:
        try:
            for m in self._motors:
                m.disable()
        finally:
            try:
                self._bus.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("CAN bus close raised: %s", exc)
            if self._camera is not None:
                self._camera.release()


class RebotBackend:
    """Public Backend used by `rfx.RealRobot(rebot_config)`.

    Picks `MotorbridgeBackend` or `MockBackend` based on `hardware.mock` from
    the YAML config (overridable via the `mock` kwarg). All public methods
    forward to the chosen inner backend, matching the rfx Backend contract.
    """

    def __init__(self, config: RobotConfig, **kwargs: Any):
        mock = bool(kwargs.pop("mock", config.hardware.get("mock", False)))
        if mock:
            self._inner: _BackendBase = MockBackend(config)
        else:
            self._inner = MotorbridgeBackend(
                config,
                port=kwargs.pop("port", config.hardware.get("port", "auto")),
                baudrate=kwargs.pop(
                    "baudrate", config.hardware.get("baudrate", 1_000_000)
                ),
                motor_ids=kwargs.pop("motor_ids", config.hardware.get("motor_ids")),
            )
        self.config = config
        self.num_joints = config.action_dim
        # Expose the camera so skills can poke it without going through observe().
        self.camera = self._inner._camera

    def is_connected(self) -> bool:
        return self._inner.is_connected()

    def observe(self) -> "dict[str, torch.Tensor]":
        return self._inner.observe()

    def act(self, action: "torch.Tensor") -> None:
        self._inner.act(action)

    def reset(self) -> "dict[str, torch.Tensor]":
        return self._inner.reset()

    def go_home(self) -> None:
        self._inner.go_home()

    def disconnect(self) -> None:
        self._inner.disconnect()


# ---------------------------------------------------------------------------
# rfx driver registration
# ---------------------------------------------------------------------------

_REGISTERED = False


def register() -> None:
    """Register `rebot_b601_dm` with rfx.drivers. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    from rfx import register_driver

    register_driver("rebot_b601_dm", RebotBackend)
    _REGISTERED = True
    logger.info("Registered rfx driver: rebot_b601_dm")
