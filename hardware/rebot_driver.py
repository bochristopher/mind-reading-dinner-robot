"""reBot B601-DM hardware driver, native (no rfx / torch).

Two backends behind a single `RebotRobot` surface:

  * `MotorbridgeBackend` — motorbridge SDK (Damiao motors over CAN). Lazy-
    imports `motorbridge` so this module is safe to import without it.
  * `MockBackend`        — pure Python in-memory simulator. Used by every
    test and any `--mock` run of `app.py`.

Public interface (no torch tensors — pure numpy / lists):

    robot = RebotRobot(config)
    obs = robot.observe()           # {"positions": (n,), "velocities": (n,), "rgb": ndarray, "depth": ndarray}
    robot.act(positions)            # send list/ndarray of length action_dim
    robot.reset()                   # go to home pose, return obs
    robot.go_home()
    robot.is_connected()
    robot.disconnect()
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from lib.config import RobotConfig
from .orbbec_camera import make_camera

logger = logging.getLogger(__name__)


class _BackendBase:
    def __init__(self, config: RobotConfig) -> None:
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

    def observation(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
    ) -> dict[str, Any]:
        obs: dict[str, Any] = {
            "positions": np.asarray(positions, dtype=np.float32),
            "velocities": np.asarray(velocities, dtype=np.float32),
        }
        if self._camera is not None:
            rgb, depth = self._camera.capture()
            obs["rgb"] = rgb
            obs["depth"] = depth
        return obs


class MockBackend(_BackendBase):
    """In-memory simulator. Positions are filtered toward each commanded target."""

    def __init__(self, config: RobotConfig) -> None:
        super().__init__(config)
        self._positions = np.array(self._home, dtype=np.float32)
        self._last_positions = self._positions.copy()
        self._last_t = time.monotonic()
        self._connected = True

        cam_cfg = config.cameras[0] if config.cameras else None
        self._camera = make_camera(
            mock=True,
            width=cam_cfg.width if cam_cfg else 640,
            height=cam_cfg.height if cam_cfg else 480,
        )

    def is_connected(self) -> bool:
        return self._connected

    def observe(self) -> dict[str, Any]:
        now = time.monotonic()
        dt = max(now - self._last_t, 1e-3)
        velocities = (self._positions - self._last_positions) / dt
        self._last_t = now
        return self.observation(self._positions, velocities.astype(np.float32))

    def act(self, positions: np.ndarray | list[float]) -> None:
        target = np.asarray(positions, dtype=np.float32).reshape(-1)[: self.num_joints]
        self._last_positions = self._positions.copy()
        self._positions = 0.7 * target + 0.3 * self._positions
        self._clip_to_limits()

    def reset(self) -> dict[str, Any]:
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
        for i, j in enumerate(self.config.joints[: self.num_joints]):
            self._positions[i] = float(
                np.clip(self._positions[i], j.position_min, j.position_max)
            )


class MotorbridgeBackend(_BackendBase):
    """Real reBot driven via motorbridge SDK over CAN.

    Two transport options:
      * `dm-serial` (Seeed Motorbridge USB dongle):
            channel="/dev/cu.usbmodemXXXX", baud=921600
      * SocketCAN (Linux only) or PCAN (Windows only) — pass channel="can0" etc.
    """

    def __init__(
        self,
        config: RobotConfig,
        *,
        channel: str | None = None,
        baudrate: int = 921600,
    ) -> None:
        super().__init__(config)
        try:
            from motorbridge import Controller, Mode  # type: ignore[import-not-found]
        except ImportError as err:
            raise ImportError(
                "motorbridge is not installed. On Apple Silicon / Linux: "
                "`pip install motorbridge`. On Intel Mac: build from "
                "https://github.com/tianrking/motorbridge "
                "and `MOTORBRIDGE_LIB=/path/to/libmotor_abi.dylib pip install motorbridge`."
            ) from err

        self._Mode = Mode
        ch = channel or config.hardware.get("channel") or "/dev/ttyACM0"
        self._channel = ch
        self._baud = baudrate

        if str(ch).startswith("/dev/"):
            self._ctrl = Controller.from_dm_serial(ch, baudrate)
        else:
            self._ctrl = Controller(ch)

        self._motors = []
        for j in config.joints[: self.num_joints]:
            if j.motor_id is None or j.feedback_id is None or j.model is None:
                raise ValueError(
                    f"Joint {j.name!r} is missing motor_id/feedback_id/model "
                    "in the YAML config — required by motorbridge."
                )
            motor = self._ctrl.add_damiao_motor(j.motor_id, j.feedback_id, j.model)
            self._motors.append(motor)

        self._ctrl.enable_all()
        time.sleep(0.3)
        for m in self._motors:
            m.ensure_mode(Mode.POS_VEL, 1000)

        cam_cfg = config.cameras[0] if config.cameras else None
        self._camera = make_camera(
            mock=False,
            width=cam_cfg.width if cam_cfg else 640,
            height=cam_cfg.height if cam_cfg else 480,
            fps=cam_cfg.fps if cam_cfg else 30,
        )

    def is_connected(self) -> bool:
        return True

    def _read_pair(self) -> tuple[np.ndarray, np.ndarray]:
        positions = np.zeros(self.num_joints, dtype=np.float32)
        velocities = np.zeros(self.num_joints, dtype=np.float32)
        for i, m in enumerate(self._motors):
            for _ in range(10):
                m.request_feedback()
                self._ctrl.poll_feedback_once()
                st = m.get_state()
                if st is not None and st.status_code == 0:
                    positions[i] = st.pos
                    velocities[i] = st.vel
                    break
                time.sleep(0.005)
        return positions, velocities

    def observe(self) -> dict[str, Any]:
        positions, velocities = self._read_pair()
        return self.observation(positions, velocities)

    def act(self, positions: np.ndarray | list[float]) -> None:
        target = np.asarray(positions, dtype=np.float32).reshape(-1)[: self.num_joints]
        for motor, q in zip(self._motors, target, strict=True):
            motor.send_pos_vel(float(q), 2.0)

    def reset(self) -> dict[str, Any]:
        self.go_home()
        return self.observe()

    def go_home(self) -> None:
        for motor, q in zip(self._motors, self._home, strict=True):
            motor.send_pos_vel(float(q), 1.0)
        time.sleep(1.0)

    def disconnect(self) -> None:
        try:
            self._ctrl.disable_all()
            self._ctrl.shutdown()
            self._ctrl.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("motorbridge close raised: %s", exc)
        if self._camera is not None:
            self._camera.release()


class RebotRobot:
    """Public reBot handle. Picks Motorbridge or Mock backend by config."""

    def __init__(self, config: RobotConfig, **kwargs: Any) -> None:
        mock = bool(kwargs.pop("mock", config.hardware.get("mock", False)))
        if mock:
            self._inner: _BackendBase = MockBackend(config)
        else:
            self._inner = MotorbridgeBackend(
                config,
                channel=kwargs.pop("channel", config.hardware.get("channel")),
                baudrate=kwargs.pop(
                    "baudrate", config.hardware.get("baudrate", 921600)
                ),
            )
        self.config = config
        self.num_joints = config.action_dim
        self.camera = self._inner._camera

    def is_connected(self) -> bool:
        return self._inner.is_connected()

    def observe(self) -> dict[str, Any]:
        return self._inner.observe()

    def act(self, positions: np.ndarray | list[float]) -> None:
        self._inner.act(positions)

    def reset(self) -> dict[str, Any]:
        return self._inner.reset()

    def go_home(self) -> None:
        self._inner.go_home()

    def disconnect(self) -> None:
        self._inner.disconnect()
