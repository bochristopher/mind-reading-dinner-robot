"""Orbbec Gemini 2 RGB-D adapter, native (no torch).

Two implementations behind one `RgbdCamera` interface:

  * `OrbbecGemini2`    — real device via `pyorbbecsdk`. Aligned color + depth
                         and pinhole intrinsics from the active color profile.
  * `MockRgbdCamera`   — synthetic constant-color image and constant depth.
                         Used by tests and `--mock` runs of `app.py`.

Both expose:
    capture_rgb()    -> np.ndarray (H, W, 3) uint8
    capture_depth()  -> np.ndarray (H, W)    float32 (metres)
    capture()        -> (rgb, depth)
    intrinsics()     -> CameraIntrinsics  (pixel units for fx/fy/cx/cy)
    release()
"""

from __future__ import annotations

import logging
import time

import numpy as np

from lib.geometry import CameraIntrinsics

logger = logging.getLogger(__name__)


class MockRgbdCamera:
    """Hardware-free fake. Time-varying gray gradient + 50 cm constant depth."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        depth_m: float = 0.50,
        fx: float = 525.0,
        fy: float = 525.0,
    ) -> None:
        self.width = width
        self.height = height
        self._depth_m = depth_m
        self._intr = CameraIntrinsics(
            fx=fx, fy=fy, cx=width / 2.0, cy=height / 2.0,
            width=width, height=height,
        )
        self._t0 = time.monotonic()

    def capture_rgb(self) -> np.ndarray:
        col = int(((time.monotonic() - self._t0) * 30) % 256)
        return np.full((self.height, self.width, 3), col, dtype=np.uint8)

    def capture_depth(self) -> np.ndarray:
        return np.full((self.height, self.width), self._depth_m, dtype=np.float32)

    def capture(self) -> tuple[np.ndarray, np.ndarray]:
        return self.capture_rgb(), self.capture_depth()

    def intrinsics(self) -> CameraIntrinsics:
        return self._intr

    def release(self) -> None:
        return None


class OrbbecGemini2:
    """Real Orbbec Gemini 2 driver via pyorbbecsdk."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        try:
            import pyorbbecsdk as ob  # type: ignore[import-not-found]
        except ImportError as err:
            raise ImportError(
                "pyorbbecsdk is not installed. Build it from source per "
                "https://github.com/orbbec/pyorbbecsdk."
            ) from err

        self._ob = ob
        self.width = width
        self.height = height
        self.fps = fps
        self._pipeline = ob.Pipeline()
        config = ob.Config()

        color_profile = self._pipeline.get_stream_profile_list(
            ob.OBSensorType.COLOR_SENSOR
        ).get_video_stream_profile(width, height, ob.OBFormat.RGB, fps)
        depth_profile = self._pipeline.get_stream_profile_list(
            ob.OBSensorType.DEPTH_SENSOR
        ).get_video_stream_profile(width, height, ob.OBFormat.Y16, fps)
        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)
        config.set_align_mode(ob.OBAlignMode.HW_MODE)
        self._pipeline.start(config)
        self._align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)

        intr = color_profile.get_intrinsic()
        self._intr = CameraIntrinsics(
            fx=float(intr.fx), fy=float(intr.fy),
            cx=float(intr.cx), cy=float(intr.cy),
            width=width, height=height,
        )

    def _next_frames(self):
        frames = self._pipeline.wait_for_frames(2000)
        if frames is None:
            raise RuntimeError("Orbbec timeout waiting for frames")
        return self._align.process(frames)

    def capture_rgb(self) -> np.ndarray:
        aligned = self._next_frames()
        color = aligned.get_color_frame()
        if color is None:
            raise RuntimeError("Orbbec returned empty color frame")
        rgb = np.frombuffer(color.get_data(), dtype=np.uint8).reshape(
            self.height, self.width, 3
        )
        return rgb.copy()

    def capture_depth(self) -> np.ndarray:
        aligned = self._next_frames()
        depth = aligned.get_depth_frame()
        if depth is None:
            raise RuntimeError("Orbbec returned empty depth frame")
        d = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape(
            self.height, self.width
        ).astype(np.float32)
        scale = float(depth.get_depth_scale())
        return (d * scale) / 1000.0

    def capture(self) -> tuple[np.ndarray, np.ndarray]:
        aligned = self._next_frames()
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()
        if color is None or depth is None:
            raise RuntimeError("Orbbec returned empty frame(s)")
        rgb = np.frombuffer(color.get_data(), dtype=np.uint8).reshape(
            self.height, self.width, 3
        ).copy()
        d = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape(
            self.height, self.width
        ).astype(np.float32)
        scale = float(depth.get_depth_scale())
        return rgb, (d * scale) / 1000.0

    def intrinsics(self) -> CameraIntrinsics:
        return self._intr

    def release(self) -> None:
        try:
            self._pipeline.stop()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Orbbec stop raised: %s", exc)


def make_camera(
    *, mock: bool = False, width: int = 640, height: int = 480, fps: int = 30
):
    """Factory: pick OrbbecGemini2 or MockRgbdCamera based on availability."""
    if mock:
        return MockRgbdCamera(width=width, height=height)
    try:
        return OrbbecGemini2(width=width, height=height, fps=fps)
    except ImportError:
        logger.warning(
            "pyorbbecsdk not installed — falling back to MockRgbdCamera. "
            "Build the SDK to use real RGB-D."
        )
        return MockRgbdCamera(width=width, height=height)
