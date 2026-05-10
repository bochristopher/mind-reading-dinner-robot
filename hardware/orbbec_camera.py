"""Orbbec Gemini 2 RGB-D camera adapter.

Two implementations behind the same `RgbdCamera` interface:

  * `OrbbecGemini2`     — real device via `pyorbbecsdk`. Streams aligned
                          color + depth and exposes pinhole intrinsics.
  * `MockRgbdCamera`    — synthetic constant-color image and constant depth.
                          Used by tests and any time `pyorbbecsdk` is missing
                          or the config asks for `mock: true`.

Both expose:
    capture_rgb()  -> torch.Tensor (H, W, 3) uint8
    capture_depth() -> torch.Tensor (H, W)   float32 (metres)
    capture()       -> (rgb, depth)
    intrinsics()    -> CameraIntrinsics  (pixels for fx/fy/cx/cy)
    release()
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

from lib.geometry import CameraIntrinsics

logger = logging.getLogger(__name__)


class MockRgbdCamera:
    """Hardware-free fake. Emits a moving gray gradient + 50 cm depth plane.

    Useful for: skill unit tests, mock agent runs, CI on macOS without USB
    permission, and any environment that doesn't have the Orbbec SDK built.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        depth_m: float = 0.50,
        fx: float = 525.0,
        fy: float = 525.0,
    ):
        self.width = width
        self.height = height
        self._depth_m = depth_m
        self._intr = CameraIntrinsics(
            fx=fx,
            fy=fy,
            cx=width / 2.0,
            cy=height / 2.0,
            width=width,
            height=height,
        )
        self._t0 = time.monotonic()
        self._released = False

    def capture_rgb(self) -> "torch.Tensor":
        import torch

        t = time.monotonic() - self._t0
        col = int((t * 30) % 256)
        rgb = np.full((self.height, self.width, 3), col, dtype=np.uint8)
        return torch.from_numpy(rgb)

    def capture_depth(self) -> "torch.Tensor":
        import torch

        depth = np.full(
            (self.height, self.width), self._depth_m, dtype=np.float32
        )
        return torch.from_numpy(depth)

    def capture(self) -> "tuple[torch.Tensor, torch.Tensor]":
        return self.capture_rgb(), self.capture_depth()

    def intrinsics(self) -> CameraIntrinsics:
        return self._intr

    def release(self) -> None:
        self._released = True


class OrbbecGemini2:
    """Real Orbbec Gemini 2 driver.

    Lazy-imports `pyorbbecsdk` so this module is safe to import without the
    SDK built. Aligns depth to color and exposes color-stream intrinsics.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ):
        try:
            import pyorbbecsdk as ob  # type: ignore[import-not-found]
        except ImportError as err:
            raise ImportError(
                "pyorbbecsdk is not installed. Build it from source per "
                "https://github.com/orbbec/pyorbbecsdk, or set the camera "
                "to `mock: true` in configs/rebot_b601_dm.yaml."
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

        # Pull intrinsics from the active color profile.
        intr = color_profile.get_intrinsic()
        self._intr = CameraIntrinsics(
            fx=float(intr.fx),
            fy=float(intr.fy),
            cx=float(intr.cx),
            cy=float(intr.cy),
            width=width,
            height=height,
        )

    def _next_frames(self):
        frames = self._pipeline.wait_for_frames(2000)
        if frames is None:
            raise RuntimeError("Orbbec timeout waiting for frames")
        return self._align.process(frames)

    def capture_rgb(self) -> "torch.Tensor":
        import torch

        aligned = self._next_frames()
        color = aligned.get_color_frame()
        if color is None:
            raise RuntimeError("Orbbec returned empty color frame")
        rgb = np.frombuffer(color.get_data(), dtype=np.uint8).reshape(
            self.height, self.width, 3
        )
        return torch.from_numpy(rgb.copy())

    def capture_depth(self) -> "torch.Tensor":
        import torch

        aligned = self._next_frames()
        depth = aligned.get_depth_frame()
        if depth is None:
            raise RuntimeError("Orbbec returned empty depth frame")
        d_mm = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape(
            self.height, self.width
        ).astype(np.float32)
        scale = float(depth.get_depth_scale())
        return torch.from_numpy((d_mm * scale) / 1000.0)

    def capture(self) -> "tuple[torch.Tensor, torch.Tensor]":
        import torch

        aligned = self._next_frames()
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()
        if color is None or depth is None:
            raise RuntimeError("Orbbec returned empty frame(s)")
        rgb = np.frombuffer(color.get_data(), dtype=np.uint8).reshape(
            self.height, self.width, 3
        ).copy()
        d_mm = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape(
            self.height, self.width
        ).astype(np.float32)
        scale = float(depth.get_depth_scale())
        return torch.from_numpy(rgb), torch.from_numpy((d_mm * scale) / 1000.0)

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
    """Factory that picks Orbbec or mock based on availability + config flag."""
    if mock:
        return MockRgbdCamera(width=width, height=height)
    try:
        return OrbbecGemini2(width=width, height=height, fps=fps)
    except ImportError:
        logger.warning(
            "pyorbbecsdk not available — falling back to MockRgbdCamera. "
            "Install Orbbec SDK to use real RGB-D streams."
        )
        return MockRgbdCamera(width=width, height=height)
