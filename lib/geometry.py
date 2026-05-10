"""Pixel -> 3D transforms: depth lookup + camera-to-base projection.

Camera-SDK-agnostic: the camera driver populates `CameraIntrinsics`; everything
downstream works the same whether the source is Orbbec Gemini 2, RealSense, or
a plain UVC camera with externally-provided intrinsics.
"""

import os
import sys
from dataclasses import dataclass

import numpy as np

# Pick zone in base frame (metres). Points outside this box are refused.
PICK_ZONE_MIN = np.array([0.15, -0.15, 0.00])  # calibrate to your taped zone
PICK_ZONE_MAX = np.array([0.45, 0.15, 0.15])

T_BASE_CAM_PATH = os.path.join(
    os.path.dirname(__file__), "..", "calibration", "T_base_cam.npy"
)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics for the *color* stream after depth alignment.

    Units: pixels for fx, fy, cx, cy. width/height are the image dims this set
    of intrinsics applies to (used for sanity checks; we do not rescale).
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


def load_transform() -> np.ndarray:
    path = os.path.abspath(T_BASE_CAM_PATH)
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run calibration first.", file=sys.stderr)
        sys.exit(1)
    T = np.load(path)
    assert T.shape == (4, 4), f"Expected 4x4 transform, got {T.shape}"
    return T


def pixel_to_camera(
    px: int, py: int, depth_mm: float, intr: CameraIntrinsics
) -> np.ndarray:
    """Deproject 2D pixel + depth to 3D point in camera frame.

    Args:
        px, py: pixel in the *color* image.
        depth_mm: depth at that pixel (post-alignment), in millimetres.
        intr: color-stream intrinsics.

    Returns:
        (3,) array in metres, camera frame.
    """
    if depth_mm <= 0:
        raise ValueError(f"Invalid depth {depth_mm}mm at pixel ({px}, {py})")

    z = depth_mm / 1000.0
    x = (px - intr.cx) * z / intr.fx
    y = (py - intr.cy) * z / intr.fy
    return np.array([x, y, z])


def camera_to_base(point_cam: np.ndarray, T_base_cam: np.ndarray) -> np.ndarray:
    """Transform a 3D point from camera frame to robot base frame."""
    p_hom = np.append(point_cam, 1.0)
    p_base = T_base_cam @ p_hom
    return p_base[:3]


def check_pick_zone(point_base: np.ndarray) -> None:
    """Raise if the target is outside the safe pick zone."""
    if not np.all((point_base >= PICK_ZONE_MIN) & (point_base <= PICK_ZONE_MAX)):
        raise ValueError(
            f"Target {point_base} is OUTSIDE pick zone "
            f"[{PICK_ZONE_MIN} .. {PICK_ZONE_MAX}]. Refusing to move."
        )
