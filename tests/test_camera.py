#!/usr/bin/env python3
"""Smoke test: live Orbbec Gemini 2 RGB+depth viewer. Click to print depth and 3D.

Usage:
    python tests/test_camera.py

Press 'q' to quit. Click anywhere on the image to print:
    - depth in mm at that color pixel (depth aligned to color)
    - 3D point in camera frame (x, y, z) in metres

Hardware:
    Orbbec Gemini 2, USB3 connection. Driver: pyorbbecsdk
    (The Orbbec SDK shared library is bundled inside the pip wheel for most
    platforms; on Linux you may need to install udev rules from the OrbbecSDK
    repo to avoid permission errors.)
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lib.geometry import CameraIntrinsics, pixel_to_camera

try:
    from pyorbbecsdk import (
        AlignFilter,
        Config,
        OBFormat,
        OBSensorType,
        OBStreamType,
        Pipeline,
    )
except ImportError:
    print(
        "ERROR: pyorbbecsdk not installed. Run `pip install -r requirements.txt`.\n"
        "If install fails on macOS, see https://github.com/orbbec/pyorbbecsdk for "
        "platform-specific build steps.",
        file=sys.stderr,
    )
    sys.exit(1)


COLOR_W, COLOR_H, FPS = 640, 480, 30


# Holds the most recent depth frame + intrinsics for the click handler.
_state = {"depth_mm": None, "intr": None}


def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    depth_mm = _state["depth_mm"]
    intr = _state["intr"]
    if depth_mm is None or intr is None:
        return
    if not (0 <= y < depth_mm.shape[0] and 0 <= x < depth_mm.shape[1]):
        return
    d = float(depth_mm[y, x])
    if d <= 0:
        print(f"Pixel ({x}, {y}) -> NO DEPTH (occluded / out of range)")
        return
    p_cam = pixel_to_camera(x, y, d, intr)
    print(
        f"Pixel ({x:4d}, {y:4d}) -> depth {d:6.0f} mm | "
        f"cam ({p_cam[0]:+.3f}, {p_cam[1]:+.3f}, {p_cam[2]:+.3f}) m"
    )


def _decode_color_frame(color_frame) -> np.ndarray:
    """Return an HxWx3 BGR uint8 image regardless of source format."""
    fmt = color_frame.get_format()
    h = color_frame.get_height()
    w = color_frame.get_width()
    raw = np.asarray(color_frame.get_data(), dtype=np.uint8)
    if fmt == OBFormat.RGB:
        rgb = raw.reshape((h, w, 3))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if fmt == OBFormat.BGR:
        return raw.reshape((h, w, 3))
    if fmt == OBFormat.MJPG:
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("cv2.imdecode failed on MJPG color frame")
        return img
    raise RuntimeError(f"Unsupported color format: {fmt}")


def _decode_depth_frame(depth_frame) -> np.ndarray:
    """Return an HxW uint16 depth image in millimetres."""
    h = depth_frame.get_height()
    w = depth_frame.get_width()
    raw = np.asarray(depth_frame.get_data(), dtype=np.uint16).reshape((h, w))
    scale = depth_frame.get_depth_scale()  # mm per LSB
    if scale == 1.0:
        return raw
    return (raw.astype(np.float32) * scale).astype(np.uint16)


def _intrinsics_from_pipeline(pipeline: "Pipeline") -> CameraIntrinsics:
    """Pull color (post-alignment) intrinsics from the pipeline's camera params."""
    params = pipeline.get_camera_param()
    rgb = params.rgb_intrinsic
    return CameraIntrinsics(
        fx=float(rgb.fx),
        fy=float(rgb.fy),
        cx=float(rgb.cx),
        cy=float(rgb.cy),
        width=int(rgb.width),
        height=int(rgb.height),
    )


def main():
    pipeline = Pipeline()
    config = Config()

    color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    try:
        color_profile = color_profiles.get_video_stream_profile(
            COLOR_W, COLOR_H, OBFormat.RGB, FPS
        )
    except Exception:
        color_profile = color_profiles.get_default_video_stream_profile()
    config.enable_stream(color_profile)

    depth_profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    try:
        depth_profile = depth_profiles.get_video_stream_profile(
            COLOR_W, COLOR_H, OBFormat.Y16, FPS
        )
    except Exception:
        depth_profile = depth_profiles.get_default_video_stream_profile()
    config.enable_stream(depth_profile)

    print("Starting Orbbec Gemini 2 pipeline ...")
    pipeline.start(config)
    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)

    intr = _intrinsics_from_pipeline(pipeline)
    _state["intr"] = intr
    print(
        f"Color intrinsics: fx={intr.fx:.1f} fy={intr.fy:.1f} "
        f"cx={intr.cx:.1f} cy={intr.cy:.1f} ({intr.width}x{intr.height})"
    )
    print("Streaming. Click image to print depth + 3D point. 'q' to quit.")

    cv2.namedWindow("RGB+Depth")
    cv2.setMouseCallback("RGB+Depth", on_mouse)

    try:
        while True:
            frames = pipeline.wait_for_frames(100)
            if frames is None:
                continue
            frames = align.process(frames)
            if frames is None:
                continue

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame is None or depth_frame is None:
                continue

            color_bgr = _decode_color_frame(color_frame)
            depth_mm = _decode_depth_frame(depth_frame)
            _state["depth_mm"] = depth_mm

            depth_vis = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_mm, alpha=0.03), cv2.COLORMAP_JET
            )
            if depth_vis.shape[:2] != color_bgr.shape[:2]:
                depth_vis = cv2.resize(
                    depth_vis, (color_bgr.shape[1], color_bgr.shape[0])
                )

            combined = np.hstack((color_bgr, depth_vis))
            cv2.imshow("RGB+Depth", combined)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
