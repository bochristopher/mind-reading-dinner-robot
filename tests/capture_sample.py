#!/usr/bin/env python3
"""Capture a single frame from the RealSense and save as sample.jpg."""

import cv2
import numpy as np
import pyrealsense2 as rs

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipe.start(cfg)

# Let auto-exposure settle
for _ in range(30):
    pipe.wait_for_frames()

frames = pipe.wait_for_frames()
color = frames.get_color_frame()
img = np.asanyarray(color.get_data())

path = "tests/sample.jpg"
cv2.imwrite(path, img)
print(f"Saved {path} ({img.shape[1]}x{img.shape[0]})")

pipe.stop()
