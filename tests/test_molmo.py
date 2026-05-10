#!/usr/bin/env python3
"""Smoke test: image + hint -> annotated keypoint jpg.

Usage:
    python tests/test_molmo.py photo.jpg "the red one"

Outputs:
    tests/output_annotated.jpg  (input image with a green circle at the grounded point)
"""

import os
import sys

# .env loading (no extra dependency)
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
if os.path.exists(env_path):
    for line in open(env_path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
from lib.grounding import ground


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <image_path> <hint>")
        sys.exit(1)

    image_path = sys.argv[1]
    hint = sys.argv[2]

    if not os.path.exists(image_path):
        print(f"ERROR: {image_path} not found")
        sys.exit(1)

    print(f"Grounding '{hint}' on {image_path} ...")
    px, py = ground(image_path, hint)
    print(f"Result: pixel ({px}, {py})")

    # Annotate and save
    img = cv2.imread(image_path)
    cv2.circle(img, (px, py), 12, (0, 255, 0), 3)
    cv2.putText(img, f"({px},{py})", (px + 15, py - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    out_path = os.path.join(os.path.dirname(__file__), "output_annotated.jpg")
    cv2.imwrite(out_path, img)
    print(f"Annotated image saved to {out_path}")


if __name__ == "__main__":
    main()
