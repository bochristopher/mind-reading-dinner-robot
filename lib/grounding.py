"""Zero-shot keypoint grounding via self-hosted Molmo 7B-D on Modal/vLLM.

The Modal app at `infra/modal/molmo_vllm.py` exposes an OpenAI-compatible
endpoint. We hit `/v1/chat/completions` with the image inlined as a base64
data URI and the prompt "Point to <hint>". Molmo replies with a `<point>` tag
whose `x`, `y` are percentages of image width/height; we convert to pixels.
"""

import base64
import mimetypes
import os
import re
import sys

import requests
from PIL import Image

SERVED_MODEL_NAME = "molmo"
DEFAULT_TIMEOUT_S = int(os.environ.get("MOLMO_TIMEOUT_S", "600"))


def _require_env(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        print(
            f"ERROR: {name} not set. See infra/modal/README.md for deploy steps.",
            file=sys.stderr,
        )
        sys.exit(1)
    return val


def _image_data_uri(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    if mime is None:
        mime = "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _image_size(image_path: str) -> tuple[int, int]:
    with Image.open(image_path) as img:
        return img.size  # (width, height)


def ground(image_path: str, hint: str) -> tuple[int, int]:
    """Return (x, y) pixel coordinates of `hint` in `image_path`.

    Fails loudly: any non-200 response or unparseable model output raises.
    """
    endpoint = _require_env("MOLMO_ENDPOINT_URL").rstrip("/")
    api_key = _require_env("MOLMO_API_KEY")

    w, h = _image_size(image_path)
    data_uri = _image_data_uri(image_path)

    payload = {
        "model": SERVED_MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": f"Point to {hint}"},
                ],
            }
        ],
        "max_tokens": 256,
        "temperature": 0.0,
    }

    resp = requests.post(
        f"{endpoint}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=DEFAULT_TIMEOUT_S,
    )
    if resp.status_code != 200:
        raise RuntimeError(
            f"Molmo endpoint error {resp.status_code}: {resp.text[:500]}"
        )

    try:
        text = resp.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as e:
        raise RuntimeError(f"Unexpected response shape: {resp.text[:500]}") from e

    return _parse_point(text, w, h)


_POINT_RE = re.compile(r'<point\s+x="([\d.]+)"\s+y="([\d.]+)"', re.IGNORECASE)
_POINTS_FIRST_RE = re.compile(
    r'<points\b[^>]*?\bx1="([\d.]+)"[^>]*?\by1="([\d.]+)"', re.IGNORECASE
)


def _parse_point(text: str, w: int, h: int) -> tuple[int, int]:
    """Extract pixel coords from Molmo's `<point>` (or `<points>`) tag.

    Molmo emits coordinates as percentages (0-100) of the image.
    """
    match = _POINT_RE.search(text) or _POINTS_FIRST_RE.search(text)
    if not match:
        raise ValueError(f"No <point> tag in Molmo response: {text!r}")

    pct_x, pct_y = float(match.group(1)), float(match.group(2))
    px = int(round(pct_x / 100.0 * w))
    py = int(round(pct_y / 100.0 * h))
    px = max(0, min(w - 1, px))
    py = max(0, min(h - 1, py))
    return px, py
