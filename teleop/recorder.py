"""reBot-native episode recorder.

Writes a self-contained directory per episode:

    datasets/<repo_id>/
    +- meta.json                    # robot config snapshot, version
    +- episode_0000/
    |  +- manifest.json             # task, started_at, n_frames, fps
    |  +- control.jsonl             # one line / step: {t, state, action}
    |  +- cameras/
    |     +- gemini2/0000.npy       # per-frame uint8 RGB arrays
    |     +- gemini2/0001.npy
    +- episode_0001/...

Format is intentionally trivial — JSON Lines + numpy. No third-party dataset
framework, no LeRobot. Trainers can mmap the .npy files directly and parse
control.jsonl line-by-line. When you eventually pick a VLA training stack,
write a one-shot converter from this format to whatever it wants.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


class EpisodeRecorder:
    """Thread-safe per-episode recorder. One instance covers many episodes.

    Usage:
        rec = EpisodeRecorder("datasets/my-demos", robot_meta={"name": "rebot_b601_dm"})
        rec.start_episode(task="pick-spicy", fps=30)
        for ... in control_loop:
            rec.add_frame(state=..., action=..., images={"gemini2": rgb})
        rec.save_episode()
    """

    SCHEMA_VERSION = "rebot-demos-v1"

    def __init__(
        self,
        root: str | Path,
        *,
        robot_meta: dict[str, Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._episode_idx = self._next_episode_idx()
        self._active_dir: Path | None = None
        self._control_handle = None
        self._frame_count = 0
        self._camera_counts: dict[str, int] = {}
        self._task: str | None = None
        self._fps: int | None = None
        self._t0: float | None = None

        meta_path = self.root / "meta.json"
        if not meta_path.exists():
            meta_path.write_text(
                json.dumps(
                    {
                        "schema": self.SCHEMA_VERSION,
                        "created_at_utc": datetime.now(UTC).isoformat(),
                        "robot": robot_meta or {},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    def _next_episode_idx(self) -> int:
        existing = sorted(p for p in self.root.glob("episode_*") if p.is_dir())
        return len(existing)

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._active_dir is not None

    def start_episode(self, *, task: str, fps: int) -> Path:
        with self._lock:
            if self._active_dir is not None:
                raise RuntimeError("Episode already active")
            ep_dir = self.root / f"episode_{self._episode_idx:04d}"
            ep_dir.mkdir(parents=True, exist_ok=False)
            (ep_dir / "cameras").mkdir(parents=True, exist_ok=True)
            self._active_dir = ep_dir
            self._control_handle = open(ep_dir / "control.jsonl", "w", encoding="utf-8")
            self._frame_count = 0
            self._camera_counts = {}
            self._task = task
            self._fps = fps
            self._t0 = datetime.now(UTC).timestamp()
            (ep_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": self.SCHEMA_VERSION,
                        "task": task,
                        "fps": fps,
                        "started_at_utc": datetime.now(UTC).isoformat(),
                        "n_frames": 0,
                        "cameras": [],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return ep_dir

    def add_frame(
        self,
        *,
        state: np.ndarray,
        action: np.ndarray,
        images: dict[str, np.ndarray] | None = None,
        t: float | None = None,
    ) -> None:
        with self._lock:
            if self._active_dir is None or self._control_handle is None:
                raise RuntimeError("No active episode")

            line = {
                "t": float(t) if t is not None else (self._frame_count / float(self._fps or 30)),
                "state": np.asarray(state, dtype=np.float32).tolist(),
                "action": np.asarray(action, dtype=np.float32).tolist(),
            }
            self._control_handle.write(json.dumps(line) + "\n")

            if images:
                for name, img in images.items():
                    cam_dir = self._active_dir / "cameras" / name
                    cam_dir.mkdir(parents=True, exist_ok=True)
                    idx = self._camera_counts.get(name, 0)
                    np.save(
                        cam_dir / f"{idx:04d}.npy",
                        np.asarray(img, dtype=np.uint8),
                        allow_pickle=False,
                    )
                    self._camera_counts[name] = idx + 1

            self._frame_count += 1

    def save_episode(self) -> int:
        with self._lock:
            if self._active_dir is None or self._control_handle is None:
                raise RuntimeError("No active episode")

            self._control_handle.close()
            manifest_path = self._active_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["n_frames"] = self._frame_count
            manifest["cameras"] = sorted(self._camera_counts.keys())
            manifest["camera_frame_counts"] = dict(self._camera_counts)
            manifest["finished_at_utc"] = datetime.now(UTC).isoformat()
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            n = self._frame_count
            self._active_dir = None
            self._control_handle = None
            self._frame_count = 0
            self._camera_counts = {}
            self._task = None
            self._fps = None
            self._t0 = None
            self._episode_idx += 1
            return n
