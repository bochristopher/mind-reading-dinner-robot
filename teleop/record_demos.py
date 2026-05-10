"""Teleop + demo recording for the reBot-DevArm.

Two roles:

  * leader   - any arm whose joints the human moves (SO-101 or any other).
  * follower - the reBot B601-DM, which mirrors leader joint positions.

At each control tick we:

  1. Read leader joint positions.
  2. Send them as targets to the follower.
  3. Snap the Orbbec frame.
  4. Append a frame to a reBot-native dataset on disk
     (`teleop/recorder.py::EpisodeRecorder` — JSONL + .npy, no LeRobot).

Pass `--mock` and the same loop runs against MockBackend so you can test the
recorder end-to-end before any hardware is plugged in.

Native (no rfx / torch) — works on Python 3.12 + Intel Mac.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from hardware import RebotRobot
from lib.config import load_rebot_config
from teleop.recorder import EpisodeRecorder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="datasets/dinner-demos", help="Output dataset dir")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--duration", type=float, default=20.0, help="Seconds per episode")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--task", default="pick-the-spicy-one")
    parser.add_argument("--leader-port", default=None, help="Leader arm USB/CAN port (omit in --mock)")
    parser.add_argument("--mock", action="store_true", help="Mock both arms (no hardware)")
    args = parser.parse_args(argv)

    follower_cfg = load_rebot_config()
    follower_cfg.hardware["mock"] = args.mock
    follower = RebotRobot(follower_cfg)

    leader = None
    if not args.mock and args.leader_port:
        # Plug your leader-arm reader here. The contract is:
        #   leader.read_positions() -> np.ndarray of length action_dim
        # See hardware/rebot_driver.py for the same shape on the follower.
        raise NotImplementedError(
            "Plug your leader-arm reader here. SO-101 uses Feetech servos over "
            "serial; you'll need an SDK like feetech-servo-sdk or scservo_sdk. "
            "Mirror the structure of hardware/rebot_driver.py for read_state."
        )

    recorder = EpisodeRecorder(
        Path(args.out),
        robot_meta={
            "name": follower_cfg.name,
            "state_dim": follower_cfg.state_dim,
            "action_dim": follower_cfg.action_dim,
            "joints": [j.name for j in follower_cfg.joints],
            "control_freq_hz": follower_cfg.control_freq_hz,
        },
    )

    print(
        f"[record] {args.episodes} episode(s) of '{args.task}' @ {args.fps}Hz, "
        f"mock={args.mock}, out={args.out}"
    )

    follower.reset()
    dt = 1.0 / args.fps
    home = list(follower_cfg.hardware.get("home_positions") or [0.0] * follower_cfg.action_dim)

    try:
        for ep in range(args.episodes):
            recorder.start_episode(task=args.task, fps=args.fps)
            t_end = time.monotonic() + args.duration
            while time.monotonic() < t_end:
                t0 = time.monotonic()

                if leader is not None:
                    target = leader.read_positions()
                else:
                    t = time.monotonic()
                    target = np.array(home, dtype=np.float32)
                    target[0] = home[0] + 0.2 * np.sin(t)

                follower.act(target)

                obs = follower.observe()
                state_np = np.concatenate([obs["positions"], obs.get("velocities", np.zeros_like(obs["positions"]))])
                action_np = np.asarray(target, dtype=np.float32)
                images = {}
                if "rgb" in obs:
                    images["gemini2"] = obs["rgb"].astype(np.uint8)

                recorder.add_frame(state=state_np, action=action_np, images=images)

                elapsed = time.monotonic() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)

            n = recorder.save_episode()
            print(f"[record] Episode {ep + 1}/{args.episodes} done ({n} frames).")
    finally:
        follower.disconnect()
        if leader is not None:
            leader.disconnect()

    return 0


if __name__ == "__main__":
    sys.exit(main())
