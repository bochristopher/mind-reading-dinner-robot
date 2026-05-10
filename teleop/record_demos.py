"""Teleop + demo recording for the reBot-DevArm.

Two roles:

  * leader   - any arm whose joints the human moves (Star Arm 102 etc).
  * follower - the reBot B601-DM, which mirrors leader joint positions.

At each control tick we:

  1. Read leader joint positions.
  2. Send them as targets to the follower.
  3. Snap the Orbbec frame.
  4. Append a frame to a reBot-native dataset on disk
     (`teleop/recorder.py::EpisodeRecorder` — JSONL + .npy, no LeRobot).

Pass `--mock` and the same loop runs against MockBackend so you can test the
recorder end-to-end before any hardware is plugged in.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

import hardware  # registers the rebot driver
import rfx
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
    follower = rfx.RealRobot(follower_cfg, robot_type="rebot_b601_dm")

    # Leader is optional; in mock mode we drive a small sinusoid so the
    # recorded dataset isn't all-zeros.
    leader = None
    if not args.mock and args.leader_port:
        # Plug your leader-arm reader here. The contract is:
        #   leader.read_positions() -> torch.Tensor of length action_dim
        # See hardware/rebot_driver.py for the same shape on the follower.
        raise NotImplementedError(
            "Plug your leader-arm reader here. The reBot-DevArm leader "
            "interface lives in hardware/rebot_driver.py — duplicate it "
            "for whatever leader you're using."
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
    home = follower_cfg.hardware.get("home_positions") or [0.0] * follower_cfg.action_dim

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
                    target = torch.tensor(home, dtype=torch.float32)
                    target[0] = home[0] + 0.2 * np.sin(t)

                follower.act(target.unsqueeze(0))

                obs = follower.observe()
                state_np = obs["state"][0, : follower_cfg.state_dim].detach().cpu().numpy()
                action_np = target.detach().cpu().numpy()
                images = {}
                if "images" in obs:
                    images["gemini2"] = obs["images"][0, 0].detach().cpu().numpy().astype(np.uint8)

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
