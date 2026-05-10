"""Stub for a learned VLA policy (Intel-Mac branch — no rfx, no torch).

Training a VLA needs PyTorch + a GPU, neither of which fits on this Intel
Mac in 2026. So on this branch the file is a placeholder pointing you at
the workflow you'd run on a different machine.

Workflow once you have demos:

  1. Collect demos with `python -m teleop.record_demos --out datasets/dinner-demos`
     (writes a reBot-native dataset under `datasets/`, see `teleop/recorder.py`).
  2. Move the dataset to a Linux/CUDA box (or Apple Silicon Mac with mps).
  3. Train a VLA on that dataset. The dataset format is intentionally simple
     (JSONL + .npy frames) so you can plug it into any training stack you
     prefer. A reasonable starting policy class is ACT-style or a small
     diffusion policy you author yourself in PyTorch.
  4. Save the trained policy and run inference on the *training* machine,
     streaming actions over a socket back to this Mac. The Intel Mac just
     forwards joint targets to motorbridge — no torch needed locally.

Sketch of the inference-only client this Mac would run:

    while True:
        obs = robot.observe()                # positions, velocities, rgb, depth
        action = remote_policy.infer(obs)    # HTTP/gRPC/whatever
        robot.act(action)                    # motorbridge.send_pos_vel
"""

from __future__ import annotations


def policy_status() -> str:
    return (
        "VLA training is not supported on this Intel-Mac branch. "
        "Collect demos here, train on a CUDA / Apple Silicon machine, "
        "then deploy as a remote inference service this script can call."
    )


if __name__ == "__main__":
    print(policy_status())
