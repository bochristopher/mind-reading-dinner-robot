"""Stub for a learned VLA policy (Option B, learned-policy path).

Workflow once you have demos:

  1. Collect demos with `python -m teleop.record_demos --out datasets/dinner-demos`
     (writes a reBot-native dataset under `datasets/`, see `teleop/recorder.py`).
  2. Train a VLA on that dataset. The dataset format is intentionally simple
     (JSONL + .npy frames) so you can plug it into any training stack you
     prefer. A reasonable starting policy class is ACT-style or a small
     diffusion policy you author yourself in PyTorch.
  3. Save the trained policy via `policy.save("runs/dinner-vla-v1", robot_config=cfg)`
     so the artifact is self-describing (rfx_config.json + model.safetensors).
  4. `rfx deploy runs/dinner-vla-v1 --robot rebot_b601_dm` (or use the
     Python entry point in `deploy_trained()` below).

Until step 2 produces a checkpoint, this module just exposes a `LanguageHoldPolicy`
that hands the language token straight to the agent skill loop and freezes the
arm — useful for end-to-end smoke tests of the rfx.deploy path.
"""

from __future__ import annotations

from typing import Any

import torch

import rfx


@rfx.policy
def language_hold():
    """Smoke-test policy: hold the home pose, log incoming language tokens.

    Replace this with the loaded VLA once you have one. The signature
    (callable: dict -> tensor) is the contract; rfx.deploy doesn't care
    whether the body is a placeholder or a 3B-parameter VLA.
    """

    class _Policy:
        def __init__(self) -> None:
            self.last_lang: torch.Tensor | None = None

        def __call__(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
            self.last_lang = obs.get("language", None)
            return torch.zeros(1, 7, dtype=torch.float32)

    return _Policy()


def deploy_trained(artifact_path: str, *, mock: bool = False) -> Any:
    """Load a saved VLA artifact and run rfx.deploy on the reBot.

    The artifact directory must follow the rfx layout
    (rfx_config.json + model.safetensors + normalizer.json) — see
    `rfx.push_policy` / `policy.save()` in the rfx docs.
    """
    import hardware  # registers the driver

    from lib.config import load_rebot_config
    cfg = load_rebot_config()
    cfg.hardware["mock"] = mock

    return rfx.deploy(
        artifact_path,
        robot=cfg if not mock else "rebot_b601_dm",
        rate_hz=cfg.control_freq_hz,
        mock=mock,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", help="Saved policy dir or hf:// URL.")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    stats = deploy_trained(args.artifact, mock=args.mock)
    print(f"iterations={stats.iterations}, overruns={stats.overruns}, "
          f"jitter p50={stats.p50_jitter_s:.4f}s p95={stats.p95_jitter_s:.4f}s")
