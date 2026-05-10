"""Mind-reading dinner robot — Reflex Agent entrypoint.

    python app.py "the spicy one"
    python app.py --mock "the one I'd put on toast"
    python app.py --interactive

Wires:

    rfx.RealRobot(rebot_b601_dm)            <- our hardware/rebot_driver.py
        |                                       (registered with rfx.drivers)
        v
    skills/dinner_skills.build_skills(robot) <- @rfx.skill atoms
        |
        v
    rfx.Agent(model=ANTHROPIC_MODEL, skills=...)
        |
        v
    agent.execute("the spicy one")          <- LLM picks skills, executes them

This is the "agent path" of Option B (ships today, no training data needed).
The "learned-policy path" lives in `policies/vla_policy.py` and replaces the
skills layer with a single trained VLA.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Side-effect: registers `rebot_b601_dm` with rfx.drivers.
import hardware  # noqa: F401
import rfx

from lib.config import load_rebot_config
from skills import build_skills

DEFAULT_MODEL = os.environ.get("RFX_AGENT_MODEL", "claude-sonnet-4-20250514")
DEFAULT_SYSTEM_PROMPT = """You are the brain of a tabletop dinner-picking robot.

You have a fixed Orbbec Gemini 2 RGB-D camera looking down at the workspace and
a 6-DOF reBot arm with a gripper. The user types short, ambiguous hints like
"the spicy one" or "what I'd put on toast". Your job:

  1. Call look_at_table to capture a fresh frame.
  2. Call find_object(hint) with the user's hint to ground it to a 3D point.
  3. Call pick_at_last_target to execute the pick.
  4. Optionally call gripper("open") to release.

Be terse. Report what you saw and what you did in 1-2 sentences. If a skill
fails or refuses, say so plainly — never lie about success.
"""


def build_agent(*, mock: bool, model: str = DEFAULT_MODEL) -> rfx.Agent:
    config = load_rebot_config()
    config.hardware["mock"] = mock
    robot = rfx.RealRobot(config, robot_type="rebot_b601_dm")
    skills = build_skills(robot)
    agent = rfx.Agent(
        model=model,
        skills=skills,
        robot=robot,
        config=rfx.agent.AgentConfig(
            model=model,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            max_tool_calls=10,
            verbose=False,
        ),
    )
    return agent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hint", nargs="?", help="Natural-language hint for the object to pick.")
    parser.add_argument("--mock", action="store_true", help="Force MockBackend (no hardware).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"LLM model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--interactive", action="store_true", help="REPL: type hints until EOF.")
    args = parser.parse_args(argv)

    if not args.hint and not args.interactive:
        parser.error("Provide a hint, or use --interactive.")

    # Auto-mock if explicitly asked, or if Motorbridge is missing.
    mock = args.mock or _should_mock()
    if mock and not args.mock:
        print("[app] Motorbridge SDK not found — running with MockBackend.", file=sys.stderr)

    agent = build_agent(mock=mock, model=args.model)

    if args.interactive:
        print(f"[app] Reflex agent ready (model={args.model}, mock={mock}). Ctrl+D to exit.")
        try:
            while True:
                hint = input("> ").strip()
                if not hint:
                    continue
                print(agent.execute(hint))
        except (EOFError, KeyboardInterrupt):
            print()
        return 0

    print(agent.execute(args.hint))
    return 0


def _should_mock() -> bool:
    """Auto-detect: if Motorbridge is missing, mock by default."""
    try:
        import motorbridge  # noqa: F401
        return False
    except ImportError:
        return True


if __name__ == "__main__":
    # Load .env if present (so MOLMO_*, ANTHROPIC_API_KEY come through).
    env_path = Path(__file__).parent / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

    sys.exit(main())
