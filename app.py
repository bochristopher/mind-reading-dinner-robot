"""Mind-reading dinner robot — native Anthropic agent entrypoint.

    python app.py "the spicy one"
    python app.py --mock --interactive
    python app.py --verbose "what would I put on toast"

Wires:
    hardware.RebotRobot(load_rebot_config())     <- motorbridge or mock
        |
        v
    skills.build_skills(robot)                    <- plain Python skills
        |
        v
    lib.agent.MindReadingAgent(skills=...)        <- Anthropic tool-use loop
        |
        v
    agent.execute("the spicy one")

No rfx-sdk / torch dependency — runs on Python 3.12 + Intel Mac.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from hardware import RebotRobot
from lib.agent import DEFAULT_MODEL, AgentConfig, MindReadingAgent
from lib.config import load_rebot_config
from skills import build_skills


def build_agent(*, mock: bool, model: str = DEFAULT_MODEL, verbose: bool = False) -> MindReadingAgent:
    config = load_rebot_config()
    config.hardware["mock"] = mock
    robot = RebotRobot(config)
    skills = build_skills(robot)
    return MindReadingAgent(
        skills=skills,
        model=model,
        config=AgentConfig(model=model, verbose=verbose),
    )


def _should_mock() -> bool:
    """Auto-detect: if motorbridge is missing, mock by default."""
    try:
        import motorbridge  # noqa: F401
        return False
    except ImportError:
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hint", nargs="?", help="Natural-language hint for the object to pick.")
    parser.add_argument("--mock", action="store_true", help="Force MockBackend (no hardware).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"LLM model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--interactive", "-i", action="store_true", help="REPL: type hints until EOF.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print each tool call.")
    args = parser.parse_args(argv)

    if not args.hint and not args.interactive:
        parser.error("Provide a hint, or use --interactive.")

    mock = args.mock or _should_mock()
    if mock and not args.mock:
        print("[app] motorbridge not available — using MockBackend.", file=sys.stderr)

    agent = build_agent(mock=mock, model=args.model, verbose=args.verbose)

    if args.interactive:
        print(f"[app] agent ready (model={args.model}, mock={mock}). Ctrl+D to exit.")
        try:
            while True:
                try:
                    hint = input("> ").strip()
                except EOFError:
                    break
                if not hint:
                    continue
                print(agent.execute(hint))
        except KeyboardInterrupt:
            print()
        return 0

    print(agent.execute(args.hint))
    return 0


if __name__ == "__main__":
    env_path = Path(__file__).parent / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())
    sys.exit(main())
