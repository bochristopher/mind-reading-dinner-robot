"""Native skills package.

Each skill is a plain Python function with a Google-style docstring; it gets
auto-converted into an Anthropic tool spec by `lib.agent.skills_to_tools()`.
No rfx imports — runs on Python 3.12 + numpy.
"""

from .dinner_skills import build_skills

__all__ = ["build_skills"]
