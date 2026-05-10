"""Composable skills exposed to the LLM agent via `@rfx.skill`.

`build_skills(robot)` binds an rfx-shaped robot (real or mock) and returns a
list of skills ready to register with `rfx.Agent`. Every skill operates on a
single shared robot handle so the agent can chain them naturally:

    >>> robot = rfx.RealRobot(load_rebot_config())
    >>> agent = rfx.Agent(skills=build_skills(robot), model="claude-sonnet-4")
    >>> agent.execute("pick the spicy one and put it in front of me")

Most skills are hardware-free in mock mode — Molmo grounding is the one
exception, and it gracefully no-ops if `MOLMO_ENDPOINT_URL` is unset.
"""

from .dinner_skills import build_skills

__all__ = ["build_skills"]
