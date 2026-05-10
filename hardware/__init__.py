"""Native hardware adapters for the Intel-Mac branch.

No rfx imports — works on Python 3.12 without torch / rfx-sdk.
"""

from .rebot_driver import MockBackend, MotorbridgeBackend, RebotRobot

__all__ = ["RebotRobot", "MockBackend", "MotorbridgeBackend"]
