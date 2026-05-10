"""Hardware adapters for the mind-reading-dinner-robot.

Importing this package registers the `rebot_b601_dm` driver with rfx so
`rfx.RealRobot(rebot_config)` resolves to our Motorbridge-backed driver.
"""

from .rebot_driver import RebotBackend, register

register()

__all__ = ["RebotBackend", "register"]
