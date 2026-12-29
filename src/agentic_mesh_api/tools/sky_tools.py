"""Demo weather and sky condition tools for ADK agents."""

import logging
import random

logger = logging.getLogger("mywebsite_api.tools.sky_tools")

SKY_COLORS = ("black", "dark gray", "blue")


def get_sky_conditions(location: str = "local") -> dict[str, str]:
    """Return the current sky color for the given location.

    Args:
        location: City or region to check sky conditions for. Defaults to "local".

    Returns:
        A dictionary containing ``location`` and ``color`` (randomly chosen
        from ``"black"``, ``"dark gray"``, or ``"blue"``).
    """
    color = random.choice(SKY_COLORS)
    logger.info("Checked sky conditions", extra={"location": location, "color": color})
    return {"location": location, "color": color}
