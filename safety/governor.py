from dataclasses import dataclass


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from perception.looming import ReflexAdvisory


@dataclass
class MotionCommand:
    speed: float
    turn_rate: float


def apply_safety(
    command: MotionCommand,
    front_distance: float | None,
    threshold: float = 0.7,
    *,
    looming_advisory: "ReflexAdvisory | None" = None,
) -> MotionCommand:
    """Apply the range override first, then consider the visual reflex."""
    if front_distance is not None and front_distance <= threshold:
        return MotionCommand(speed=0.0, turn_rate=1.0)

    if (
        command.speed > 0.0
        and looming_advisory is not None
        and looming_advisory.triggered
        and not looming_advisory.lesioned
    ):
        # The visual advisory describes the front of the rover only.
        return MotionCommand(speed=0.0, turn_rate=looming_advisory.turn_cmd)

    return command
