import pytest

from perception.looming import ReflexAdvisory
from safety.governor import MotionCommand, apply_safety
from simulation.rover import Rover
from simulation.world import World


def test_range_override_has_priority_over_looming():
    advisory = ReflexAdvisory(True, -0.35, -0.85, 1.0, False)
    result = apply_safety(MotionCommand(1.0, 0.0), 0.3, looming_advisory=advisory)
    assert result == MotionCommand(0.0, 1.0)


@pytest.mark.parametrize("enabled", [False, True])
def test_rover_applies_live_looming_advisory_to_forward_motion(monkeypatch, enabled):
    rover = Rover(looming_reflex_enabled=enabled)
    advisory = ReflexAdvisory(True, -0.35, -0.85, 1.0, False)
    monkeypatch.setattr(rover.looming_reflex, "step", lambda *_args: advisory)

    _, command = rover.step(World(obstacles=[]))
    if enabled:
        assert command == MotionCommand(0.0, -0.85)
    else:
        assert command.speed > 0.0
