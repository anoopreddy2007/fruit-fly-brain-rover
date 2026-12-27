"""Exercise the live E3 sensor-to-wheel path through the simulator session."""

from copy import deepcopy
import json

import pytest

from app import SimulationSession
from navigation.estimator import WheelGeometry


def approach(enabled):
    session = SimulationSession()
    session.reset(wheel_demo=True, looming_reflex_enabled=enabled)
    assert session.state()["e3"]["eye"] is None
    session.step()
    first = deepcopy(session.state())
    assert first["e3"]["left_m_s"] == first["e3"]["right_m_s"] == 0.7
    session.step(100)
    final = deepcopy(session.state())
    json.dumps(final, allow_nan=False)
    session.step()
    assert session.state() == final
    return first, final


def test_vision_changes_wheels_before_range_override():
    first, vision = approach(True)
    control, distance = approach(False)
    assert first["e3"] == control["e3"]
    assert vision["step"] < distance["step"]
    assert vision["brain"]["looming_triggered"]
    assert vision["e3"]["source"] == "vision"
    assert distance["e3"]["source"] == "range"
    assert vision["e3"]["front_m"] > 0.35 >= distance["e3"]["front_m"]
    assert first["e3"]["eye"] != vision["e3"]["eye"]
    for state in (vision, distance):
        wheels = state["e3"]
        assert wheels["complete"]
        assert wheels["requested_m_s"] == 0.7
        left, right = wheels["left_m_s"], wheels["right_m_s"]
        assert left * right < 0
        assert (left + right) / 2 == state["speed"] == 0
        assert (right - left) / WheelGeometry().wheel_base_m == pytest.approx(state["turn_rate"])


def test_wheel_demo_locks_layout_and_resets():
    session = SimulationSession()
    session.reset(wheel_demo=True, looming_reflex_enabled=True)
    initial = deepcopy(session.state())
    session.add_obstacle(0.5, 0, 0.1)
    session.remove_obstacle(0)
    session.trigger_return_home()
    assert session.state() == initial
    session.step(10)
    session.reset(wheel_demo=True, looming_reflex_enabled=True)
    assert session.state() == initial
    session.reset()
    assert "e3" not in session.state()
