from dataclasses import replace

import pytest

from simulation.rover import Rover
from simulation.world import World


def _set_flow(monkeypatch, rover, correction, *, valid=True):
    empty = rover.optic_flow.update(None)
    flow = replace(empty, optomotor_yaw_cmd=correction, valid=valid)
    monkeypatch.setattr(rover.optic_flow, "update", lambda *_args: flow)


@pytest.mark.parametrize("correction", [-1.0, 1.0])
def test_optomotor_corrects_exploration_and_respects_turn_limit(monkeypatch, correction):
    rover = Rover(optomotor_enabled=True)
    world = World(obstacles=[])
    _set_flow(monkeypatch, rover, correction)
    _, command = rover.step(world)
    assert command.turn_rate == pytest.approx(0.35 * rover.turn_rate * correction)

    monkeypatch.setattr(rover, "_analyze_rays", lambda _rays: (5.0, correction * rover.turn_rate, 5.0, 5.0))
    _, command = rover.step(world)
    assert command.turn_rate == pytest.approx(correction * rover.turn_rate)


def test_optomotor_ignores_missing_frame_after_a_correction(monkeypatch):
    rover = Rover(optomotor_enabled=True)
    world = World(obstacles=[])
    estimate = rover.optic_flow.update
    _set_flow(monkeypatch, rover, 1.0)
    _, corrected = rover.step(world)
    assert corrected.turn_rate > 0.0

    monkeypatch.setattr(rover.optic_flow, "update", estimate)
    monkeypatch.setattr(world, "render_eye_frame", lambda *_args: None)
    _, uncorrected = rover.step(world)
    assert uncorrected.turn_rate == 0.0


@pytest.mark.parametrize("mode", ["baseline", "avoidance", "recovery"])
def test_optomotor_preserves_baseline_and_obstacle_maneuvers(monkeypatch, mode):
    world = World(obstacles=[(0.65, 0.0, 0.3)] if mode == "avoidance" else [])
    control = Rover()
    rover = Rover(optomotor_enabled=mode != "baseline")
    for candidate in (control, rover):
        _set_flow(monkeypatch, candidate, 1.0)
        if mode == "recovery":
            candidate._start_recovery(world)

    _, expected = control.step(world)
    _, actual = rover.step(world)
    if mode == "avoidance":
        assert rover.avoiding_obstacle
    if mode == "recovery":
        assert rover.recovering
    assert actual == expected
