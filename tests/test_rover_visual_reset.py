from dataclasses import replace

import numpy as np
import pytest

from simulation.rover import Rover
from simulation.world import World


@pytest.mark.parametrize("case", ["enabled", "disabled", "blank", "ambiguous"])
def test_rover_visual_reset_requires_a_distinct_known_view(monkeypatch, case):
    rover = Rover(visual_reset_enabled=case != "disabled")
    world = World(obstacles=[(2.0, 0.4, 0.4)])
    familiar_frame = world.render_eye_frame(0.0, 0.0, 0.0)
    monkeypatch.setattr(world, "render_eye_frame", lambda *_args: familiar_frame)

    rover.step(world)
    assert rover.snapshot_graph.node_count == 1
    assert not rover.brain_telemetry["visual_reset_applied"]

    if case == "blank":
        monkeypatch.setattr(world, "render_eye_frame", lambda *_args: np.zeros_like(familiar_frame))
    elif case == "ambiguous":
        node = rover.snapshot_graph.nodes[0]
        rover.snapshot_graph.nodes.append(replace(node, node_id=1, cpu4_vector=(2.0, 0.0)))

    rover.cx.blend_visual_reset(target_displacement_xy=(1.0, 0.0), weight=1.0)
    rover.cx_output = rover.cx.decode()
    rover.home_vector.x, rover.home_vector.y = rover.cx_output.displacement_xy
    rover.return_home()
    rover.step(world)

    assert rover.brain_telemetry["visual_reset_applied"] is (case == "enabled")
    expected_x = 0.30 if case == "enabled" else 1.0
    assert rover.cx_output.displacement_xy[0] == pytest.approx(expected_x)
    assert rover.home_vector.x == pytest.approx(expected_x)

    if case == "enabled":
        rover.step(world)
        assert not rover.brain_telemetry["visual_reset_applied"]
