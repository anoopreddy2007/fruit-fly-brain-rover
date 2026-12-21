from dataclasses import replace
import math

from evaluation.experiments.guarded_visual_reset import run_group
from learning.familiarity import FamiliarityConfig, VisualFamiliarityController
from perception.ommatidia import OmmatidiaEncoder
from perception.snapshots import SnapshotGraph
from simulation.world import World


def test_guard_rejects_distant_match_and_waits_for_two_fresh_observations():
    world = World(obstacles=[(2.0, 0.4, 0.4)])
    frame = OmmatidiaEncoder().encode(world.render_eye_frame(0.0, 0.0, 0.0), t_ms=100)
    graph = SnapshotGraph()
    graph.step(frame, est_heading_rad=0.0, cpu4_vector=(0.10, 0.0))
    controller = VisualFamiliarityController(FamiliarityConfig(
        reset_position_limit_m=0.25, reset_confirmation_frames=2,
    ))

    distant = controller.evaluate(frame, graph, 0.0, (0.40, 0.0))
    assert distant.best_familiarity > 0.95
    assert not distant.should_reset and distant.reset_guard_reason == "position_limit"
    assert controller.evaluate(frame, graph, 0.0, (0.0, 0.0)).reset_guard_reason == "awaiting_confirmation"
    assert not controller.evaluate(frame, graph, 0.0, (0.0, 0.0)).should_reset
    assert not controller.evaluate(None, graph, 0.0, (0.0, 0.0)).should_reset
    assert not controller.evaluate(replace(frame, t_ms=200), graph, 0.0, (0.0, 0.0)).should_reset
    confirmed = controller.evaluate(replace(frame, t_ms=300), graph, 0.0, (0.0, 0.0))
    assert confirmed.should_reset and confirmed.reset_guard_reason is None
    assert math.isclose(confirmed.reset_cpu4_vector[0], 0.07)


def test_guard_comparison_preserves_current_corridor_result():
    (off, current, guarded), events = run_group("corridor", 200)
    assert off.reset_count == off.rejected_frames == current.rejected_frames == 0
    assert off.success_within_025m and not current.success_within_025m
    assert guarded.rejected_frames > 0
    assert all(event["mode"] in ("current", "guarded") for event in events)
    assert len(events) == current.reset_count + guarded.reset_count
