from dataclasses import replace

import pytest

from learning.familiarity import FamiliarityConfig, VisualFamiliarityController
from perception.ommatidia import OmmatidiaEncoder
from perception.snapshots import SnapshotEdge, SnapshotGraph, SnapshotNode
from simulation.world import World


def _outbound_graph():
    graph = SnapshotGraph()
    graph.edges[(0, 1)] = SnapshotEdge(0, 1)
    graph.edges[(1, 2)] = SnapshotEdge(1, 2)
    return graph


@pytest.mark.parametrize(
    "first, later, late",
    [
        ((0, 100), (1, 200), None),           # Forward order.
        ((1, 100), (1, 200), None),           # Same landmark.
        ((1, 100), (0, 2200), None),          # Expired observation.
        ((2, 100), (0, 200), (0, 2)),         # Shortcut learned on the return.
    ],
)
def test_route_check_rejects_invalid_pairs(first, later, late):
    graph = _outbound_graph()
    controller = VisualFamiliarityController(FamiliarityConfig(return_route_confirmation_ms=2000))
    controller.capture_outbound_route(graph)
    if late is not None:
        graph.edges[late] = SnapshotEdge(*late)
    assert not controller._route_allows_reset(*first)
    assert not controller._route_allows_reset(*later)


def test_repeated_anchor_sightings_do_not_extend_the_confirmation_window():
    controller = VisualFamiliarityController(FamiliarityConfig(return_route_confirmation_ms=2000))
    controller.capture_outbound_route(_outbound_graph())
    assert not controller._route_allows_reset(1, 100)
    assert not controller._route_allows_reset(1, 1900)
    assert not controller._route_allows_reset(0, 2200)


def test_two_distinct_nearby_landmarks_in_reverse_order_allow_a_reset(monkeypatch):
    frame = OmmatidiaEncoder().encode(
        World([(2.0, 0.4, 0.4)]).render_eye_frame(0.0, 0.0, 0.0), t_ms=100
    )
    graph = _outbound_graph()
    graph.nodes = [
        SnapshotNode(index, frame.grid, 0.0, (0.1 * index, 0.0), 0)
        for index in range(3)
    ]
    controller = VisualFamiliarityController(FamiliarityConfig(
        reset_position_limit_m=0.25, reset_confirmation_frames=2,
        return_route_confirmation_ms=2000,
    ))
    controller.capture_outbound_route(graph)
    current_match = graph.nodes[1]

    def match(*, grid, graph, candidate_heading_rad, node_peaks):
        node_peaks[current_match.node_id] = 1.0
        return 1.0, current_match, 1.0

    monkeypatch.setattr(controller, "_scan_offset_familiarity", match)
    first = controller.evaluate(frame, graph, 0.0, (0.1, 0.0))
    assert first.reset_guard_reason == "awaiting_confirmation"
    anchor = controller.evaluate(replace(frame, t_ms=200), graph, 0.0, (0.1, 0.0))
    assert not anchor.should_reset and anchor.reset_guard_reason == "awaiting_route_confirmation"

    current_match = graph.nodes[0]
    pending = controller.evaluate(replace(frame, t_ms=300), graph, 0.0, (0.1, 0.0))
    assert pending.reset_guard_reason == "awaiting_confirmation"
    accepted = controller.evaluate(replace(frame, t_ms=400), graph, 0.0, (0.1, 0.0))
    assert accepted.should_reset and accepted.matched_node_id == 0
