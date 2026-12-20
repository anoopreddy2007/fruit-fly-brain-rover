from evaluation.experiments.looming_ablation import run_controlled_approach
from evaluation.experiments.looming_post_turn import (
    POST_TURN_TICKS,
    STUCK_WINDOW_TICKS,
    _has_low_progress,
    run_post_turn,
)


def test_post_turn_replays_the_original_approach_and_continues_both_arms():
    for enabled, first in ((False, "range"), (True, "looming")):
        approach = run_controlled_approach("head_on", 102, enabled)
        result = run_post_turn(102, enabled)
        assert result == run_post_turn(102, enabled)
        assert result.first_intervention == first
        assert result.approach_clearance_m == approach.min_clearance_m
        assert 0 < result.post_turn_ticks <= POST_TURN_TICKS
        assert result.post_turn_clearance_m is not None
        assert result.post_turn_clearance_m <= result.approach_clearance_m
        if not result.collided:
            assert result.post_turn_ticks == POST_TURN_TICKS
        if not enabled:
            assert result.post_turn_looming_overrides == 0


def test_low_progress_requires_a_full_window_and_detects_a_pause():
    moving = [(0.03 * i, 0.0) for i in range(STUCK_WINDOW_TICKS + 1)]
    assert not _has_low_progress(moving)
    assert not _has_low_progress([(0.0, 0.0)] * STUCK_WINDOW_TICKS)
    assert _has_low_progress(moving + [moving[-1]] * STUCK_WINDOW_TICKS)
