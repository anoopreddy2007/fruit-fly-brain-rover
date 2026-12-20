import math

import pytest

from evaluation.experiments.live_visual_reset import run_pair, score_reset


@pytest.mark.parametrize("after, effect", [(5.0, "helped"), (7.0, "hurt"), (6.0005, "neutral")])
def test_reset_scoring_compares_both_estimates_with_the_observation_pose(after, effect):
    record = score_reset(200, {
        "tick": 40,
        "snapshot_id": 1,
        "similarity": 0.99,
        "position": (5.0, 0.0),
        "position_before": (6.0, 0.0),
        "position_after": (after, 0.0),
    })
    assert record["effect"] == effect
    assert record["position_error_before_m"] == 1.0
    assert record["position_error_after_m"] == abs(after - 5.0)


def test_live_pair_replays_and_reports_only_accepted_resets():
    off, on, events = pair = run_pair(107)
    assert pair == run_pair(107)
    assert off.resets == 0
    assert on.resets == len(events) == 4
    assert math.isclose(off.final_home_error_m, 0.077, abs_tol=0.001)
    assert math.isclose(on.final_home_error_m, 0.729, abs_tol=0.001)
    assert off.success_within_025m and not on.success_within_025m
    for record in events:
        assert record["tick"] > 35
        assert record["seed"] == 107
        assert record["similarity"] >= 0.94
