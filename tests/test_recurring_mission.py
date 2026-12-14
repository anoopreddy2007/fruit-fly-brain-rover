import math

import numpy as np

from evaluation.experiments.integrated_forage_learning import run_seed
from simulation.recurring_mission import RecurringMission
from simulation.world import World


def place_food_in_front(mission):
    heading = mission.rover.heading
    mission.food_xy = (0.15 * math.cos(heading), 0.15 * math.sin(heading))


def test_rewards_are_events_and_learning_survives_cycle_reset():
    mission = RecurringMission(World([(1, 0, 0.3)]), (0, 0), 102, learning_enabled=True)
    mission.start_cycle(1)
    place_food_in_front(mission)
    event = mission.step()
    assert event.collected_food and event.returned_home and event.reward > 0
    assert mission.step().reward == 0
    weights = mission.mbon.weights_approach.copy()
    assert mission.mbon.weight_stats()["weight_delta_l2"] > 0
    mission.start_cycle(2)
    np.testing.assert_array_equal(weights, mission.mbon.weights_approach)
    assert not mission.dopamine.eligibility_trace.any()
    restarted = RecurringMission(mission.world, mission.food_xy, 102, learning_enabled=True)
    assert restarted.mbon.weight_stats()["weight_delta_l2"] == 0


def test_frozen_weights_remain_identical_even_on_reward():
    mission = RecurringMission(World(), (0, 0), 100, learning_enabled=False)
    mission.start_cycle(1)
    place_food_in_front(mission)
    initial = mission.mbon.weights_approach.copy(), mission.mbon.weights_avoid.copy()
    assert mission.step().reward > 0
    for before, after in zip(initial, (mission.mbon.weights_approach, mission.mbon.weights_avoid)):
        np.testing.assert_array_equal(before, after)


def test_no_food_times_out_with_no_return_error_and_replays():
    args = {"learning_enabled": False, "cycles": 2, "max_steps": 1}
    data = list(run_seed(100, **args))
    assert len(data) == 2 and data == list(run_seed(100, **args))
    assert all(not row.found_food and not row.returned_home and row.return_error_m is None for row in data)
