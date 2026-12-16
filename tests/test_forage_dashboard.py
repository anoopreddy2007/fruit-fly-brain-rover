import math

import pytest

from app import SimulationSession
from simulation.recurring_mission import FORAGE_CYCLES, FORAGE_MAX_STEPS


@pytest.mark.parametrize("learning", [True, False])
def test_dashboard_reports_forage_events_and_preserves_weights_between_cycles(learning):
    session = SimulationSession()
    session.reset(seed=102, forage_learning=learning)
    assert session.state()["forage"]["eye"] is None
    heading = session.rover.heading
    session.forage.food_xy = (0.15 * math.cos(heading), 0.15 * math.sin(heading))
    session.step()

    forage = session.state()["forage"]
    assert forage["cycle"] == 1
    assert forage["food_collected"]
    assert [entry["event"] for entry in forage["events"]] == ["Food collected", "Returned home"]
    assert len(forage["eye"]) == 8 and all(len(row) == 16 for row in forage["eye"])
    assert (forage["weight_delta"] > 0) is learning

    session.step()
    next_cycle = session.state()["forage"]
    assert next_cycle["cycle"] == 2 and next_cycle["cycle_steps"] == 1
    assert next_cycle["weight_delta"] == forage["weight_delta"]
    assert next_cycle["events"] == forage["events"]

    session.reset(seed=102, forage_learning=learning)
    reset_state = session.state()["forage"]
    assert reset_state["cycle"] == 1 and reset_state["cycle_steps"] == 0
    assert reset_state["events"] == [] and reset_state["weight_delta"] == 0


def test_dashboard_forage_reset_replays_same_seed_and_keeps_the_arena_fixed():
    session = SimulationSession()
    outcomes = []
    for learning in (True, False, True):
        session.reset(seed=102, forage_learning=learning)
        session.add_obstacle(1, 1)
        session.trigger_return_home()
        session.step(count=10)
        state = session.state()
        outcomes.append((state["obstacles"], state["true_pose"], state["forage"]))
    assert outcomes[0] == outcomes[1] == outcomes[2]

    session.reset(obstacles=[])
    session.step()
    assert session.state()["forage"] is None
    assert session.state()["true_pose"]["x"] > 0.0


def test_dashboard_run_stops_after_last_cycle_times_out():
    session = SimulationSession()
    session.reset(seed=102, forage_learning=False)
    session._start_forage_cycle(FORAGE_CYCLES)
    session.forage.food_xy = (100.0, 100.0)
    session.forage_cycle_steps = FORAGE_MAX_STEPS - 1
    session.step(count=5)

    state = session.state()
    assert state["step"] == 1
    assert state["forage"]["complete"]
    assert state["forage"]["events"] == [{"cycle": FORAGE_CYCLES, "event": "Timed out"}]
    session.step(count=5)
    assert session.state()["step"] == 1
