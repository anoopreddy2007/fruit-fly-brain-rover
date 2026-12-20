import math

from app import PRESETS, SimulationSession
from simulation.visual_memory_demo import MAX_RETURN_TICKS, OUTBOUND_TICKS, SEED


def _finish(session):
    for _ in range(2):
        session.step(count=200)
    result = session.state()["e2"]
    assert result["complete"]
    return result


def test_e2_runs_same_outbound_route_and_shows_final_error_and_actual_resets():
    session = SimulationSession()
    session.reset(visual_memory_demo=True)
    session.add_obstacle(0.0, 0.0)
    session.trigger_return_home()
    session.step(count=OUTBOUND_TICKS)
    outbound = session.state()["e2"]
    assert outbound["seed"] == SEED
    assert session.state()["obstacles"] == PRESETS["corridor"]["obstacles"]
    assert session.e2.reset_on.outbound_trail == session.e2.reset_off.outbound_trail
    assert outbound["on"]["pose"] == outbound["off"]["pose"]
    assert outbound["on"]["home_error_m"] is None

    result = _finish(session)
    assert result["off"]["reset_count"] == 0
    assert result["on"]["reset_count"] > 0
    event = result["on"]["last_reset"]
    assert event["snapshot_id"] >= 0 and event["similarity"] >= 0.94
    assert event["before_m"] != event["after_m"]
    for trial in (result["off"], result["on"]):
        error = math.hypot(trial["pose"]["x"], trial["pose"]["y"])
        assert trial["home_error_m"] == error
        assert trial["within_home_tolerance"] == (error <= result["home_tolerance_m"])

    step_count = session.state()["step"]
    assert step_count <= OUTBOUND_TICKS + MAX_RETURN_TICKS
    session.step()
    assert session.state()["step"] == step_count
    session.reset(visual_memory_demo=True)
    assert session.state()["e2"]["on"]["last_reset"] is None
    assert _finish(session) == result

    session.reset()
    assert "e2" not in session.state()
