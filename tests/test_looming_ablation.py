from evaluation.experiments.looming_ablation import ObservedRover, run_controlled_approach, run_encounter
from perception.looming import ReflexAdvisory
from safety.governor import MotionCommand


def test_empty_control_and_seeded_replay():
    off = run_encounter("empty", 100, False, ticks=20)
    on = run_encounter("empty", 100, True, ticks=20)
    assert not off.collided and not on.collided
    assert off.looming_interventions == on.looming_interventions == 0
    encounter = run_encounter("head_on", 100, True, ticks=20)
    assert encounter == run_encounter("head_on", 100, True, ticks=20)


def test_range_override_is_active_in_both_arms():
    for enabled in (False, True):
        rover = ObservedRover(looming_reflex_enabled=enabled)
        if enabled:
            rover._looming_advisory = ReflexAdvisory(True, -0.35, -0.85, 1.0, False)
        _, applied = rover._execute(MotionCommand(0.5, 0), 0.1, None, front_dist=0.2)
        assert applied == MotionCommand(0, 1)
        assert rover.range_interventions == 1
        assert rover.looming_interventions == 0


def test_controlled_approach_uses_real_vision_before_range_override():
    off = run_controlled_approach("head_on", 102, False)
    on = run_controlled_approach("head_on", 102, True)
    assert off == run_controlled_approach("head_on", 102, False)
    assert on == run_controlled_approach("head_on", 102, True)
    assert not off.collided and not on.collided
    assert (off.range_interventions, off.looming_interventions) == (1, 0)
    assert (on.range_interventions, on.looming_interventions) == (0, 1)
    assert on.min_clearance_m > off.min_clearance_m


def test_controlled_empty_arena_has_no_interventions():
    for enabled in (False, True):
        run = run_controlled_approach("empty", 102, enabled)
        assert not run.collided
        assert run.min_clearance_m is None
        assert run.range_interventions == run.looming_interventions == 0
