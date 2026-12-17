import pytest

from evaluation.benchmark_simulator import CASES, Workload, replay, run_benchmark


def test_benchmark_replay_matches_dashboard_for_free_exploration():
    args = {"seed": 107, "ticks": 5}
    raw = replay("rover_only", **args)
    dashboard = replay("explore_dashboard", **args)
    assert raw["trajectory_sha256"] == dashboard["trajectory_sha256"]
    assert raw["contact_ticks"] == dashboard["contact_ticks"]
    assert dashboard == replay("explore_dashboard", **args)
    assert replay("forage_learning_dashboard", **args) == replay("forage_learning_dashboard", **args)


def test_benchmark_reports_timing_payload_and_memory_for_each_workload():
    report = run_benchmark(warmup=1, ticks=2, repeats=2, profile=True)
    assert report["cases"].keys() == CASES.keys()
    for case, result in report["cases"].items():
        assert len(result["repetitions"]) == 2
        assert result["metrics"]["ticks_per_second"] > 0
        assert result["peak_traced_bytes"] > 0
        assert result["profile_by_self_time"]
        payload_bytes = result["metrics"]["median_payload_bytes"]
        if case == "rover_only":
            assert payload_bytes is None
        else:
            assert payload_bytes > 0


def test_benchmark_rejects_idle_ticks_after_forage_finishes(monkeypatch):
    workload = Workload("forage_frozen_dashboard", seed=107)
    monkeypatch.setattr(workload.session, "step", lambda **kwargs: None)
    with pytest.raises(ValueError, match="Forage run finished"):
        workload.step()


@pytest.mark.parametrize("settings", [{"ticks": 0}, {"repeats": 0}, {"warmup": -1}, {"seed": -1}])
def test_benchmark_rejects_invalid_parameters(settings):
    with pytest.raises(ValueError):
        run_benchmark(**settings)
