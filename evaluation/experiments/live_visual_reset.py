"""Evaluate visual resets across paired seeds using the live E2 rover controller."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import median, quantiles

from app import PRESETS
from simulation.visual_memory_demo import HOME_SUCCESS_M, VisualMemoryDemo
from simulation.world import World


SEEDS = range(200, 220)
ERROR_EPS_M = 0.001


@dataclass(frozen=True)
class TrialResult:
    seed: int
    reset_enabled: bool
    final_home_error_m: float
    success_within_025m: bool
    outcome: str
    resets: int


def _effect(error_change_m: float) -> str:
    if error_change_m < -ERROR_EPS_M:
        return "helped"
    if error_change_m > ERROR_EPS_M:
        return "hurt"
    return "neutral"


def score_reset(seed: int, event: dict) -> dict:
    """Compare the two estimates with the true pose at the observation tick."""
    position_error_before = math.dist(event["position_before"], event["position"])
    position_error_after = math.dist(event["position_after"], event["position"])
    change = position_error_after - position_error_before
    return {
        "seed": seed,
        "tick": event["tick"],
        "snapshot_id": event["snapshot_id"],
        "similarity": event["similarity"],
        "true_x": event["position"][0],
        "true_y": event["position"][1],
        "estimate_before_x": event["position_before"][0],
        "estimate_before_y": event["position_before"][1],
        "estimate_after_x": event["position_after"][0],
        "estimate_after_y": event["position_after"][1],
        "position_error_before_m": position_error_before,
        "position_error_after_m": position_error_after,
        "error_change_m": change,
        "effect": _effect(change),
    }


def run_pair(seed: int) -> tuple[TrialResult, TrialResult, list[dict]]:
    world = World([tuple(item) for item in PRESETS["corridor"]["obstacles"]])
    demo = VisualMemoryDemo(world, seed=seed)
    while demo.step():
        pass
    if demo.reset_off.outbound_trail != demo.reset_on.outbound_trail:
        raise RuntimeError(f"Seed {seed} did not produce a matched outbound route.")

    trials = []
    for trial in (demo.reset_off, demo.reset_on):
        assert trial.home_error_m is not None and trial.outcome is not None
        trials.append(TrialResult(
            seed=seed,
            reset_enabled=trial.enable_reset_on_return,
            final_home_error_m=trial.home_error_m,
            success_within_025m=trial.home_error_m <= HOME_SUCCESS_M,
            outcome=trial.outcome,
            resets=len(trial.reset_events),
        ))
    return trials[0], trials[1], [score_reset(seed, event) for event in demo.reset_on.reset_events]


def _write_records(out_dir: Path, name: str, rows: list[dict]):
    (out_dir / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (out_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def _median_iqr(data: list[float]) -> tuple[float, float]:
    lower, _, upper = quantiles(data, method="inclusive")
    return median(data), upper - lower


def run(out_dir: Path):
    pairs = [run_pair(seed) for seed in SEEDS]
    events = [event for _, _, pair_events in pairs for event in pair_events]
    effects = Counter(event["effect"] for event in events)
    differences = [on.final_home_error_m - off.final_home_error_m for off, on, _ in pairs]
    paired_median, paired_iqr = _median_iqr(differences)
    final_effects = Counter(map(_effect, differences))
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_records(out_dir, "trials", [asdict(trial) for pair in pairs for trial in pair[:2]])
    _write_records(out_dir, "reset_events", events)

    lines = [
        "# Live E2 visual reset across matched seeds",
        "",
        "Seeds 200–219 share the Corridor arena and the first 35 ticks in each pair.",
        "Both arms use 0.015 rad/s gyro bias, 0.004 rad/s gyro noise and 0.01 m/s speed noise.",
        "One arm enables reset on the return. Each arm stops at estimated home or after 250 return ticks.",
        "Success means the physical stopping or timeout position is within 0.25 m of home.",
        "",
        "| Condition | Median final home error (IQR), m | Within 0.25 m | Timed out | Accepted resets |",
        "| --- | --- | --- | --- | --- |",
    ]
    for index, label in enumerate(("Reset off", "Reset on")):
        group = [pair[index] for pair in pairs]
        center, spread = _median_iqr([trial.final_home_error_m for trial in group])
        successes = sum(trial.success_within_025m for trial in group)
        timeouts = sum(trial.outcome == "Timed out" for trial in group)
        lines.append(
            f"| {label} | {center:.3f} ({spread:.3f}) | {successes}/{len(group)} | "
            f"{timeouts} | {sum(trial.resets for trial in group)} |"
        )
    lines.extend([
        "",
        f"Paired final error (on minus off), median (IQR): {paired_median:+.3f} m ({paired_iqr:.3f} m).",
        f"Reset on improved final error in {final_effects['helped']} pairs, worsened it in "
        f"{final_effects['hurt']} pairs and stayed within 1 mm in {final_effects['neutral']} pairs.",
        "",
        "## Individual reset effects",
        "",
        "Each event compares estimated position with true position immediately before and after correction,",
        "at the same observation and before the rover moves. Improvements and regressions must exceed 1 mm.",
        "",
        f"Of {len(events)} accepted resets, **{effects['helped']} helped**, "
        f"**{effects['hurt']} hurt**, and **{effects['neutral']} were neutral**.",
    ])
    if events:
        event_median = median(event["error_change_m"] for event in events)
        lines.append(f"Median immediate position error change (after minus before): {event_median:+.3f} m.")
        harmful = [event for event in events if event["effect"] == "hurt"]
        if harmful:
            high_similarity = sum(event["similarity"] >= 0.99 for event in harmful)
            worst = max(harmful, key=lambda event: event["error_change_m"])
            lines.extend([
                f"{high_similarity}/{len(harmful)} harmful resets had a similarity score of at least 0.99.",
                f"The largest immediate increase was {worst['error_change_m']:.3f} m "
                f"at seed {worst['seed']}, tick {worst['tick']}, on a match to snapshot {worst['snapshot_id']}.",
            ])
        by_snapshot = Counter((event["snapshot_id"], event["effect"]) for event in events)
        lines.extend([
            "",
            "Snapshot IDs are local to each run.",
            "",
            "| Snapshot ID | Helped | Hurt | Neutral |",
            "| --- | ---: | ---: | ---: |",
        ])
        for snapshot_id in sorted({event["snapshot_id"] for event in events}):
            counts = [by_snapshot[snapshot_id, effect] for effect in ("helped", "hurt", "neutral")]
            lines.append(f"| {snapshot_id} | {counts[0]} | {counts[1]} | {counts[2]} |")
    lines.extend([
        "",
        "The two assessments answer different questions. A locally helpful reset can still change the later route.",
        "The experiment covers one arena, one drift setting and varied sensor-noise seeds.",
        "",
        "See [trial data](trials.csv) and [individual reset data](reset_events.csv).",
    ])
    (out_dir / "e2_live.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results/e2_live_multi_seed"))
    run(parser.parse_args().out_dir)
