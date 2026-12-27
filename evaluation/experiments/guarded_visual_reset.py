"""Compare the opt-in visual reset guard with both live E2 baselines."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from app import PRESETS
from evaluation.experiments.live_visual_reset import _median_iqr, _write_records, score_reset
from simulation.rover import VISUAL_RESET_CONFIRMATION_FRAMES, VISUAL_RESET_POSITION_LIMIT_M
from simulation.visual_memory_demo import HOME_SUCCESS_M, VisualMemoryTrial
from simulation.world import World


MODES = ("off", "current", "guarded")
LAYOUTS = {"corridor": range(200, 220), "dense": range(220, 240), "tunnels": range(220, 240)}


@dataclass(frozen=True)
class Result:
    layout: str
    seed: int
    mode: str
    home_error_m: float
    success_within_025m: bool
    outcome: str
    reset_count: int
    helped: int
    hurt: int
    neutral: int
    rejected_frames: int
    deferred_frames: int


def run_group(layout: str, seed: int) -> tuple[list[Result], list[dict]]:
    world = World([tuple(obstacle) for obstacle in PRESETS[layout]["obstacles"]])
    results, events = [], []
    outbound = None
    for mode in MODES:
        trial = VisualMemoryTrial(
            seed=seed, enable_reset_on_return=mode != "off", guard_reset=mode == "guarded",
        )
        while trial.outcome is None:
            trial.step(world)
        if outbound is None:
            outbound = trial.outbound_trail
        elif trial.outbound_trail != outbound:
            raise RuntimeError(f"Outbound paths differ in {layout}, seed {seed}.")
        assert trial.home_error_m is not None
        scored = [score_reset(seed, event) for event in trial.reset_events]
        counts = Counter(record["effect"] for record in scored)
        events.extend({"layout": layout, "mode": mode, **record} for record in scored)
        results.append(Result(
            layout, seed, mode, trial.home_error_m, trial.home_error_m <= HOME_SUCCESS_M,
            trial.outcome, len(scored), counts["helped"], counts["hurt"], counts["neutral"],
            trial.reset_guard_counts["position_limit"], trial.reset_guard_counts["awaiting_confirmation"],
        ))
    return results, events


def run(out_dir: Path):
    trials, events = [], []
    for layout, seeds in LAYOUTS.items():
        for seed in seeds:
            group, group_events = run_group(layout, seed)
            trials.extend(group)
            events.extend(group_events)
        print(f"Finished {layout}: {len(seeds)} matched groups", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_records(out_dir, "trials", [asdict(trial) for trial in trials])
    _write_records(out_dir, "reset_events", events)

    lines = [
        "# Live E2 comparison with a visual reset guard", "",
        f"The guard requires {VISUAL_RESET_CONFIRMATION_FRAMES} consecutive eligible observations "
        f"and a snapshot within {VISUAL_RESET_POSITION_LIMIT_M:.2f} m of the estimated position.",
        "Corridor seeds 200–219 are the regression set. Dense Maze and Tunnels seeds 220–239 are held out.",
        "All three arms share the outbound path, sensor-noise seed and E2 drift settings. "
        "Success means the final true position is within 0.25 m of home.",
        "Rejected and deferred counts count frames. Reset effects classify changes in immediate position error "
        "with a 1 mm neutral margin, using true position only for scoring.", "",
        "| Layout | Mode | Home error, median (IQR), m | Within 0.25 m | Timeouts | "
        "Resets (helped / hurt / neutral) | Rejected / deferred frames |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    paired_lines = []
    for layout, seeds in LAYOUTS.items():
        comparison = {}
        for mode in MODES:
            group = [trial for trial in trials if trial.layout == layout and trial.mode == mode]
            center, spread = _median_iqr([trial.home_error_m for trial in group])
            successes = sum(trial.success_within_025m for trial in group)
            timeouts = sum(trial.outcome == "Timed out" for trial in group)
            helped = sum(trial.helped for trial in group)
            hurt = sum(trial.hurt for trial in group)
            neutral = sum(trial.neutral for trial in group)
            rejected = sum(trial.rejected_frames for trial in group)
            deferred = sum(trial.deferred_frames for trial in group)
            lines.append(
                f"| {layout} | {mode} | {center:.3f} ({spread:.3f}) | {successes}/{len(group)} | "
                f"{timeouts} | {helped} / {hurt} / {neutral} | {rejected} / {deferred} |"
            )
            comparison[mode] = {trial.seed: trial.home_error_m for trial in group}
        for baseline in ("off", "current"):
            differences = [comparison["guarded"][seed] - comparison[baseline][seed] for seed in seeds]
            paired_lines.append(f"| {layout} | {baseline} | {median(differences):+.3f} |")
    lines.extend([
        "", "## Matched differences", "",
        "Negative values indicate a smaller home error with the guard.", "",
        "| Layout | Baseline | Median paired error (guarded minus baseline), m |",
        "| --- | --- | ---: |",
        *paired_lines,
        "",
        "See [trial data](trials.csv) and [accepted reset events](reset_events.csv).",
    ])
    (out_dir / "e2_guarded.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results/e2_guarded"))
    run(parser.parse_args().out_dir)
