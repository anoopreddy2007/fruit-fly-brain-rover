"""Compare the live E2 two-landmark check with the current guard and reset off."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from app import PRESETS
from evaluation.experiments.live_visual_reset import _median_iqr, _write_records, score_reset
from simulation.visual_memory_demo import HOME_SUCCESS_M, VisualMemoryTrial
from simulation.world import World


MODES = ("off", "guarded", "two_landmark")
LAYOUTS = {
    "dense": (PRESETS["dense"]["obstacles"], range(240, 260)),
    "rich": (PRESETS["default"]["obstacles"], range(260, 280)),
    "staggered": (
        [(1.4, 0.80, 0.40), (2.3, -0.85, 0.42), (3.2, 0.75, 0.37),
         (4.5, -0.75, 0.40), (5.6, 0.70, 0.45)],
        range(260, 280),
    ),
}


def run_group(layout: str, seed: int) -> tuple[list[dict], list[dict]]:
    obstacles, _ = LAYOUTS[layout]
    world = World([tuple(obstacle) for obstacle in obstacles])
    records, events = [], []
    outbound = None
    for mode in MODES:
        trial = VisualMemoryTrial(
            seed=seed, enable_reset_on_return=mode != "off",
            guard_reset=mode != "off", check_return_route=mode == "two_landmark",
        )
        while trial.outcome is None:
            trial.step(world)
        if outbound is None:
            outbound = trial.outbound_trail
        elif trial.outbound_trail != outbound:
            raise RuntimeError(f"Outbound paths differ in {layout}, seed {seed}.")
        assert trial.home_error_m is not None
        scored = [score_reset(seed, event) for event in trial.reset_events]
        effects = Counter(item["effect"] for item in scored)
        events.extend({"layout": layout, "mode": mode, **item} for item in scored)
        records.append({
            "layout": layout,
            "seed": seed,
            "mode": mode,
            "home_error_m": trial.home_error_m,
            "success_within_025m": trial.home_error_m <= HOME_SUCCESS_M,
            "outcome": trial.outcome,
            "reset_count": len(scored),
            "helped": effects["helped"],
            "hurt": effects["hurt"],
            "neutral": effects["neutral"],
            "position_rejected_frames": trial.reset_guard_counts["position_limit"],
            "same_landmark_deferred_frames": trial.reset_guard_counts["awaiting_confirmation"],
            "route_deferred_frames": trial.reset_guard_counts["awaiting_route_confirmation"],
        })
    return records, events


def run(out_dir: Path):
    records, events = [], []
    for layout, (_, seeds) in LAYOUTS.items():
        for seed in seeds:
            group, accepted = run_group(layout, seed)
            records.extend(group)
            events.extend(accepted)
        print(f"Finished {layout}: {len(seeds)} matched groups", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_records(out_dir, "trials", records)
    _write_records(out_dir, "reset_events", events)
    lines = [
        "# Live E2 comparison with a two-landmark check", "",
        "Dense Maze uses fresh seeds 240–259. Rich Obstacle Field and Staggered Lane are held-out "
        "layouts and use seeds 260–279. Each group shares the live E2 drift settings and outbound path.",
        "The two-landmark mode adds a reverse outbound-edge check to the current guard.",
        "Both landmarks must pass the current distance and two-frame checks within two seconds. "
        "Return-learned edges are excluded from confirmation.",
        "A harmful reset increases immediate position error by more than 1 mm. True position is used only for scoring.",
        "",
        "| Layout | Mode | Median home error (IQR), m | Within 0.25 m | Timeouts | "
        "Resets (helped / hurt / neutral) | Route-deferred frames |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    paired = []
    suppressed = []
    for layout, (_, seeds) in LAYOUTS.items():
        errors = {}
        for mode in MODES:
            group = [row for row in records if row["layout"] == layout and row["mode"] == mode]
            errors[mode] = {row["seed"]: row["home_error_m"] for row in group}
            center, iqr = _median_iqr(list(errors[mode].values()))
            successes = sum(row["success_within_025m"] for row in group)
            timeouts = sum(row["outcome"] == "Timed out" for row in group)
            counts = [sum(row[key] for row in group) for key in ("helped", "hurt", "neutral")]
            deferred = sum(row["route_deferred_frames"] for row in group)
            if mode == "two_landmark" and sum(counts) == 0:
                suppressed.append(layout)
            lines.append(
                f"| {layout} | {mode} | {center:.3f} ({iqr:.3f}) | {successes}/{len(group)} | "
                f"{timeouts} | {' / '.join(map(str, counts))} | {deferred} |"
            )
        for baseline in ("off", "guarded"):
            delta = median(errors["two_landmark"][seed] - errors[baseline][seed] for seed in seeds)
            paired.append(f"| {layout} | {baseline} | {delta:+.3f} |")
    lines.extend([
        "", "## Matched differences", "",
        "Negative values indicate a smaller final home error with the two-landmark check.", "",
        "| Layout | Baseline | Median paired error change, m |",
        "| --- | --- | ---: |",
        *paired,
    ])
    if suppressed:
        lines.extend(["", f"The two-landmark arm accepted zero resets in {', '.join(suppressed)}."])
    lines.extend(["", "See [trial metrics](trials.csv) and [accepted reset events](reset_events.csv)."])
    (out_dir / "e2_two_landmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results/e2_two_landmark"))
    run(parser.parse_args().out_dir)
