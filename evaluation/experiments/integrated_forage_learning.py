"""Paired E4 benchmark on the P1 mission controller and shared rover simulator."""

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median

from evaluation.experiments.forage_learning import CycleMetrics, SEEDS, _route_entropy
from simulation.recurring_mission import FORAGE_CYCLES, FORAGE_MAX_STEPS, RecurringMission, build_forage_layout
from simulation.world import World


def run_seed(seed, *, learning_enabled, cycles=FORAGE_CYCLES, max_steps=FORAGE_MAX_STEPS):
    food, obstacles = build_forage_layout(seed)
    mission = RecurringMission(World(obstacles), food, seed, learning_enabled=learning_enabled)
    condition = "learning" if learning_enabled else "frozen"
    for cycle in range(1, cycles + 1):
        mission.start_cycle(cycle)
        initial = mission.mbon.weight_stats()["weight_delta_l2"]
        found = returned = False
        bumps = stalls = 0
        positions = [(mission.rover.x, mission.rover.y)]
        for _ in range(max_steps):
            tick = mission.step()
            found |= tick.collected_food
            returned |= tick.returned_home
            bumps += tick.bump
            stalls += tick.stalled
            positions.append((mission.rover.x, mission.rover.y))
            if returned:
                break
        stats = mission.mbon.weight_stats()
        yield CycleMetrics(
            seed, condition, cycle, found, returned,
            sum(math.dist(a, b) for a, b in zip(positions, positions[1:])),
            _route_entropy(positions), bumps, stalls,
            math.hypot(*positions[-1]) if returned else None,
            initial, stats["weight_delta_l2"], stats["modified_fraction"],
        )


def run(out_dir):
    rows = [asdict(result) for seed in SEEDS for learning in (True, False)
            for result in run_seed(seed, learning_enabled=learning)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e4_integrated.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "e4_integrated.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Integrated E4 results", "",
        "Twenty paired seeds per condition. Each seed has four trials with at most 500 ticks.",
        "Trials restart at the nest with paired headings and noise. Weights persist across trials.",
        "Return error is available only when the mission reports a return.", "",
        "| Condition | Cycle | Food finds | Returns | Median path (m) | Median entropy (bits) | Median weight change |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for condition in ("learning", "frozen"):
        for cycle in range(1, 5):
            group = [row for row in rows if row["condition"] == condition and row["cycle"] == cycle]
            lines.append(
                f"| {condition} | {cycle} | {sum(row['found_food'] for row in group)}/20 |"
                f" {sum(row['returned_home'] for row in group)}/20 |"
                f" {median(row['path_length_m'] for row in group):.3f} |"
                f" {median(row['route_entropy_bits'] for row in group):.3f} |"
                f" {median(row['weight_delta_l2_after'] for row in group):.3f} |"
            )
    (out_dir / "e4_integrated.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results/e4_integrated"))
    run(parser.parse_args().out_dir)
