"""Local E3 comparison with the shared simulator and zero transport impairment."""

import argparse
from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path
import random
from statistics import median, quantiles

from safety.governor import apply_safety
from simulation.rover import Rover
from simulation.world import World


class ObservedRover(Rover):
    """Count changes to commands sent through the existing governor."""

    range_interventions = 0
    looming_interventions = 0

    def _execute(self, command, dt, obstacle, front_dist=None):
        range_only = apply_safety(command, front_dist, threshold=0.35)
        result = super()._execute(command, dt, obstacle, front_dist)
        self.range_interventions += range_only != command
        self.looming_interventions += result[1] != range_only
        return result


@dataclass(frozen=True)
class Encounter:
    scenario: str
    seed: int
    looming_enabled: bool
    collided: bool
    min_clearance_m: float | None
    range_interventions: int
    looming_interventions: int


def run_encounter(scenario, seed, enabled, *, ticks=100):
    rng = random.Random(seed)
    side = rng.choice((-1, 1))
    forward = rng.uniform(1.3, 2.0)
    offset = side * rng.uniform(0.25, 0.55)
    obstacles = {
        "head_on": [(forward, 0.0, 0.32)],
        "offset": [(forward, offset, 0.32)],
        "empty": [],
    }[scenario]
    world = World(obstacles)
    rover = ObservedRover(
        heading=rng.uniform(-0.06, 0.06), seed=seed,
        gyro_noise_std=0.004, looming_reflex_enabled=enabled,
    )

    clearance = None
    for _ in range(ticks):
        rover.step(world, dt=0.1)
        if obstacles:
            current = min(math.hypot(rover.x - x, rover.y - y) - radius - 0.12
                          for x, y, radius in obstacles)
            clearance = current if clearance is None else min(clearance, current)
            if current <= 0:
                break
    return Encounter(
        scenario, seed, enabled, clearance is not None and clearance <= 0, clearance,
        rover.range_interventions, rover.looming_interventions,
    )


def run(out_dir):
    scenarios = ("head_on", "offset", "empty")
    rows = [
        asdict(run_encounter(scenario, seed, enabled))
        for scenario in scenarios for seed in range(100, 120) for enabled in (False, True)
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e3_local.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "e3_local.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Local E3 looming ablation", "",
        "Twenty paired seeds per scenario. Both arms use the rover's default range governor.",
        "Collision uses circle overlap with a 0.12 m rover radius after each tick.",
        "Range and looming interventions count commands actually changed by each override.",
        "Zero transport impairment. The empty arena is the negative control.", "",
        "| Scenario | Looming | Collisions | Clearance median (IQR), m | Range overrides | Looming overrides |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for scenario in scenarios:
        for enabled in (False, True):
            group = [row for row in rows if row["scenario"] == scenario and row["looming_enabled"] == enabled]
            clearances = [row["min_clearance_m"] for row in group if row["min_clearance_m"] is not None]
            clearance_text = "Unavailable"
            if clearances:
                lower, _, upper = quantiles(clearances, method="inclusive")
                clearance_text = f"{median(clearances):.3f} ({upper - lower:.3f})"
            lines.append(
                f"| {scenario} | {'on' if enabled else 'off'} |"
                f" {sum(row['collided'] for row in group)}/20 | {clearance_text} |"
                f" {sum(row['range_interventions'] for row in group)} |"
                f" {sum(row['looming_interventions'] for row in group)} |"
            )
    (out_dir / "e3_local.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results/e3_local"))
    run(parser.parse_args().out_dir)
