"""Local E3 comparison with the shared simulator and zero transport impairment."""

import argparse
from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path
import random
from statistics import median, quantiles

from safety.governor import MotionCommand, apply_safety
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


def run_controlled_approach(scenario, seed, enabled, *, ticks=40):
    """Request forward motion until the normal governor overrides it or contact occurs."""
    encounter, _, _ = _controlled_approach(scenario, seed, enabled, ticks=ticks)
    return encounter


def _controlled_approach(scenario, seed, enabled, *, ticks=40):
    """Return the original approach metrics and the live simulation at handoff."""
    rng = random.Random(seed)
    distance = rng.uniform(1.7, 1.9)
    radius = rng.uniform(0.43, 0.47)
    obstacles = {"head_on": [(distance, 0.0, radius)], "empty": []}[scenario]
    world = World(obstacles)
    rover = ObservedRover(
        heading=rng.uniform(-0.02, 0.02), seed=seed,
        gyro_noise_std=0.004, looming_reflex_enabled=enabled,
    )
    requested = MotionCommand(0.7, 0.0)
    min_clearance = None
    for _ in range(ticks):
        rover._observe_looming(world)
        rays = world.ray_sensors(rover.x, rover.y, rover.heading, max_range=rover.ray_range)
        front_dist, _, _, _ = rover._analyze_rays(rays)
        _, applied = rover._execute(requested, 0.1, None, front_dist)
        if obstacles:
            clearance = math.hypot(rover.x - distance, rover.y) - radius - 0.12
            min_clearance = clearance if min_clearance is None else min(min_clearance, clearance)
            if clearance <= 0:
                break
        if applied != requested:
            break
    encounter = Encounter(
        scenario, seed, enabled, min_clearance is not None and min_clearance <= 0, min_clearance,
        rover.range_interventions, rover.looming_interventions,
    )
    return encounter, rover, world


def run(out_dir, *, controlled=False):
    scenarios = ("head_on", "empty") if controlled else ("head_on", "offset", "empty")
    trial = run_controlled_approach if controlled else run_encounter
    rows = [
        asdict(trial(scenario, seed, enabled))
        for scenario in scenarios for seed in range(100, 120) for enabled in (False, True)
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e3_local.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "e3_local.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    title = "Local E3 controlled looming approach" if controlled else "Local E3 looming ablation"
    lines = [
        f"# {title}", "",
        "Twenty paired seeds per scenario. Both arms use the rover's default range governor.",
        "Collision uses circle overlap with a 0.12 m rover radius after each tick.",
        "Range and looming interventions count commands actually changed by each override.",
        "Zero transport impairment. The empty arena is the negative control.", "",
    ]
    if controlled:
        lines.extend([
            "The controller requests 0.7 m/s straight ahead on each 0.1 s tick.",
            "Trials end at the first governor override, physical contact or 40 ticks.",
            "The simulated eye, range readings and governor are unchanged between arms.",
            "These trials measure the approach through the first intervention.", "",
        ])
    lines.extend([
        "| Scenario | Looming | Collisions | Clearance median (IQR), m | Range overrides | Looming overrides |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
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
    if controlled:
        head_on = {
            (row["seed"], row["looming_enabled"]): row["min_clearance_m"]
            for row in rows if row["scenario"] == "head_on"
        }
        differences = [head_on[seed, True] - head_on[seed, False] for seed in range(100, 120)]
        lower, _, upper = quantiles(differences, method="inclusive")
        lines.extend([
            "",
            f"Median paired clearance difference (on minus off) was {median(differences):+.3f} m "
            f"(IQR {upper - lower:.3f} m).",
            "The collision counts cover the controlled approach only. They do not measure what happens after the first turn.",
        ])
    (out_dir / "e3_local.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controlled", action="store_true", help="Run controlled approach trials.")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    default_dir = "e3_controlled" if args.controlled else "e3_local"
    run(args.out_dir or Path("docs/results") / default_dir, controlled=args.controlled)
