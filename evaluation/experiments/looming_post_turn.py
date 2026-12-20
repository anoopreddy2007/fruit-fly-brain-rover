"""Continue the paired local E3 approaches through the normal exploration controller."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import median, quantiles

from evaluation.experiments.looming_ablation import _controlled_approach


SEEDS = range(100, 120)
DT = 0.1
POST_TURN_TICKS = 50
ROVER_RADIUS = 0.12
STUCK_WINDOW_TICKS = 20
STUCK_DISPLACEMENT_M = 0.15


@dataclass(frozen=True)
class PostTurnEncounter:
    seed: int
    looming_enabled: bool
    first_intervention: str | None
    approach_ticks: int
    post_turn_ticks: int
    collided: bool
    approach_clearance_m: float
    post_turn_clearance_m: float | None
    min_clearance_m: float
    stuck: bool
    passed_obstacle: bool
    post_turn_range_overrides: int
    post_turn_looming_overrides: int


def _has_low_progress(positions):
    """Flag a complete two-second window with little net movement."""
    return any(
        math.dist(start, end) < STUCK_DISPLACEMENT_M
        for start, end in zip(positions, positions[STUCK_WINDOW_TICKS:])
    )


def run_post_turn(seed: int, enabled: bool) -> PostTurnEncounter:
    approach, rover, world = _controlled_approach("head_on", seed, enabled)
    obstacle_x, obstacle_y, obstacle_radius = world.obstacles[0]
    approach_clearance = approach.min_clearance_m
    assert approach_clearance is not None  # The head-on scenario always has an obstacle.
    approach_ticks = round(rover.t_ms / (DT * 1000))
    if approach.looming_interventions:
        first_intervention = "looming"
    elif approach.range_interventions:
        first_intervention = "range"
    else:
        first_intervention = None

    def clearance():
        return math.hypot(rover.x - obstacle_x, rover.y - obstacle_y) - obstacle_radius - ROVER_RADIUS

    positions = [(rover.x, rover.y)]
    post_clearance = None
    collided = approach.collided
    passed = False
    if first_intervention is not None and not collided:
        post_clearance = clearance()
        for _ in range(POST_TURN_TICKS):
            rover.step(world, dt=DT)
            positions.append((rover.x, rover.y))
            post_clearance = min(post_clearance, clearance())
            if post_clearance <= 0.0:
                collided = True
                break
            passed |= rover.x >= obstacle_x + obstacle_radius + ROVER_RADIUS

    return PostTurnEncounter(
        seed=seed,
        looming_enabled=enabled,
        first_intervention=first_intervention,
        approach_ticks=approach_ticks,
        post_turn_ticks=len(positions) - 1,
        collided=collided,
        approach_clearance_m=approach_clearance,
        post_turn_clearance_m=post_clearance,
        min_clearance_m=(
            min(approach_clearance, post_clearance)
            if post_clearance is not None else approach_clearance
        ),
        stuck=_has_low_progress(positions),
        passed_obstacle=passed,
        post_turn_range_overrides=rover.range_interventions - approach.range_interventions,
        post_turn_looming_overrides=rover.looming_interventions - approach.looming_interventions,
    )


def _summary(values, *, signed=False):
    data = [value for value in values if value is not None]
    if not data:
        return "Unavailable"
    lower, _, upper = quantiles(data, method="inclusive") if len(data) > 1 else (data[0],) * 3
    estimate = f"{median(data):+.3f}" if signed else f"{median(data):.3f}"
    return f"{estimate} ({upper - lower:.3f})"


def run(out_dir: Path):
    results = [run_post_turn(seed, enabled) for seed in SEEDS for enabled in (False, True)]
    rows = [asdict(result) for result in results]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e3_post_turn.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "e3_post_turn.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Local E3 post-turn follow-up",
        "",
        "Seeds 100–119 repeat the original controlled head-on approaches in both conditions.",
        "After the first governor override, the same rover runs its normal exploration controller",
        "for up to 50 ticks (5 s) with the range governor active.",
        "",
        "- Collision means body overlap at a tick boundary. A contact ends the trial.",
        "- Post-turn clearance includes the handoff pose and all sampled poses that follow.",
        "- Stuck means a complete 20-tick window with under 0.15 m of net movement.",
        "- Passed means the rover moved beyond the obstacle's far edge plus the rover radius along the approach axis.",
        "",
        "| Reflex | First stop (loom / range / none) | Collided | Stuck | Passed | Minimum clearance (IQR), m | Post-turn clearance (IQR), m | Post-turn range / loom overrides |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for enabled in (False, True):
        group = [result for result in results if result.looming_enabled == enabled]
        stops = [sum(r.first_intervention == kind for r in group) for kind in ("looming", "range", None)]
        lines.append(
            f"| {'On' if enabled else 'Off'} | {' / '.join(map(str, stops))} | "
            f"{sum(r.collided for r in group)}/{len(group)} | "
            f"{sum(r.stuck for r in group)}/{len(group)} | "
            f"{sum(r.passed_obstacle for r in group)}/{len(group)} | "
            f"{_summary(r.min_clearance_m for r in group)} | "
            f"{_summary(r.post_turn_clearance_m for r in group)} | "
            f"{sum(r.post_turn_range_overrides for r in group)} / {sum(r.post_turn_looming_overrides for r in group)} |"
        )
    paired = [
        on.post_turn_clearance_m - off.post_turn_clearance_m
        for off, on in zip(results[::2], results[1::2])
        if on.post_turn_clearance_m is not None and off.post_turn_clearance_m is not None
    ]
    lines.extend([
        "",
        f"Paired post-turn clearance difference (on minus off), median (IQR): {_summary(paired, signed=True)} m "
        f"across {len(paired)} pairs.",
        "These findings apply to the local head-on geometry and five-second follow-up. "
        "The experiment does not simulate link latency or packet loss.",
    ])
    (out_dir / "e3_post_turn.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/results/e3_post_turn"))
    run(parser.parse_args().out_dir)
