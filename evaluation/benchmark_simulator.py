"""Benchmark seeded simulator ticks and server-side dashboard serialization."""

import argparse
import cProfile
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import pstats
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np

from app import PRESETS, SimulationSession
from simulation.rover import Rover
from simulation.world import World


DT = 0.1
CASES = {
    "rover_only": None,
    "explore_dashboard": None,
    "forage_learning_dashboard": True,
    "forage_frozen_dashboard": False,
}


class Workload:
    def __init__(self, case: str, seed: int):
        obstacles = [tuple(obstacle) for obstacle in PRESETS["default"]["obstacles"]]
        self.session = None
        if case == "rover_only":
            self.world = World(obstacles)
            self.rover = Rover(seed=seed)
        else:
            self.session = SimulationSession()
            self.session.reset(obstacles=obstacles, seed=seed, forage_learning=CASES[case])
            self.world = self.session.world

    def step(self):
        if self.session is None:
            _, command = self.rover.step(self.world, dt=DT)
            self.speed, self.turn_rate = command.speed, command.turn_rate
            return
        last_tick = self.session.step_count
        self.session.step(dt=DT)
        if self.session.step_count == last_tick:
            raise ValueError("Forage run finished during the benchmark. Reduce warm-up or ticks.")
        self.rover = self.session.rover
        self.speed, self.turn_rate = self.session.last_speed, self.session.last_turn_rate

    def payload(self) -> bytes:
        if self.session is None:
            return b""
        return json.dumps(self.session.state()).encode("utf-8")


def _warm_up(case, seed, warmup):
    run = Workload(case, seed)
    for _ in range(warmup):
        run.step()
        run.payload()
    return run


def _timings(case, seed, warmup, ticks):
    run = _warm_up(case, seed, warmup)
    step_ns, payload_ns, total_ns, sizes = [], [], [], []
    for _ in range(ticks):
        start = perf_counter_ns()
        run.step()
        stepped = perf_counter_ns()
        payload = run.payload()
        end = perf_counter_ns() if run.session is not None else stepped
        step_ns.append(stepped - start)
        payload_ns.append(end - stepped)
        total_ns.append(end - start)
        sizes.append(len(payload))
    return {
        "median_tick_ms": median(total_ns) / 1e6,
        "p95_tick_ms": float(np.percentile(total_ns, 95)) / 1e6,
        "ticks_per_second": ticks * 1e9 / sum(total_ns),
        "median_step_ms": median(step_ns) / 1e6,
        "median_state_and_json_ms": median(payload_ns) / 1e6 if run.session is not None else None,
        "median_payload_bytes": median(sizes) if run.session is not None else None,
    }


def _run_ticks(run, ticks):
    for _ in range(ticks):
        run.step()
        run.payload()


def _memory(case, seed, warmup, ticks):
    run = _warm_up(case, seed, warmup)
    tracemalloc.start()
    try:
        _run_ticks(run, ticks)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _profile(case, seed, warmup, ticks):
    run = _warm_up(case, seed, warmup)
    profiler = cProfile.Profile()
    profiler.runcall(_run_ticks, run, ticks)
    entries = pstats.Stats(profiler).stats.items()
    return [
        {
            "function": f"{Path(file).name}:{line}:{name}",
            "calls": values[1],
            "self_ms": round(values[2] * 1000, 3),
            "cumulative_ms": round(values[3] * 1000, 3),
        }
        for (file, line, name), values in sorted(entries, key=lambda pair: pair[1][2], reverse=True)[:12]
    ]


def replay(case: str, *, seed: int, ticks: int) -> dict:
    run = Workload(case, seed)
    trajectory = hashlib.sha256()
    dashboard = hashlib.sha256()
    contact_ticks = 0
    for _ in range(ticks):
        run.step()
        rover = run.rover
        contact = any(
            math.hypot(rover.x - ox, rover.y - oy) <= radius + 0.12
            for ox, oy, radius in run.world.obstacles
        )
        contact_ticks += contact
        sample = (rover.x, rover.y, rover.heading, run.speed, run.turn_rate, contact)
        trajectory.update(json.dumps(sample).encode("utf-8"))
        dashboard.update(run.payload())
    return {
        "trajectory_sha256": trajectory.hexdigest(),
        "contact_ticks": contact_ticks,
        "dashboard_sha256": dashboard.hexdigest() if run.session is not None else None,
        "forage_events": run.session.forage_events if CASES[case] is not None else None,
    }


def run_benchmark(*, seed=107, warmup=20, ticks=120, repeats=3, profile=False):
    if seed < 0 or warmup < 0 or ticks < 1 or repeats < 1:
        raise ValueError("Use a non-negative seed and warm-up, and positive ticks and repeats.")
    results = {}
    for case in CASES:
        samples = [_timings(case, seed, warmup, ticks) for _ in range(repeats)]
        results[case] = {
            "metrics": {
                name: median(sample[name] for sample in samples) if value is not None else None
                for name, value in samples[0].items()
            },
            "repetitions": samples,
            "peak_traced_bytes": _memory(case, seed, warmup, ticks),
            "replay": replay(case, seed=seed, ticks=warmup + ticks),
        }
        if profile:
            results[case]["profile_by_self_time"] = _profile(case, seed, warmup, ticks)
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "thread_settings": {
                name: os.environ.get(name)
                for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
        "settings": {
            "seed": seed, "dt_s": DT, "warmup": warmup, "ticks": ticks, "repeats": repeats,
            "exploration_preset": "default", "exploration_feature_switches": "defaults (off)",
        },
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=107)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--ticks", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = run_benchmark(
            seed=args.seed, warmup=args.warmup, ticks=args.ticks,
            repeats=args.repeats, profile=args.profile,
        )
    except ValueError as error:
        parser.error(str(error))
    output = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
