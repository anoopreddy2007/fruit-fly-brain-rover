# P2 Simulator Benchmark Implementation Plan

**Goal** — Establish a reproducible performance baseline for the current P2 simulator and identify where optimization would help.

**Architecture** — Time the existing rover and dashboard entry points on seeded workloads. Measure peak Python-traced memory and collect profiles in separate runs. Use a deterministic replay as a starting point for checking later optimizations.

**Tech stack** — Python standard library, NumPy, pytest.

**Spec** — [P2 simulation completion plan](2026-12-14-p2-simulation-completion.md), Phase 3.

## Scope and execution

- [x] Add `evaluation/benchmark_simulator.py`. Use seed 107, the default obstacle preset, and a fixed 0.1 s simulation tick. Include rover-only, exploration dashboard, and recurring-forage dashboard with learning enabled and frozen. The exploration control uses identical default feature flags in its rover-only and dashboard runs.
- [x] Run a fresh instance for each repetition. Warm up 20 ticks and measure 120 ticks by default. Report median and p95 per-tick time, throughput, per-repetition measurements, and dashboard state-plus-JSON time and payload size. Run memory tracing and profiling separately from timing. Keep report generation and file writes outside the measurement loops.
- [x] Record replay fingerprints for rover pose, applied commands and contacts, plus mission events and dashboard state wherever available. Verify that identical seeds replay and that exploration poses match between the rover-only and dashboard cases. Check invalid timing arguments and reject workloads long enough to silently measure an already completed mission.
- [x] Run the full suite and save the local baseline in `docs/results/p2_simulator_baseline.json`. Record the command, machine and software metadata, and main findings. Benchmark the server-side work without HTTP transport or browser repainting.
- [x] Use the measured hot paths to select a candidate optimization. Compare repeated runs on the same machine and preserve seeded trajectories, mission events, safety overrides and collision counts. Keep a production change only when the comparison shows an improvement and equivalent behavior.

## Verification

```powershell
python -B -m evaluation.benchmark_simulator --profile --output docs/results/p2_simulator_baseline.json
python -B -m pytest -q -p no:cacheprovider
```

## Baseline findings

The [baseline JSON](../../results/p2_simulator_baseline.json) was collected on the local Windows PC using simulator commit `16fb2d7` and the benchmark in this change. Each timing summary is the median of three repetitions. The peak memory figures measure Python-traced allocations during the tick loop.

| Workload | Median tick | p95 tick | Median state and JSON |
| --- | ---: | ---: | ---: |
| Rover only | 3.24 ms | 5.30 ms | — |
| Exploration dashboard | 3.43 ms | 5.93 ms | 0.38 ms |
| Recurring forage, learning | 1.50 ms | 2.24 ms | 0.40 ms |
| Recurring forage, frozen weights | 1.38 ms | 2.20 ms | 0.38 ms |

Rover-only and dashboard exploration produced identical trajectory fingerprints. Both forage cases logged food collection and a return home in cycle one. Kenyon-cell encoding led the self-time profile in all four workloads. Lucas–Kanade optic flow also contributed substantial cumulative time in exploration, where the active controller runs it each tick. Use these findings to select the next optimization and extend replay coverage to encounters that exercise collision handling and safety overrides.

## Kenyon-cell optimization

The simulator caches the three most recent exact encoder inputs against a fixed projection. These entries cover the main compound-eye view and the two MBON steering probes. The cache preserves the original matrix multiplication and winner selection and returns independent activation arrays.

The [comparison JSON](../../results/p2_kenyon_optimization.json) records five same-process repetitions with alternating cache-on and cache-off order per case. Each repetition used seed 107, 20 warm-up ticks, and 120 measured ticks. The uncached arm used the same simulator with `KenyonCellLayer(cache_repeated_inputs=False)` injected at Rover construction. The cached arm used the same constructor with the option enabled.

| Workload | Uncached median | Cached median | Reduction |
| --- | ---: | ---: | ---: |
| Rover only | 3.65 ms | 2.76 ms | 24.5% |
| Exploration dashboard | 3.68 ms | 2.99 ms | 18.9% |
| Recurring forage, learning | 1.91 ms | 1.59 ms | 16.8% |
| Recurring forage, frozen weights | 1.97 ms | 1.51 ms | 23.3% |

All twelve replay comparisons matched exactly across seeds 107, 100 and 114, including the applied commands, contact counts, dashboard payloads and forage events. The 18 local E3 comparisons also matched and recorded no collisions or overrides. A separate forced-advisory check produced the same range and looming overrides in both arms. The forage workloads used about 1.94 MiB more peak Python-traced memory when a cycle rebuilt the projection, including the temporary copy used to make the projection immutable. The full test suite passed 105 tests.
