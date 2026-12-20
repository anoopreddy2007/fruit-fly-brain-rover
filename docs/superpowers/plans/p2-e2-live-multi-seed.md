# P2 E2 Live Multi-Seed Implementation Plan

**Goal** — Measure whether visual corrections improve the live rover's position estimate and whether the rover finishes closer to home.

**Architecture** — Reuse the [paired dashboard trial](p2-e2-visual-memory-demo.md), including its arena, controller, and return limits. Parameterize only the seed. Record the estimated position before and after each accepted reset. Compare both estimates with the simulated pose at that observation in the evaluator.

## Steps

- [x] Add a seed option to `VisualMemoryDemo`. Keep the dashboard default at 107. Run seeds 200–219 in both arms with the same Corridor arena, 35 outbound ticks, 0.015 rad/s gyro bias, 0.004 rad/s gyro noise and 0.01 m/s speed noise.
- [x] Add the two estimated positions to the accepted-reset event. Capture both before movement on that tick. Classify a reset as helpful when its position error drops by more than 1 mm, harmful when it rises by more than 1 mm, and neutral otherwise. The simulator position is for evaluation only.
- [x] Save one record per trial and one per accepted reset. Report medians and IQRs for each arm's final distance from home, outcomes within 0.25 m, timeouts, and paired differences. Report the reset event counts and error changes.
- [x] Check shared outbound paths, deterministic replay, reset classification and the existing seed-107 dashboard result. Run the full suite and preserve the generated results.

These seeds vary the sensor-noise sequence in one arena and at one drift setting. The rate of helpful resets and the final homing success answer different questions.

## Verification

```powershell
python -B -m evaluation.experiments.live_visual_reset
python -B -m pytest -q -p no:cacheprovider
```

All 114 tests passed. The [experiment results](../../results/e2_live_multi_seed/e2_live.md) include the per-trial results and per-snapshot reset breakdown.
