# P2 E2 Visual Reset Guard Implementation Plan

**Goal** — Test whether a position-consistency guard rejects harmful snapshot corrections and improves the rover's final home error.

**Architecture** — Apply the guard in the existing familiarity controller before a proposed reset starts the cooldown or changes either position estimate. Use the live rover trial and its existing truth-only scoring for the comparison.

## Steps

- [x] Add an opt-in guard that rejects snapshots more than 0.25 m from the path-integration estimate and requires two consecutive eligible observations of the same snapshot with advancing timestamps. Clear confirmation after a missing, ambiguous or rejected observation. Preserve existing reset behavior by default.
- [x] Compare reset off, current reset, and guarded reset on Corridor seeds 200–219. Freeze the guard settings before running the held-out Dense Maze and U-Bend layouts, both on seeds 220–239. Use the [live E2 drift and return settings](p2-e2-live-multi-seed.md) and verify identical outbound paths within each group.
- [x] Save trial and accepted-reset records. Summarize median home error, IQR, success within 0.25 m, timeouts, accepted reset effects, and counts of frames rejected or deferred by the guard. Compare guarded results with each baseline by matched seed.
- [x] Verify distant matches, repeated timestamps, interrupted confirmation, nearby confirmed matches and the existing unguarded E2 results. Run the full suite.

The guard's 0.25 m limit uses the existing homing tolerance as a conservative first setting. It can also reject real corrections once path integration has drifted by more than that distance. This experiment keeps the arena presets fixed and changes the sensor-noise seed within each layout.

## Verification

```powershell
python -B -m evaluation.experiments.guarded_visual_reset
python -B -m pytest -q -p no:cacheprovider
```

All 116 tests passed. All 40 Corridor baseline rows matched the earlier E2 results for error, completion status, success and reset count. The [180-run comparison](../../results/e2_guarded/e2_guarded.md) shows a lower median home error with the guard than with the current reset in all three layouts. Dense Maze retained 25 harmful resets, and guarded homing success was 1/20 there compared with 20/20 with reset off. In Tunnels, the guard removed the 19 timeouts seen with current reset, while all three arms finished outside the 0.25 m home tolerance.
