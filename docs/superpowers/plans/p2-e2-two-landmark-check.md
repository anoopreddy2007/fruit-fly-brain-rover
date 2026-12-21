# P2 E2 Two-Landmark Check Implementation Plan

**Goal** — Test whether route order helps distinguish visually similar locations before a reset.

**Architecture** — Keep the current position and two-frame checks. At return start, freeze the snapshot graph's outbound edges. Require two distinct, confirmed snapshots in reverse order along an outbound edge. Evaluate the same rover and use simulated truth only for scoring.

## Steps

- [x] Add an opt-in route check. Give the first confirmed landmark a two-second validity window. Repeated sightings of that landmark cannot confirm a pair or extend its window. A second eligible landmark confirms the pair only if the frozen outbound graph contains the reverse edge. Clear the pair after an accepted reset.
- [x] Preserve the current guard and reset-off modes. Check that the new mode rejects wrong-order, stale and return-learned pairs, and still applies a valid correction for a fresh reverse-order pair.
- [x] Compare the three modes with matched seeds and the existing E2 drift settings. Use Dense Maze seeds 240–259 as a regression case. Hold out Rich Obstacle Field and a new Staggered Lane layout with seeds 260–279, and freeze the check settings before the held-out runs.
- [x] Record harmful, helpful and neutral resets, rejected and deferred frames, median final home error, IQR, and finishes within 0.25 m. Preserve trial and event data and flag layouts where the route check suppresses every reset. Run the full suite.

The forward-facing camera may make outbound landmarks difficult to recognize on the return. The test will distinguish a useful confirmed reset from a run that simply behaves like reset off.

## Verification

```powershell
python -B -m evaluation.experiments.two_landmark_visual_reset
python -B -m pytest -q -p no:cacheprovider
```

All 122 tests passed. The [180-trial comparison](../../results/e2_two_landmark/e2_two_landmark.md) found zero accepted route-checked resets. This kept the 27 harmful resets from the current guard out of the new arm, along with the five helpful resets. The verified route check remains an opt-in experiment.
