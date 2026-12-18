# P2 Local E3 Controlled Approach Implementation Plan

**Goal** — Measure whether the visual looming reflex stops an approaching rover earlier than the range governor alone.

**Architecture** — Keep the existing autonomous E3 baseline. Add a controlled approach that requests straight-line motion through the production perception, directional range and governor paths. Pair trial inputs by seed and vary only whether the visual advisory reaches the governor.

**Tech stack** — Python, NumPy and pytest.

**Spec** — [P2 simulation completion plan](2026-12-14-p2-simulation-completion.md), local E3, and the [initial local E3 results](../../results/e3_local/e3_local.md).

## Steps

- [x] Extract the rover's existing camera, flow and looming update into a method shared by the normal controller and the controlled trial. Preserve the default thresholds and hysteresis.
- [x] Add a head-on approach and an empty-arena control. Use seeds 100–119 in both arms, a forward request of 0.7 m/s, a 0.1 s tick and a 40-tick cap. Keep the range override active at its existing threshold. End each approach at the first changed command, collision or time limit.
- [x] Verify deterministic replays, a real optical intervention before the range stop, a range stop with the visual reflex disabled, and an empty control without either intervention.
- [x] Save raw trial pairs and per-condition collision rates, intervention counts, and median and IQR for body clearance. Report the paired clearance difference. Keep output separate from the original run.

The controlled approach isolates the governor response from the autonomous navigation policy. Measure contact and clearance through the first intervention. Validation after an avoidance maneuver and latency or packet-loss conditions is outside this experiment.

## Verification

```powershell
python -B -m evaluation.experiments.looming_ablation --controlled
python -B -m pytest -q -p no:cacheprovider
```

The [controlled approach results](../../results/e3_controlled/e3_local.md) show 11 visual overrides and nine range overrides with the reflex enabled. All 20 head-on approaches with the reflex disabled ended at a range override. Neither arm collided during the measured approach.
