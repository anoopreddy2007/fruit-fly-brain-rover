# P2 E3 Post-Turn Implementation Plan

**Goal** — Compare what happens after the first looming or range intervention in the existing head-on experiment.

**Architecture** — Reuse the controlled approach so the seeded layout, motion request, vision and range governor are identical to the [first-intervention experiment](2026-12-17-p2-local-e3-approach.md). Continue the same rover and world through the normal exploration controller after the stop. Keep the existing output formats and results for the earlier experiment.

**Tech stack** — Python, NumPy and pytest.

## Steps

- [x] Extract a private helper from `evaluation/experiments/looming_ablation.py` that returns the approach metrics and live rover and world. Keep `run_controlled_approach` returning the original metrics.
- [x] Add `run_post_turn(seed, enabled)` in `evaluation/experiments/looming_post_turn.py`. Run seeds 100–119 with both reflex settings. Start a 50-tick window at each arm's first intervention, with the range governor still enabled. Report any run that fails to reach an intervention separately.
- [x] Measure circle-overlap contact, minimum body clearance before and after handoff, and whether the rover passes the obstacle. Flag a low-progress episode if any 20-tick post-turn window ends less than 0.15 m from where it started. Stop the simulated trial on contact and keep that outcome separate from low progress.
- [x] Verify that each run carries forward its exact approach state. Test the low-progress rule and verify deterministic paired replays. Run the full suite and reproduce the original controlled output.
- [x] Save trial CSV, JSON and a Markdown comparison in `docs/results/e3_post_turn/`. Include paired clearance differences and intervention counts. Document the tick-sampled collision model and the 5-second observation limit.

## Verification

```powershell
python -B -m evaluation.experiments.looming_post_turn
python -B -m pytest -q -p no:cacheprovider
```

All 109 tests passed. The original controlled results and the new post-turn results reproduced byte-for-byte. See the [trial summary](../../results/e3_post_turn/e3_post_turn.md).
