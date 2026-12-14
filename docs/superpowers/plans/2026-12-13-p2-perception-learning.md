# P2 Perception and Learning Implementation Plan

**Goal** — Complete the P2 integration and produce reproducible evidence for the software demo.

**Architecture** — Keep perception and learning in their existing modules. Use the simulator to supply camera and sensor inputs and route motion requests through the governor. Evaluate each feature with matched seeds and controls.

**Tech stack** — Python, NumPy, pytest, Matplotlib and the existing browser dashboard.

**Spec** — Fly-Brain Rover PRD v3, tasks 2.1–2.9 and experiments E2, E3, E4 and E6.

## Phase 1 — Looming reflex (2.3–2.4)

- [x] Add a rover regression that injects a triggered advisory and compares the motion command with the reflex enabled and disabled.
- [x] Extend `safety/governor.py` to accept an optional `ReflexAdvisory`. Keep the existing front-distance override first. With a live advisory and a forward request, stop and turn in the suggested direction. Leave reverse commands alone for the vision check because the camera faces forward.
- [x] Route the advisory through the common motion execution path in `simulation/rover.py`. Expose an opt-in constructor flag and a reset-time dashboard control so baseline runs remain comparable.
- [x] Verify the focused regressions and the existing simulator suite with `python -B -m pytest -q -p no:cacheprovider`. Smoke-test the simulator session with reflex enabled and disabled.

## Phase 2 — Joint collision experiment (E3)

The current checkout lacks the P3 link emulator. Phase 1 uses the existing world eye renderer and local governor.

- [ ] Integrate with P3's camera, link impairment and governor interfaces. Identify which packets experience delay or loss and verify the zero-impairment baseline against Phase 1.
- [ ] Add `evaluation/experiments/looming_ablation.py`. Run reflex on/off at 0, 100 and 150 ms crossed with 0%, 5% and 15% packet loss, using at least 20 fixed paired seeds per cell. Test reproducibility, late and dropped packets, and that the independent governor remains active in both arms.
- [ ] Save raw outcomes, per-cell collision rates and median/IQR for clearance or collision counts. Report any null or adverse effect.

## Phase 3 — Visual reset and familiarity (2.5–2.6, E2)

- [x] Use estimated heading and stored CX vectors with the existing familiarity and CX reset interfaces. Keep reset opt-in for comparisons. Check novel, ambiguous and blank views before accepting a reset, and test repeat matches against continual resetting.
- [x] Rerun the textured and dark/blank E2 controls. Report return success within 0.25 m, median error and mid-route drift. Retain the existing results for comparison.

The interactive rover applies a small familiarity turn during normal exploration. Its avoidance and recovery paths keep their existing steering. Simulator tests check the wiring, while the E2 benchmark measures reset behaviour on scripted routes.

```powershell
python -B -m evaluation.experiments.visual_reset --reset-match-margin 0.03 --out-dir docs/results/e2_phase3
```

The [Phase 3 E2 results](../../results/e2_phase3/e2_visual_reset.md) use 20 matched seeds in each condition. With textured surroundings, median return error went from 0.378 m to 0.308 m, success within 0.25 m went from 6/20 to 8/20, and median mid-route drift went from 0.193 m to 0.180 m. Success within 0.05 m went from 1/20 to 0/20. The blank condition produced zero resets.

## Phase 4 — Optomotor steering (2.2)

- [x] Apply the bounded `optomotor_yaw_cmd` during normal exploration with steering limits. Keep avoidance and recovery commands authoritative. Enable it with the reset-time dashboard control.
- [x] Check turn direction, command limits, and absent or dropped frames. Repeat the synthetic 15% error and 10 FPS checks and verify the correction direction on rendered sparse landmarks.
- [ ] Validate on recorded camera clips when available. The repository currently contains no recorded camera fixtures.

## Phase 5 — Recurring learning (2.7–2.8, E4)

- [ ] Route MBON bias through P1's exploration hook. Feed food/arrival and bump/stall events to dopamine. Preserve weights between cycles and reset them between seeds. Verify the frozen control never changes weights.
- [ ] Run four cycles with 20 paired seeds per condition. Record food finds, path length, route entropy and weight changes. Compare the integrated run with the saved E4 experiment.

## Phase 6 — Demo and report

- [ ] Add controls for verified comparisons to `app.py`. Display the 2D rover, compound eye, looming, snapshot and learning outputs using simulator data. Check reset, pause and replay with a fixed seed.
- [ ] Update the P2 reports with commands, plots and limitations. Keep the DNp01 model marked as inspired by the connectome unless a sourced subgraph is extracted and verified for optional task 2.9.
