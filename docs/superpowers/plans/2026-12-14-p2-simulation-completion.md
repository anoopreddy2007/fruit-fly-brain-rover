# P2 Simulation Completion Implementation Plan

**Goal** — Finish recurring learning, measure the looming reflex in the local simulator, and improve simulator performance without changing seeded behavior.

**Architecture** — Reuse the P1 mission state machine, the existing world eye renderer, P2 learning and perception modules, and the governor. Headless experiments and the browser dashboard should use the same mission and control paths.

**Baseline** — GitHub main at 0046a15. The full suite passed 87 tests. The [original P2 plan](2026-12-13-p2-perception-learning.md) and its E2, E4 and E6 outputs remain the reference.

**Deferred scope** — Hardware assembly and bring-up, the camera module and recorded camera calibration, and joint E3 camera/link impairment testing. The local E3 run uses the current synthetic eye renderer with zero transport impairment. The optional sourced DNp01 subgraph is independent research scope.

## Phase 1 — Finish recurring learning in the full simulator (E4)

- [ ] Add a headless recurring mission entry point under simulation/ that uses navigation/mission.py and the existing Rover control and governor paths. Use the same entry point from the optional recurring-mission dashboard mode. Decide ownership of mission state and motion commands before wiring it in. Keep free exploration as the existing default.
- [ ] In simulation/rover.py and navigation/mission.py, pass MBON turn bias through the P1 exploration hook once per step. Route food and home arrival as one-time rewards and actual bump/stall events as penalties. Keep weights across cycles, reset transient traces at cycle boundaries, and create fresh weights for each seed. Keep obstacle recovery and the governor authoritative.
- [ ] Add integration checks for one reward per event, weight retention between cycles, reset between seeds, and exact weight equality throughout a frozen run. Cover seeds in which food is never found.
- [ ] Add an integrated E4 runner under evaluation/experiments/. Run four cycles on at least 20 fixed paired seeds for learning on and frozen weights, with identical layout and noise inputs. Write separate JSON, CSV and Markdown results for food finds, path length, route entropy, return error, bumps and weight changes. Compare with the existing standalone E4, including null or adverse findings.

## Phase 2 — Establish the local collision baseline (E3)

- [ ] Add evaluation/experiments/looming_ablation.py using the current synthetic world, rover and governor. Include fixed seeded obstacle encounters and a yaw-only or obstacle-free control.
- [ ] Run looming on and off across at least 20 paired seeds per scenario. Keep the governor active in both conditions and hold initial state, timing and sensor noise constant within each pair. Record physical collisions from the simulated world, minimum clearance, looming interventions and governor interventions as distinct metrics.
- [ ] Add regressions for deterministic seeds, governor priority, and the yaw-only control. Save raw outcomes and per-scenario summaries. Keep existing E6 results separate because its comparison uses a different setup.

## Phase 3 — Measure and optimize the simulator

- [ ] Add a repeatable benchmark under evaluation/ with a fixed tick count, warm-up, seeds, obstacle layouts, fixed simulation dt and explicit feature settings. Include rover-only and dashboard-serialization measurements. Report median and p95 time per tick, steps per second and peak memory. Keep plotting and file output outside the measured tick loop.
- [ ] Profile a baseline before changing code. Inspect range ray queries, synthetic eye rendering, perception and learning updates, and telemetry serialization only as profiling candidates.
- [ ] Optimize the measured bottleneck. Before and after, compare seeded trajectories within documented numerical tolerance and check exact mission events, safety overrides and collision counts. Run the full test suite and record before/after measurements on the same PC. Keep optimization changes only if repeated measurements show an improvement and results remain equivalent.

## Phase 4 — Complete the demo and report

- [ ] Retain the existing looming, optomotor and reset toggles in app.py. Add a learning-on/frozen selector and show simulated compound-eye output, mission cycle and learning changes through existing telemetry. Display which preset and seed are active.
- [ ] Verify pause, reset, and replay of a fixed seeded command sequence. Confirm reset clears transient state, reinitializes the selected experiment and shows a fresh telemetry snapshot.
- [ ] Update docs/report/p2_vision.md and docs/report/p2_learning.md with the commands, evidence, limitations and hardware-dependent work still deferred.

## Verification at each phase

Run python -B -m pytest -q -p no:cacheprovider. Record the focused test result and the full-suite result, save reproducible outputs where the phase generates them, and give a short phase summary before advancing. Each phase should have its own commit.
