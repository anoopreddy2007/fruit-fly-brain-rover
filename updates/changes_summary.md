# Session Updates — Fruit-Fly Brain Rover

**Date:** 2026-12-11

This document summarizes the environment setup, interactive simulator, and navigation improvements implemented in the workspace.

---

## 1. Environment & Dependencies
- Installed **Python 3.12.10** and created a local virtual environment at `.venv/`.
- Installed all dependencies from [requirements.txt](../requirements.txt) (`numpy`, `matplotlib`, `pytest`).

---

## 2. Live 2D Interactive Web Simulator ([app.py](../app.py))
Built a self-contained HTTP + HTML5 Canvas simulator (`ThreadingHTTPServer` at `http://127.0.0.1:8000`) wrapping `World` and `Rover`:
- **Playback & Manual Controls:** **Execute (Play/Pause)**, **Step +1**, **Step +10**, **Return Home**, **Block Behind Rover** (`/api/obstacle/behind`), and **Reset**, with `auto_return_step` defaulting to `0` (manual-only return home).
- **Arena Presets & Editing:**
  - `default` — 20-obstacle field
  - `tunnels` — **Tunnel A <-> Tunnel B (U-Bend)** layout
  - `corridor` — Obstacle Corridor
  - `dense` — Dense Maze
  - `open` — Open Arena
  - Left-click on the canvas to add an obstacle; right-click an obstacle to remove it.
- **Camera & Telemetry:** **Camera Follow Rover** toggle, mouse-wheel zoom, noise/bias/seed controls (`use_ground_truth`, `gyro_bias`, `gyro_noise_std`, `speed_noise_std`, `seed`), and live rendering of:
  - True pose vs. Brain Belief pose
  - 7 directional whisker rays (with hit indicators)
  - `PlaceGraph` breadcrumb nodes/edges and PPL1 blocked markers (`X`)
- Added `Cache-Control: no-store, no-cache, must-revalidate` on `GET /` to prevent stale browser caching.

---

## 3. Directional Whisker Ray Sensors ([simulation/world.py](../simulation/world.py))
- Added `World.ray_sensors(x, y, heading, angles_deg=None, max_range=None)` casting 7 individual rays (`+75°`, `+40°`, `+15°`, `0°`, `-15°`, `-40°`, `-75°`) using ray-circle intersection against `world.obstacles`.
- Preserved `World.front_obstacle()` and `World.front_distance()` for existing tests and contracts.

---

## 4. Topological Breadcrumb Memory & PPL1 Penalties ([navigation/place_graph.py](../navigation/place_graph.py))
Created `PlaceGraph` (`node_spacing=0.55`, `connect_radius=0.95`, `penalty_radius=0.9`):
- `update(x, y)`: Records spatial nodes from the rover's estimated pose and links consecutive/nearby nodes to capture corridors and loops.
- `mark_blocked(bx, by)`: Records PPL1-style aversive markers and adds edge penalties (`+50.0`) to nearby edges.
- `is_direction_penalized(x, y, heading, lookahead=0.9)`: Checks whether a heading points toward a penalized region.
- `shortest_path_to_home(x, y)`: Dijkstra search back to Home (node `0`) over unpenalized edges.

---

## 5. Rover Navigation & Loop-Breaking Fixes ([simulation/rover.py](../simulation/rover.py))
- **Braitenberg Ray Steering (`_analyze_rays`):** Uses forward rays (`0°`, `±15°`) for obstacle triggering (`ray_range = 2.2`) and computes an intensity-weighted `net_turn` from side/diagonal rays (`±15°`, `±40°`, `±75°`). Left and right wall repulsions cancel in open tunnels while pushing away from one-sided obstacles.
- **Smooth Arc Avoidance & No `EXPLORE` Snap-Back:** Replaced forced 8-step spin-in-place with proportional arc steering when obstacles are to the side, and removed `restore_exploration_heading` snap-back during `EXPLORE`.
- **Progress-Gated `homing_detour`:** Tracks `detour_hit_distance` and `detour_leave_margin = 0.25`, exiting detour only when `_home_route_clear()` is true and either `distance_home` improved or `obstacle_distance >= self.ray_range - 0.1` (fixed from `2.5` so open-space exit triggers properly within `ray_range = 2.2`).
- **Graph-Guided Homing & `escape_mode`:** Marks blocked Home-facing directions in `place_graph`, follows unpenalized `shortest_path_to_home()` waypoints when available, and uses `escape_mode` to commit forward out of blocked tunnels until clear.

---

## 6. Full Drosophila Neural Stack Integration
Stitched all remaining brain subsystems into the live 2D simulator (`World` + `Rover` + `app.py`):
- **Compound Eye (`World.render_eye_frame` -> `OmmatidiaEncoder`):** Synthesizes an `8x16` grayscale view over a `60°` forward FOV from 2D obstacles and normalizes contrast.
- **Central Complex & PFL3 (`CentralComplex`, `PFLSteering`):** Runs the 8-column EPG compass ring and CPU4 path-integration memory alongside `HomeVector`, and computes differential left/right wheel commands.
- **Optic Flow, Looming & Visual Snapshots (`OpticFlowEstimator`, `LoomingReflex`, `SnapshotGraph`):** Estimates visual yaw flow, monitors looming radial expansion, and stores compass-aligned visual snapshots.
- **Mushroom Body Plasticity (`KenyonCellLayer`, `MBONReadout`, `DopamineModulator`):** Encodes ~2,000-neuron sparse KC activity, evaluates approach/avoid valence (`turn_bias` gently guides exploration), and updates weights via PAM (home arrival) and PPL1 (bumper/stall) reinforcement.
- **Safety Governor (`apply_safety`):** Enforces hard proximity override (`threshold=0.35 m`) on final motion commands.
- **Live Brain UI Card ([app.py](../app.py)):** Displays live 8-column EPG & CPU4 bar charts, PFL3 L/R wheel commands, active Kenyon cells, MBON valence, PAM/PPL1 dopamine, optic flow/looming status, and visual snapshot count/similarity.

---

## 7. Active Control vs. Telemetry & How to Close the Visual Feedback Loop

### What Currently Controls the Rover vs. Telemetry-Only
- **Actively controlling motion:**
  - `World.ray_sensors()` + `_analyze_rays()` (7-ray Braitenberg steering & tunnel centering)
  - `PlaceGraph` + PPL1 penalties + `escape_mode` (blocked-route avoidance & detouring)
  - `MBONReadout` (`0.15 * mb_bias.turn_bias` nudge during `EXPLORE`)
  - `apply_safety()` (`0.35 m` hard proximity override)
- **Running as live telemetry (not yet feeding back into state correction):**
  - `CentralComplex`, `SnapshotGraph`, `OpticFlowEstimator`, and `LoomingReflex` run every step and populate the **Fruit-Fly Brain Activity** UI card, but do not yet correct `est_heading` or `home_vector` when gyro/speed noise is enabled.

### How to Integrate Visual Sensors to Cancel Gyro & Odometry Noise
1. **Optic Flow Gyro-Bias Damping (`OpticFlowEstimator`):**
   - Compare `flow_est.yaw_rate_rad_s` (measured from horizontal `8x16` frame shift) against the noisy gyro rate in `_integrate()` to estimate and subtract steady `gyro_bias`.
2. **Visual Compass & Home-Vector Reset (`SnapshotGraph` + `CentralComplex.blend_visual_reset`):**
   - When `snap_match.matched_node_id is not None` and `snap_match.similarity` exceeds a match threshold (e.g. `0.85`), retrieve the matched `SnapshotNode` from `self.snapshot_graph.nodes`.
   - Call `self.cx.blend_visual_reset(target_displacement_xy=node.cpu4_vector, weight=0.4, target_heading_rad=node.heading_rad)` and sync `self.est_heading` and `self.home_vector` with `self.cx.decode()` so the drifted belief snaps back toward the visually recognized landmark.
3. **Looming Reflex Override (`LoomingReflex`):**
   - When `looming_adv.triggered` is `True` with high confidence, trigger `avoiding_obstacle = True` (or emergency braking) using `looming_adv.turn_cmd` before physical proximity thresholds are reached.

---

## 8. How to Run the Simulation

### 1. Activate the Virtual Environment (PowerShell)
From `c:\Users\my pc\Documents\ALL FILES\IDP`:
```powershell
.\.venv\Scripts\Activate.ps1
```
*(Or run directly without activating via `.\.venv\Scripts\python.exe ...`.)*

### 2. Start the Live 2D Interactive Simulator
```powershell
.\.venv\Scripts\python.exe -u app.py
```
Then open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser:
- **Execute (Play) / Pause / Step +1 / Step +10:** Run or step through the simulation.
- **Return Home:** Manually trigger `RETURN_HOME` (`Auto Return-Home Step` defaults to `0`).
- **Block Behind Rover / Left-click / Right-click:** Add or remove obstacles live on the arena.
- **Presets:** Switch between `Rich Obstacle Field`, `Tunnel A <-> Tunnel B (U-Bend)`, `Obstacle Corridor`, `Dense Maze`, and `Open Arena`.
- **Brain & Sensor Noise:** Adjust `Gyro Bias`, `Gyro Noise Std`, `Speed Noise Std`, `Seed`, or toggle `Use Ground Truth`, then click **Apply & Restart**.

### 3. Run Automated Tests & Experiments
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m evaluation.experiments.visual_reset
.\.venv\Scripts\python.exe -m evaluation.experiments.homing_noise
.\.venv\Scripts\python.exe -m evaluation.experiments.forage_learning
.\.venv\Scripts\python.exe -m evaluation.experiments.connectome_ablation
```

---

## 9. Verification
- **Full test suite:** `.\.venv\Scripts\python.exe -m pytest -q` — **70 passed in 4.86s**.
- **Tunnel A <-> Tunnel B & 3-sided box checks:** Verified the rover traverses Tunnel A, bypasses a rear blockage via Tunnel B to Home (`0.090m`), and escapes a 3-sided boxed tunnel to turn back toward Home (`2.172m` by step 500).
