"""Interactive web-based visual simulator for the Fruit-Fly Brain Rover."""

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from navigation.mission import MissionState
from simulation.recurring_mission import (
    FORAGE_CYCLES,
    FORAGE_MAX_STEPS,
    RecurringMission,
    build_forage_layout,
)
from simulation.obstacle_approach import approach_tick, build_approach, wheel_display
from simulation.rover import Rover
from simulation.visual_memory_demo import (
    GYRO_BIAS as E2_GYRO_BIAS,
    GYRO_NOISE_STD as E2_GYRO_NOISE_STD,
    OUTBOUND_TICKS as E2_OUTBOUND_TICKS,
    SEED as E2_SEED,
    SPEED_NOISE_STD as E2_SPEED_NOISE_STD,
    VisualMemoryDemo,
)
from simulation.world import World

PRESETS = {
    "default": {
        "name": "Rich Obstacle Field (Default)",
        "obstacles": [
            [2.0, 0.0, 0.4],
            [3.5, 1.5, 0.5],
            [1.0, 2.5, 0.4],
            [2.8, -1.2, 0.45],
            [4.8, -0.4, 0.55],
            [5.6, 2.2, 0.5],
            [6.5, 0.6, 0.45],
            [4.0, 3.6, 0.5],
            [1.8, 4.2, 0.45],
            [-0.5, 3.4, 0.5],
            [-1.8, 1.6, 0.45],
            [-2.4, -0.8, 0.5],
            [-1.2, -2.5, 0.45],
            [1.2, -2.8, 0.5],
            [4.2, -2.6, 0.55],
            [7.2, -1.8, 0.5],
            [8.0, 1.8, 0.6],
            [6.2, 4.4, 0.5],
            [-3.5, 2.8, 0.55],
            [-3.8, -2.6, 0.5],
        ],
        "auto_return_step": 0,
    },
    "corridor": {
        "name": "Obstacle Corridor",
        "obstacles": [
            [1.6, 0.5, 0.45],
            [1.6, -0.5, 0.45],
            [3.2, 0.0, 0.55],
            [4.5, 1.0, 0.5],
            [4.5, -1.0, 0.5],
        ],
        "auto_return_step": 0,
    },
    "dense": {
        "name": "Dense Maze",
        "obstacles": [
            [1.5, 0.2, 0.35],
            [2.4, -0.8, 0.45],
            [2.8, 1.1, 0.4],
            [3.8, -0.1, 0.5],
            [1.2, 1.8, 0.4],
            [4.6, 1.4, 0.45],
            [5.5, -1.2, 0.5],
            [6.0, 0.3, 0.45],
            [0.2, -1.8, 0.45],
            [-1.4, 0.9, 0.45],
        ],
        "auto_return_step": 0,
    },
    "tunnels": {
        "name": "Tunnel A <-> Tunnel B (U-Bend)",
        "obstacles": (
            [[x, 1.4, 0.4] for x in [1.4, 2.3, 3.2, 4.1, 5.0]]
            + [[x, -1.4, 0.4] for x in [1.4, 2.3, 3.2, 4.1, 5.0]]
            + [[x, -4.2, 0.4] for x in [1.4, 2.3, 3.2, 4.1, 5.0, 5.9, 6.8]]
            + [[7.2, y, 0.4] for y in [1.8, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0]]
        ),
        "auto_return_step": 0,
    },
    "open": {
        "name": "Open Arena",
        "obstacles": [],
        "auto_return_step": 0,
    },
}


class SimulationSession:
    """Thread-safe container holding the active World and Rover state."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset(
            obstacles=PRESETS["default"]["obstacles"],
            auto_return_step=PRESETS["default"]["auto_return_step"],
        )

    def reset(
        self,
        obstacles=None,
        use_ground_truth: bool = False,
        gyro_bias: float = 0.0,
        gyro_noise_std: float = 0.0,
        speed_noise_std: float = 0.0,
        seed: int = 42,
        auto_return_step: int = 0,
        looming_reflex_enabled: bool = False,
        visual_reset_enabled: bool = False,
        optomotor_enabled: bool = False,
        forage_learning: bool | None = None,
        visual_memory_demo: bool = False,
        wheel_demo: bool = False,
    ):
        with self.lock:
            obs = [tuple(o) for o in (obstacles if obstacles is not None else [])]
            self.forage = None
            self.e2 = None
            self.wheel_demo = wheel_demo
            self.forage_events = []
            if visual_memory_demo:
                self.world = World([tuple(obstacle) for obstacle in PRESETS["corridor"]["obstacles"]])
                self.e2 = VisualMemoryDemo(self.world)
                self.rover = self.e2.reset_on.rover
            elif wheel_demo:
                seed = 102
                gyro_noise_std = 0.004
                gyro_bias = speed_noise_std = 0.0
                auto_return_step = 0
                use_ground_truth = visual_reset_enabled = optomotor_enabled = False
                self.rover, self.world = build_approach("head_on", seed, looming_reflex_enabled)
            elif forage_learning is None:
                self.world = World(obstacles=obs)
                self.rover = Rover(
                    use_ground_truth=bool(use_ground_truth),
                    gyro_bias=float(gyro_bias),
                    gyro_noise_std=float(gyro_noise_std),
                    speed_noise_std=float(speed_noise_std),
                    seed=int(seed),
                    looming_reflex_enabled=bool(looming_reflex_enabled),
                    visual_reset_enabled=bool(visual_reset_enabled),
                    optomotor_enabled=bool(optomotor_enabled),
                )
            else:
                food, obs = build_forage_layout(int(seed))
                self.world = World(obstacles=obs)
                self.forage = RecurringMission(
                    self.world, food, int(seed), learning_enabled=forage_learning
                )
                self._start_forage_cycle(1)
            self.step_count = 0
            self.auto_return_step = int(auto_return_step)
            self.last_obstacle = None
            self.last_speed = 0.0
            self.last_turn_rate = 0.0
            self.explore_trail = [[self.rover.x, self.rover.y]]
            self.return_trail = []
            self.return_start = None
            self.config = {
                "use_ground_truth": bool(use_ground_truth),
                "gyro_bias": float(gyro_bias),
                "gyro_noise_std": float(gyro_noise_std),
                "speed_noise_std": float(speed_noise_std),
                "seed": int(seed),
                "auto_return_step": int(auto_return_step),
                "looming_reflex_enabled": bool(looming_reflex_enabled),
                "visual_reset_enabled": bool(visual_reset_enabled),
                "optomotor_enabled": bool(optomotor_enabled),
                "forage_learning": forage_learning,
            }
            if self.e2 is not None:
                self.config.update(
                    seed=E2_SEED, gyro_bias=E2_GYRO_BIAS,
                    gyro_noise_std=E2_GYRO_NOISE_STD, speed_noise_std=E2_SPEED_NOISE_STD,
                    auto_return_step=E2_OUTBOUND_TICKS, use_ground_truth=False,
                    looming_reflex_enabled=False, optomotor_enabled=False,
                    visual_reset_enabled=False,
                )

    def _start_forage_cycle(self, cycle):
        self.forage.start_cycle(cycle)
        self.rover = self.forage.rover
        self.forage_cycle = cycle
        self.forage_cycle_steps = 0
        self.forage_outcome = None
        self.forage_food_collected = False
        self.explore_trail = [[self.rover.x, self.rover.y]]
        self.return_trail = []
        self.return_start = None

    def _step_forage(self, dt):
        if self.forage_outcome:
            if self.forage_cycle == FORAGE_CYCLES:
                return False
            self._start_forage_cycle(self.forage_cycle + 1)
        tick = self.forage.step(dt)
        self.step_count += 1
        self.forage_cycle_steps += 1
        self.last_obstacle = self.forage.last_obstacle
        self.last_speed = self.forage.last_command.speed
        self.last_turn_rate = self.forage.last_command.turn_rate
        point = [self.rover.x, self.rover.y]
        if self.forage.mission.state is MissionState.HOME or tick.returned_home:
            if not self.return_trail:
                self.return_start = point
            self.return_trail.append(point)
        else:
            self.explore_trail.append(point)
        if tick.collected_food:
            self.forage_food_collected = True
            self.forage_events.append({"cycle": self.forage_cycle, "event": "Food collected"})
        if tick.returned_home:
            self.forage_outcome = "Returned home"
        elif self.forage_cycle_steps >= FORAGE_MAX_STEPS:
            self.forage_outcome = "Timed out"
        if self.forage_outcome:
            self.forage_events.append({"cycle": self.forage_cycle, "event": self.forage_outcome})
        return True

    def step(self, count: int = 1, dt: float = 0.1):
        with self.lock:
            for _ in range(max(1, min(count, 200))):
                if self.e2 is not None:
                    if not self.e2.step():
                        break
                    self.step_count += 1
                    visible = self.e2.reset_on
                    self.last_obstacle = visible.last_obstacle
                    self.last_speed = visible.last_speed
                    self.last_turn_rate = visible.last_turn_rate
                    continue
                if self.forage is not None:
                    if not self._step_forage(dt):
                        break
                    continue
                if self.wheel_demo:
                    if self.rover.approach_complete:
                        break
                    command = approach_tick(self.rover, self.world)
                    self.step_count += 1
                    self.last_obstacle = {"distance": self.rover.front_distance}
                    self.last_speed = command.speed
                    self.last_turn_rate = command.turn_rate
                    self.explore_trail.append([self.rover.x, self.rover.y])
                    continue
                if (
                    self.auto_return_step > 0
                    and self.step_count == self.auto_return_step
                    and self.rover.mode == "EXPLORE"
                ):
                    self.rover.return_home()
                    self.return_start = [self.rover.x, self.rover.y]
                    self.return_trail.append([self.rover.x, self.rover.y])

                obstacle, command = self.rover.step(self.world, dt=dt)
                self.step_count += 1
                self.last_obstacle = obstacle
                self.last_speed = command.speed
                self.last_turn_rate = command.turn_rate

                pt = [self.rover.x, self.rover.y]
                if self.rover.mode == "RETURN_HOME":
                    if not self.return_trail:
                        self.return_start = pt
                    self.return_trail.append(pt)
                else:
                    self.explore_trail.append(pt)

    @property
    def editable_arena(self):
        return self.forage is None and self.e2 is None and not self.wheel_demo

    def trigger_return_home(self):
        with self.lock:
            if self.editable_arena and self.rover.mode != "RETURN_HOME":
                self.rover.return_home()
                pt = [self.rover.x, self.rover.y]
                self.return_start = pt
                self.return_trail.append(pt)

    def add_obstacle(self, x: float, y: float, radius: float = 0.4):
        with self.lock:
            if self.editable_arena:
                self.world.obstacles.append((float(x), float(y), float(radius)))

    def add_obstacle_behind(self, distance: float = 1.2, radius: float = 0.55):
        with self.lock:
            if not self.editable_arena:
                return
            bx = self.rover.x - distance * math.cos(self.rover.heading)
            by = self.rover.y - distance * math.sin(self.rover.heading)
            self.world.obstacles.append((bx, by, float(radius)))

    def remove_obstacle(self, index: int):
        with self.lock:
            if self.editable_arena and 0 <= index < len(self.world.obstacles):
                self.world.obstacles.pop(index)

    def state(self) -> dict:
        with self.lock:
            obs_dist = (
                self.last_obstacle["distance"]
                if self.last_obstacle is not None
                else self.world.max_sensor_range
            )
            true_dist_home = math.hypot(self.rover.x, self.rover.y)
            mode = self.rover.mode
            est_x, est_y = self.rover.home_vector.x, self.rover.home_vector.y
            est_heading = self.rover.est_heading
            forage_state = None
            if self.forage is not None:
                mission = self.forage.mission
                cx = mission.cx.decode()
                est_x, est_y = cx.displacement_xy
                est_heading = cx.decoded_heading_rad
                mode = "RETURN_HOME" if mission.state is MissionState.HOME else mission.state.value
                eye = self.forage.eye_view
                forage_state = {
                    "cycle": self.forage_cycle,
                    "cycles": FORAGE_CYCLES,
                    "cycle_steps": self.forage_cycle_steps,
                    "max_steps": FORAGE_MAX_STEPS,
                    "complete": self.forage_cycle == FORAGE_CYCLES and self.forage_outcome is not None,
                    "food": self.forage.food_xy,
                    "food_collected": self.forage_food_collected,
                    "weight_delta": self.forage.mbon.weight_stats()["weight_delta_l2"],
                    "events": list(self.forage_events),
                    "eye": eye.grid.tolist() if eye is not None else None,
                }
            return {
                "step": self.step_count,
                "mode": mode,
                "forage": forage_state,
                **({"e2": self.e2.state()} if self.e2 is not None else {}),
                **({"e3": wheel_display(self.rover, self.last_speed, self.last_turn_rate)}
                   if self.wheel_demo else {}),
                "avoiding": self.rover.avoiding_obstacle,
                "recovering": self.rover.recovering,
                "homing_detour": self.rover.homing_detour,
                "escape_mode": self.rover.escape_mode,
                "graph_nodes": self.rover.place_graph.nodes,
                "graph_edges": [
                    [a, b]
                    for a, nbrs in self.rover.place_graph.edges.items()
                    for b, _ in nbrs
                    if a < b
                ],
                "penalties": self.rover.place_graph.penalties,
                "rays": self.rover.last_rays,
                "ray_range": self.rover.ray_range,
                "brain": self.rover.brain_telemetry,
                "true_pose": {
                    "x": self.rover.x,
                    "y": self.rover.y,
                    "heading": self.rover.heading,
                },
                "est_pose": {
                    "x": est_x,
                    "y": est_y,
                    "heading": est_heading,
                },
                "true_dist_home": true_dist_home,
                "est_dist_home": math.hypot(est_x, est_y),
                "obstacle_dist": obs_dist,
                "max_sensor_range": self.world.max_sensor_range,
                "speed": self.last_speed,
                "turn_rate": self.last_turn_rate,
                "obstacles": [list(o) for o in self.world.obstacles],
                "explore_trail": self.explore_trail,
                "return_trail": self.return_trail,
                "return_start": self.return_start,
                "config": self.config,
                "presets": {k: v["name"] for k, v in PRESETS.items()},
            }


SESSION = SimulationSession()

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fruit-Fly Brain Rover — Interactive Simulator</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131a2e;
      --border: #24304f;
      --text: #e6ecf8;
      --muted: #93a4c8;
      --accent: #38bdf8;
      --explore: #38bdf8;
      --return: #f59e0b;
      --danger: #f43f5e;
      --ok: #34d399;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: grid;
      grid-template-columns: 1fr 350px;
      height: 100vh;
      overflow: hidden;
    }
    .canvas-wrap {
      position: relative;
      display: flex;
      flex-direction: column;
      padding: 12px;
      gap: 10px;
    }
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      gap: 12px;
      flex-wrap: wrap;
    }
    .title { font-weight: 700; font-size: 15px; letter-spacing: 0.2px; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    button {
      background: #1e2946;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 7px 12px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { border-color: var(--accent); }
    button.primary { background: #0284c7; border-color: #38bdf8; }
    button.warn { background: #b45309; border-color: #f59e0b; }
    canvas {
      flex: 1;
      width: 100%;
      background: #070b16;
      border: 1px solid var(--border);
      border-radius: 10px;
      cursor: crosshair;
    }
    .hint {
      font-size: 12px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
    }
    .sidebar {
      background: var(--panel);
      border-left: 1px solid var(--border);
      padding: 14px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .card {
      background: #0e1426;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }
    .card h3 {
      margin: 0 0 10px 0;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: var(--muted);
    }
    .kv {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 6px 10px;
      font-size: 13px;
    }
    .kv .k { color: var(--muted); }
    .kv .v { font-family: ui-monospace, Consolas, monospace; font-weight: 600; }
    .ring-bars { display: grid; grid-template-columns: repeat(8, 1fr); gap: 3px; height: 26px; align-items: end; margin: 4px 0 8px 0; }
    .ring-bar { background: #38bdf8; border-radius: 2px; min-height: 2px; }
    .ring-bar.cpu4 { background: #f59e0b; }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
    }
    .badge.explore { background: rgba(56,189,248,0.18); color: #38bdf8; }
    .badge.return { background: rgba(245,158,11,0.18); color: #fbbf24; }
    .badge.avoid { background: rgba(244,63,94,0.2); color: #fb7185; }
    .field {
      display: flex;
      flex-direction: column;
      gap: 4px;
      margin-bottom: 10px;
      font-size: 12px;
    }
    .field label { color: var(--muted); display: flex; justify-content: space-between; }
    input[type="range"], input[type="number"], select {
      width: 100%;
      background: #17203a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 8px;
    }
    .row-check {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      margin-bottom: 10px;
    }
    .legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
    .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 4px; }
    @media (max-width: 980px) {
      #wheelPanel { transform: scale(0.72); transform-origin: top left; }
    }
    #wheelPanel {
      position: absolute; top: 18px; left: 18px; width: 254px; padding: 14px;
      background: #0e1426f5; font-size: 13px; pointer-events: none;
    }
    #wheelPanel p { margin: 8px 0 0; color: var(--muted); font-size: 12px; }
    #wheelAction { color: #67e8f9; font-size: 17px; }
    #wheelEye { width: 100%; height: 92px; margin: 8px 0; image-rendering: pixelated; }
    .motors { display: flex; gap: 8px; margin-top: 12px; }
    .motors div { flex: 1; background: #1e2946; border-radius: 7px; padding: 8px; }
    .motors b { display: block; font: 600 15px monospace; margin-top: 4px; color: #34d399; }
    .motors b.reverse { color: #fbbf24; }
    .sidebar:has(#selMission option:checked[value^="e3"]) #scenarioCard { order: -1; }
    #compoundEye { display: block; image-rendering: pixelated; cursor: default; border-radius: 4px; }
    #forageEvents { margin: 8px 0 0; padding-left: 18px; font-size: 12px; }
    #e2Summary, #e2LastReset { color: var(--muted); font-size: 12px; }
    #arenaLegend[hidden], #presetField[hidden], #autoReturnField[hidden] { display: none; }
    button:disabled, input:disabled, select:disabled { opacity: 0.5; cursor: default; }
  </style>
</head>
<body>
  <div class="canvas-wrap">
    <div class="topbar">
      <div class="title">Fruit-Fly Brain Rover — Live 2D Simulator</div>
      <div class="controls">
        <button id="btnPlay" class="primary">Execute (Play)</button>
        <button id="btnStep">Step +1</button>
        <button id="btnStep10">Step +10</button>
        <button id="btnReturn" class="warn">Return Home</button>
        <button id="btnBlockBehind">Block Behind Rover</button>
        <button id="btnReset">Reset</button>
      </div>
    </div>
    <div style="position:relative; flex:1; min-height:0">
      <canvas id="arena" style="position:absolute; inset:0; height:100%"></canvas>
      <section class="card" id="wheelPanel" hidden>
        <h3>P2 vision · Simulated Pi 4</h3>
        <strong id="wheelAction"></strong>
        <p>Compound eye · 16 × 8</p>
        <canvas id="wheelEye" width="16" height="8" aria-label="P2 compound eye"></canvas>
        <div class="kv">
          <span class="k">Looming</span><span class="v" id="wheelAlert"></span>
          <span class="k">Front range</span><span class="v" id="wheelRange"></span>
          <span class="k">Requested speed</span><span class="v" id="wheelRequest"></span>
          <span class="k">Governor</span><span class="v" id="wheelSource"></span>
        </div>
        <p>Mega → L298N · Wheel targets (m/s)</p>
        <div class="motors">
          <div>Left wheel<b id="wheelLeft"></b></div>
          <div>Right wheel<b id="wheelRight"></b></div>
        </div>
        <p id="wheelNote"></p>
      </section>
    </div>
    <div class="hint">
      <span id="arenaHint">Left-click arena to add an obstacle · Right-click an obstacle to remove it</span>
      <span class="legend" id="arenaLegend">
        <span><i class="dot" style="background:#38bdf8"></i>Explore</span>
        <span><i class="dot" style="background:#f59e0b"></i>Return Home</span>
        <span><i class="dot" style="background:#34d399"></i>Home (0,0)</span>
        <span><i class="dot" style="background:#a78bfa"></i>Brain Belief</span>
        <span><i class="dot" style="background:#f43f5e"></i>Obstacle</span>
        <span id="foodLegend" hidden><i class="dot" style="background:#facc15"></i>Food</span>
      </span>
    </div>
  </div>

  <aside class="sidebar">
    <div class="card">
      <h3>Live Telemetry</h3>
      <div class="kv">
        <span class="k">Step</span><span class="v" id="tStep">0</span>
        <span class="k">Mode</span><span class="v" id="tMode">EXPLORE</span>
        <span class="k">Sub-state</span><span class="v" id="tSub">CRUISE</span>
        <span class="k">True Pose</span><span class="v" id="tTruePose">(0.00, 0.00)</span>
        <span class="k">Brain Belief</span><span class="v" id="tEstPose">(0.00, 0.00)</span>
        <span class="k">Dist Home (True)</span><span class="v" id="tTrueDist">0.00 m</span>
        <span class="k">Dist Home (Est)</span><span class="v" id="tEstDist">0.00 m</span>
        <span class="k">Front Obstacle</span><span class="v" id="tObs">5.00 m</span>
        <span class="k">Memory / Blocked</span><span class="v" id="tMem">1 / 0</span>
        <span class="k">Speed / Turn</span><span class="v" id="tCmd">0.00 / 0.00</span>
      </div>
    </div>

    <div class="card">
      <h3>Fruit-Fly Brain Activity</h3>
      <div style="font-size:11px;color:var(--muted);">EPG Compass Ring (8 cols)</div>
      <div class="ring-bars" id="epgBars"></div>
      <div style="font-size:11px;color:var(--muted);">CPU4 Home Memory (8 cols)</div>
      <div class="ring-bars" id="cpu4Bars"></div>
      <div class="kv">
        <span class="k">PFL3 Wheels (L / R)</span><span class="v" id="bPfl">0.00 / 0.00</span>
        <span class="k">Kenyon Cells</span><span class="v" id="bKc">0 / 2000</span>
        <span class="k">MBON Valence</span><span class="v" id="bMbon">0.000</span>
        <span class="k">Dopamine (PAM/PPL1)</span><span class="v" id="bDa">0.0 / 0.0</span>
        <span class="k">Optic Flow / Loom</span><span class="v" id="bFlow">0.00 / OK</span>
        <span class="k">Visual Snapshots</span><span class="v" id="bSnap">0 (0.00)</span>
      </div>
    </div>

    <div class="card" id="scenarioCard">
      <h3>Scenario &amp; Playback</h3>
      <div class="field">
        <label for="selMission">Simulation mode</label>
        <select id="selMission">
          <option value="explore">Free exploration</option>
          <option value="e3_on">P2 wheels · Vision + range (E3)</option>
          <option value="e3_off">P2 wheels · Range only (E3)</option>
          <option value="e2">Visual memory comparison (E2)</option>
          <option value="learning">Recurring forage · Learning</option>
          <option value="frozen">Recurring forage · Frozen weights</option>
        </select>
      </div>
      <div class="field" id="presetField">
        <label>Preset Arena</label>
        <select id="selPreset">
          <option value="default">Rich Obstacle Field (Default)</option>
          <option value="tunnels">Tunnel A &lt;-&gt; Tunnel B (U-Bend)</option>
          <option value="corridor">Obstacle Corridor</option>
          <option value="dense">Dense Maze</option>
          <option value="open">Open Arena</option>
        </select>
      </div>
      <div class="row-check">
        <input id="chkFollow" type="checkbox" checked />
        <label for="chkFollow">Camera Follow Rover (scroll to zoom)</label>
      </div>
      <div class="field">
        <label><span>Speed (steps/sec)</span><span id="lblFps">20</span></label>
        <input id="rngFps" type="range" min="1" max="60" value="20" />
      </div>
      <div class="field" id="autoReturnField">
        <label><span>Auto Return-Home Step (0 = manual only)</span></label>
        <input id="numAutoReturn" type="number" min="0" max="5000" step="10" value="0" />
      </div>
    </div>

    <div class="card" id="foragePanel" hidden>
      <h3>Recurring Forage</h3>
      <div class="kv">
        <span class="k">Condition</span><span class="v" id="fCondition"></span>
        <span class="k">Cycle / Seed</span><span class="v" id="fCycle"></span>
        <span class="k">Cycle progress</span><span class="v" id="fProgress"></span>
        <span class="k">MBON weight change (L2)</span><span class="v" id="fWeights"></span>
      </div>
      <p class="k">Compound eye (8 × 16, normalized contrast)</p>
      <canvas id="compoundEye" width="16" height="8" aria-label="Latest compound-eye frame"></canvas>
      <ol id="forageEvents" aria-label="Food and home events"></ol>
    </div>

    <div class="card" id="e2Panel" hidden>
      <h3>Visual Memory Comparison</h3>
      <p id="e2Summary"></p>
      <div class="kv">
        <span class="k"><i class="dot" style="background:#f59e0b"></i>Reset off</span><span class="v" id="e2OffStatus"></span>
        <span class="k">Final home error</span><span class="v" id="e2OffError"></span>
        <span class="k"><i class="dot" style="background:#22d3ee"></i>Reset on</span><span class="v" id="e2OnStatus"></span>
        <span class="k">Final home error</span><span class="v" id="e2OnError"></span>
        <span class="k">Visual resets (off / on)</span><span class="v" id="e2ResetCount"></span>
      </div>
      <p id="e2LastReset"></p>
    </div>

    <div class="card" id="brainSettings">
      <h3>Brain &amp; Sensor Noise</h3>
      <div class="row-check">
        <input id="chkGT" type="checkbox" />
        <label for="chkGT">Use Ground Truth (disable drift)</label>
      </div>
      <div class="row-check">
        <input id="chkLoomingReflex" type="checkbox" />
        <label for="chkLoomingReflex">Enable looming reflex on reset</label>
      </div>
      <div class="row-check">
        <input id="chkVisualReset" type="checkbox" />
        <label for="chkVisualReset">Enable visual reset on reset</label>
      </div>
      <div class="row-check">
        <input id="chkOptomotor" type="checkbox" />
        <label for="chkOptomotor">Enable optomotor steering on reset</label>
      </div>
      <div class="field">
        <label><span>Gyro Bias (rad/s)</span><span id="lblBias">0.00</span></label>
        <input id="rngBias" type="range" min="-0.15" max="0.15" step="0.005" value="0" />
      </div>
      <div class="field">
        <label><span>Gyro Noise Std</span><span id="lblGNoise">0.00</span></label>
        <input id="rngGNoise" type="range" min="0" max="0.2" step="0.005" value="0" />
      </div>
      <div class="field">
        <label><span>Speed Noise Std</span><span id="lblSNoise">0.00</span></label>
        <input id="rngSNoise" type="range" min="0" max="0.25" step="0.005" value="0" />
      </div>
      <div class="field">
        <label><span>Random Seed</span></label>
        <input id="numSeed" type="number" value="42" />
      </div>
      <button id="btnApply" style="width:100%">Apply &amp; Restart</button>
    </div>
  </aside>

  <script>
    const canvas = document.getElementById("arena");
    const ctx = canvas.getContext("2d");
    let state = null;
    let playing = false;
    let timer = null;
    let pendingRequests = 0;
    let requestQueue = Promise.resolve();
    let view = { scale: 65, cx: 2.0, cy: 1.0 };

    function api(path, body = null) {
      const opts = body
        ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
        : { method: "GET" };
      pendingRequests += 1;
      requestQueue = requestQueue.then(async () => {
        const res = await fetch(path, opts);
        if (!res.ok) throw new Error(`Simulator request failed (${res.status})`);
        state = await res.json();
        render();
      }).catch((error) => {
        console.error(error);
        pause();
      }).finally(() => { pendingRequests -= 1; });
      return requestQueue;
    }

    function worldToScreen(wx, wy) {
      const w = canvas.width;
      const h = canvas.height;
      return [
        w / 2 + (wx - view.cx) * view.scale,
        h / 2 - (wy - view.cy) * view.scale,
      ];
    }

    function screenToWorld(sx, sy) {
      const w = canvas.width;
      const h = canvas.height;
      return [
        (sx - w / 2) / view.scale + view.cx,
        -(sy - h / 2) / view.scale + view.cy,
      ];
    }

    function resizeCanvas() {
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(300, Math.floor(rect.width));
      canvas.height = Math.max(300, Math.floor(rect.height));
      if (state) render();
    }
    window.addEventListener("resize", resizeCanvas);

    function drawTrail(pts, color) {
      if (!pts || pts.length < 2) return;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const [sx, sy] = worldToScreen(p[0], p[1]);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }

    function drawRover(x, y, heading, color, dashed = false) {
      const [sx, sy] = worldToScreen(x, y);
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(-heading);
      if (dashed) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(14, 0);
      ctx.lineTo(-10, -8);
      ctx.lineTo(-6, 0);
      ctx.lineTo(-10, 8);
      ctx.closePath();
      ctx.fillStyle = dashed ? "rgba(167, 139, 250, 0.28)" : color;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    function render() {
      if (!state) return;
      if (document.getElementById("chkFollow").checked) {
        view.cx = state.true_pose.x;
        view.cy = state.true_pose.y;
      }
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      // Grid (1m spacing)
      const [xMin, yMax] = screenToWorld(0, 0);
      const [xMax, yMin] = screenToWorld(w, h);
      ctx.strokeStyle = "#16203a";
      ctx.lineWidth = 1;
      for (let gx = Math.floor(xMin); gx <= Math.ceil(xMax); gx++) {
        const [sx] = worldToScreen(gx, 0);
        ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, h); ctx.stroke();
      }
      for (let gy = Math.floor(yMin); gy <= Math.ceil(yMax); gy++) {
        const [, sy] = worldToScreen(0, gy);
        ctx.beginPath(); ctx.moveTo(0, sy); ctx.lineTo(w, sy); ctx.stroke();
      }

      // Origin axes
      const [ox, oy] = worldToScreen(0, 0);
      ctx.strokeStyle = "#26355c";
      ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(w, oy); ctx.stroke();

      // Home marker
      ctx.beginPath();
      ctx.arc(ox, oy, 8, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(52, 211, 153, 0.25)";
      ctx.fill();
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2;
      ctx.stroke();

      if (state.forage && !state.forage.food_collected) {
        const [fx, fy] = worldToScreen(...state.forage.food);
        ctx.fillStyle = "#facc15";
        ctx.beginPath();
        ctx.arc(fx, fy, 6, 0, Math.PI * 2);
        ctx.fill();
      }

      // Obstacles
      for (const [obx, oby, r] of state.obstacles) {
        const [sx, sy] = worldToScreen(obx, oby);
        ctx.beginPath();
        ctx.arc(sx, sy, r * view.scale, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(244, 63, 94, 0.28)";
        ctx.fill();
        ctx.strokeStyle = "#f43f5e";
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Directional Whisker Rays (hand-like projections)
      const tp = state.true_pose;
      const [rx, ry] = worldToScreen(tp.x, tp.y);
      const rayRange = state.ray_range || 2.2;
      if (state.rays && state.rays.length) {
        for (const r of state.rays) {
          const ang = tp.heading + (r.angle_deg * Math.PI) / 180;
          const hx = tp.x + r.distance * Math.cos(ang);
          const hy = tp.y + r.distance * Math.sin(ang);
          const [sx, sy] = worldToScreen(hx, hy);
          const hit = r.distance < rayRange - 0.05;
          ctx.beginPath();
          ctx.moveTo(rx, ry);
          ctx.lineTo(sx, sy);
          ctx.strokeStyle = hit
            ? (r.distance < 0.8 ? "rgba(244, 63, 94, 0.85)" : "rgba(251, 191, 36, 0.75)")
            : "rgba(56, 189, 248, 0.35)";
          ctx.lineWidth = hit ? 2 : 1.2;
          ctx.stroke();
          if (hit) {
            ctx.beginPath();
            ctx.arc(sx, sy, 3.2, 0, Math.PI * 2);
            ctx.fillStyle = r.distance < 0.8 ? "#f43f5e" : "#fbbf24";
            ctx.fill();
          }
        }
      }

      // Breadcrumb PlaceGraph (nodes & edges)
      if (state.graph_nodes && state.graph_edges) {
        ctx.strokeStyle = "rgba(52, 211, 153, 0.25)";
        ctx.lineWidth = 1.2;
        for (const [a, b] of state.graph_edges) {
          const na = state.graph_nodes[a], nb = state.graph_nodes[b];
          if (!na || !nb) continue;
          const [ax, ay] = worldToScreen(na[0], na[1]);
          const [bx, by] = worldToScreen(nb[0], nb[1]);
          ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        }
        ctx.fillStyle = "rgba(52, 211, 153, 0.45)";
        for (const [nx, ny] of state.graph_nodes) {
          const [sx, sy] = worldToScreen(nx, ny);
          ctx.beginPath(); ctx.arc(sx, sy, 2.5, 0, Math.PI * 2); ctx.fill();
        }
      }

      // PPL1 Blocked Markers
      if (state.penalties) {
        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 2;
        for (const [px, py] of state.penalties) {
          const [sx, sy] = worldToScreen(px, py);
          ctx.beginPath();
          ctx.moveTo(sx - 5, sy - 5); ctx.lineTo(sx + 5, sy + 5);
          ctx.moveTo(sx + 5, sy - 5); ctx.lineTo(sx - 5, sy + 5);
          ctx.stroke();
        }
      }

      // Trails
      if (state.e2) {
        drawTrail(state.e2.outbound_trail, "#94a3b8");
        drawTrail(state.e2.off.return_trail, "#f59e0b");
        drawTrail(state.e2.on.return_trail, "#22d3ee");
        const reset = state.e2.on.last_reset;
        if (reset) {
          const [rx, ry] = worldToScreen(...reset.position);
          ctx.beginPath();
          ctx.arc(rx, ry, 6, 0, 2 * Math.PI);
          ctx.strokeStyle = "#22d3ee";
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      } else {
        drawTrail(state.explore_trail, "#38bdf8");
        drawTrail(state.return_trail, "#f59e0b");
      }

      // Return start marker
      if (state.return_start) {
        const [rsx, rsy] = worldToScreen(state.return_start[0], state.return_start[1]);
        ctx.fillStyle = "#f59e0b";
        ctx.fillRect(rsx - 4, rsy - 4, 8, 8);
      }

      // Estimated pose (brain belief) & True pose
      const ep = state.est_pose;
      drawRover(ep.x, ep.y, ep.heading, "#a78bfa", true);
      if (state.e2) {
        const off = state.e2.off.pose;
        drawRover(off.x, off.y, off.heading, "#f59e0b");
        drawRover(tp.x, tp.y, tp.heading, "#22d3ee");
      } else {
        drawRover(tp.x, tp.y, tp.heading, state.mode === "RETURN_HOME" ? "#f59e0b" : "#38bdf8", false);
      }

      if (state.e3 && state.step) {
        // Show each motor target beside its wheel, in the rover's local frame.
        ctx.save();
        ctx.translate(rx, ry);
        ctx.rotate(-tp.heading);
        for (const [y, speed] of [[-24, state.e3.left_m_s], [24, state.e3.right_m_s]]) {
          const dir = Math.sign(speed);
          ctx.strokeStyle = dir > 0 ? "#34d399" : "#fbbf24";
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(-13 * dir, y);
          ctx.lineTo(13 * dir, y);
          ctx.lineTo(6 * dir, y - 5);
          ctx.moveTo(13 * dir, y);
          ctx.lineTo(6 * dir, y + 5);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Update telemetry
      document.getElementById("tStep").textContent = state.step;
      const modeEl = document.getElementById("tMode");
      modeEl.textContent = state.e3 ? "E3 APPROACH" : state.mode;
      modeEl.className = state.mode === "RETURN_HOME" ? "v badge return" : "v badge explore";
      const sub = state.e3 ? (state.e3.complete ? "PIVOT" : state.step ? "FORWARD" : "READY")
        : state.recovering ? "RECOVERING" : state.escape_mode ? "ESCAPE" : state.avoiding ? "AVOIDING" : state.homing_detour ? "DETOUR" : "CRUISE";
      document.getElementById("tSub").innerHTML = (state.avoiding || state.recovering)
        ? `<span class="badge avoid">${sub}</span>` : sub;
      document.getElementById("tTruePose").textContent = `(${tp.x.toFixed(2)}, ${tp.y.toFixed(2)})`;
      document.getElementById("tEstPose").textContent = `(${ep.x.toFixed(2)}, ${ep.y.toFixed(2)})`;
      document.getElementById("tTrueDist").textContent = `${state.true_dist_home.toFixed(2)} m`;
      document.getElementById("tEstDist").textContent = `${state.est_dist_home.toFixed(2)} m`;
      document.getElementById("tObs").textContent = `${state.obstacle_dist.toFixed(2)} m`;
      document.getElementById("tMem").textContent = `${(state.graph_nodes || []).length} / ${(state.penalties || []).length}`;
      document.getElementById("tCmd").textContent = `${state.speed.toFixed(2)} / ${state.turn_rate.toFixed(2)}`;

      // Neural brain telemetry
      const b = state.brain || {};
      const epg = b.epg_bump || [0,0,0,0,0,0,0,0];
      document.getElementById("epgBars").innerHTML = epg
        .map((v) => `<div class="ring-bar" style="height:${Math.max(8, Math.round(v * 100))}%"></div>`)
        .join("");
      const cpu4 = b.cpu4_memory || [0,0,0,0,0,0,0,0];
      const maxCpu = Math.max(1, ...cpu4.map((v) => Math.abs(v)));
      document.getElementById("cpu4Bars").innerHTML = cpu4
        .map((v) => `<div class="ring-bar cpu4" style="height:${Math.max(8, Math.round((Math.abs(v) / maxCpu) * 100))}%"></div>`)
        .join("");
      document.getElementById("bPfl").textContent = `${(b.pfl_left ?? 0).toFixed(2)} / ${(b.pfl_right ?? 0).toFixed(2)}`;
      document.getElementById("bKc").textContent = `${b.kc_active ?? 0} / 2000`;
      document.getElementById("bMbon").textContent = `${(b.mbon_valence ?? 0).toFixed(3)} (${(b.mbon_turn_bias ?? 0).toFixed(2)})`;
      document.getElementById("bDa").textContent = `${(b.pam ?? 0).toFixed(1)} / ${(b.ppl1 ?? 0).toFixed(1)}`;
      document.getElementById("bFlow").textContent = `${(b.flow_yaw ?? 0).toFixed(2)} / ${b.looming_triggered ? "ALERT" : "OK"}`;
      document.getElementById("bSnap").textContent = `${b.snapshot_nodes ?? 0} (${(b.snapshot_sim ?? 0).toFixed(2)})`;
      if (b.visual_reset_applied) document.getElementById("bSnap").textContent += " · reset applied";
      if (state.e3) {
        document.getElementById("bPfl").textContent = "—";
        document.getElementById("bSnap").textContent = "—";
      }
      if (state.forage) {
        for (const id of ["bPfl", "bFlow", "bSnap"]) document.getElementById(id).textContent = "—";
      }
      renderMissionControls();
      renderForage();
      renderVisualMemory();
      renderWheels();
    }

    function renderMissionControls() {
      const {forage, e2, e3} = state;
      for (const id of ["arenaLegend", "presetField", "autoReturnField", "brainSettings"]) {
        document.getElementById(id).hidden = Boolean(e2 || e3);
      }
      document.getElementById("arenaHint").textContent = e3
        ? `E3 · Seed ${state.config.seed} · Playback stops at the first override. Reset to replay.`
        : e2
        ? "E2 corridor · Amber: reset off · Cyan: reset on · Ring: last visual reset"
        : forage
        ? "Seeded E4 arena · Food and home events are logged in the sidebar"
        : "Left-click arena to add an obstacle · Right-click an obstacle to remove it";
      for (const id of ["selPreset", "numAutoReturn", "btnReturn", "btnBlockBehind",
        "chkGT", "chkLoomingReflex", "chkVisualReset", "chkOptomotor",
        "rngBias", "rngGNoise", "rngSNoise"]) {
        document.getElementById(id).disabled = Boolean(forage || e2 || e3);
      }
      document.getElementById("numSeed").disabled = Boolean(e2 || e3);
      const complete = Boolean(forage?.complete || e2?.complete || e3?.complete);
      for (const id of ["btnPlay", "btnStep", "btnStep10"]) {
        document.getElementById(id).disabled = complete;
      }
      if (complete) pause();
    }

    function renderForage() {
      const forage = state.forage;
      document.getElementById("foragePanel").hidden = !forage;
      document.getElementById("foodLegend").hidden = !forage;
      if (!forage) return;
      document.getElementById("fCondition").textContent = state.config.forage_learning ? "Learning" : "Frozen weights";
      document.getElementById("fCycle").textContent = `${forage.cycle}/${forage.cycles} · ${state.config.seed}`;
      document.getElementById("fProgress").textContent = forage.complete
        ? "Run complete" : `${forage.cycle_steps}/${forage.max_steps} steps`;
      document.getElementById("fWeights").textContent = forage.weight_delta.toFixed(3);
      const events = forage.events.map(({cycle, event}) => {
        const item = document.createElement("li");
        item.textContent = `Cycle ${cycle} · ${event}`;
        return item;
      });
      document.getElementById("forageEvents").replaceChildren(...events);
      drawEye("compoundEye", forage.eye);
    }

    function drawEye(id, grid) {
      const eye = document.getElementById(id);
      const eyeContext = eye.getContext("2d");
      eyeContext.clearRect(0, 0, eye.width, eye.height);
      grid?.forEach((row, y) => row.forEach((value, x) => {
        const gray = Math.round(255 * Math.max(0, Math.min(1, 0.5 + value / 4)));
        eyeContext.fillStyle = `rgb(${gray}, ${gray}, ${gray})`;
        eyeContext.fillRect(x, y, 1, 1);
      }));
    }

    function renderWheels() {
      const drive = state.e3;
      document.getElementById("wheelPanel").hidden = !drive;
      if (!drive) return;
      drawEye("wheelEye", drive.eye);
      const labels = {ready: "Ready", forward: "Forward", vision: "P2 reflex", range: "Range stop"};
      document.getElementById("wheelSource").textContent = labels[drive.source];
      document.getElementById("wheelAction").textContent = drive.complete
        ? (state.turn_rate > 0 ? "Pivot left" : "Pivot right") + " · Step " + state.step
        : drive.eye ? "Driving forward" : "Play to approach";
      document.getElementById("wheelAlert").textContent = !drive.eye ? "Waiting"
        : state.brain.looming_triggered ? "Detected" : "Clear";
      document.getElementById("wheelRange").textContent = drive.front_m === null
        ? "—" : drive.front_m.toFixed(3) + " m";
      document.getElementById("wheelRequest").textContent = drive.requested_m_s.toFixed(2) + " m/s";
      for (const [side, speed] of [["Left", drive.left_m_s], ["Right", drive.right_m_s]]) {
        const target = document.getElementById("wheel" + side);
        target.classList.toggle("reverse", speed < 0);
        target.textContent = (speed > 0 ? "↑ +" : speed < 0 ? "↓ " : "") + speed.toFixed(3);
      }
      document.getElementById("wheelNote").textContent = drive.source === "vision"
        ? "P2 detected expansion. The governor replaced forward motion with a turn."
        : drive.source === "range" ? "The 0.35 m range limit triggered a turn."
        : state.config.looming_reflex_enabled ? "P2 watches for expansion. Range protection stays active."
        : "P2 still sees the obstacle. Only range can override forward motion.";
    }

    function renderVisualMemory() {
      const e2 = state.e2;
      document.getElementById("e2Panel").hidden = !e2;
      if (!e2) return;
      document.getElementById("e2Summary").textContent =
        `Corridor · Seed ${e2.seed} · Gyro bias ${e2.gyro_bias} rad/s · Gyro noise σ ${e2.gyro_noise_std} rad/s · Speed noise σ ${e2.speed_noise_std} m/s`;
      for (const [label, run] of [["Off", e2.off], ["On", e2.on]]) {
        document.getElementById(`e2${label}Status`).textContent = run.status;
        const distance = run.home_error_m;
        document.getElementById(`e2${label}Error`).textContent = distance === null
          ? "Pending"
          : `${distance.toFixed(3)} m · ${run.within_home_tolerance ? "within" : "outside"} ${e2.home_tolerance_m.toFixed(2)} m`;
      }
      document.getElementById("e2ResetCount").textContent = `${e2.off.reset_count} / ${e2.on.reset_count}`;
      const reset = e2.on.last_reset;
      document.getElementById("e2LastReset").textContent = reset
        ? `Tick ${reset.tick} · Snapshot ${reset.snapshot_id} (${Math.round(100 * reset.similarity)}% match) · Estimated home distance ${reset.before_m.toFixed(3)} → ${reset.after_m.toFixed(3)} m`
        : "No visual reset yet";
    }

    function pause() {
      playing = false;
      if (timer) clearInterval(timer);
      timer = null;
      document.getElementById("btnPlay").textContent = "Execute (Play)";
    }

    function startLoop() {
      if (timer) clearInterval(timer);
      const fps = Number(document.getElementById("rngFps").value);
      timer = setInterval(() => {
        if (playing && !pendingRequests) api("/api/step", { count: 1 });
      }, Math.max(16, Math.floor(1000 / fps)));
    }

    document.getElementById("btnPlay").onclick = () => {
      if (playing) {
        pause();
      } else {
        playing = true;
        document.getElementById("btnPlay").textContent = "Pause";
        startLoop();
      }
    };
    document.getElementById("btnStep").onclick = () => api("/api/step", { count: 1 });
    document.getElementById("btnStep10").onclick = () => api("/api/step", { count: 10 });
    document.getElementById("btnReturn").onclick = () => api("/api/return_home", {});
    document.getElementById("btnBlockBehind").onclick = () => api("/api/obstacle/behind", {});
    document.getElementById("btnReset").onclick = () => applyReset(false);
    document.getElementById("btnApply").onclick = () => applyReset(false);
    document.getElementById("selPreset").onchange = () => applyReset(true);
    document.getElementById("selMission").onchange = () => applyReset(true);

    function applyReset(fromPreset) {
      pause();
      const missionMode = document.getElementById("selMission").value;
      const seedInput = document.getElementById("numSeed");
      const wheels = missionMode.startsWith("e3_");
      const seed = wheels || missionMode === "e2" ? undefined : Number(seedInput.value);
      if (seed !== undefined && (!Number.isSafeInteger(seed) || (missionMode !== "explore" && seed < 0))) {
        seedInput.setCustomValidity("Enter a whole number (zero or higher for recurring forage).");
        seedInput.reportValidity();
        seedInput.setCustomValidity("");
        return;
      }
      if (wheels && !state?.e3) {
        document.getElementById("rngFps").value = 4;
        document.getElementById("lblFps").textContent = "4";
      }
      view.scale = wheels ? 145 : state?.e3 ? 65 : view.scale;
      view.cx = wheels ? 0 : 2.0;
      view.cy = wheels ? 0 : 1.0;
      api("/api/reset", {
        preset: fromPreset ? document.getElementById("selPreset").value : null,
        obstacles: fromPreset ? null : (state ? state.obstacles : null),
        use_ground_truth: document.getElementById("chkGT").checked,
        wheel_demo: wheels,
        looming_reflex_enabled: wheels ? missionMode === "e3_on" : document.getElementById("chkLoomingReflex").checked,
        visual_reset_enabled: document.getElementById("chkVisualReset").checked,
        optomotor_enabled: document.getElementById("chkOptomotor").checked,
        forage_learning: ["learning", "frozen"].includes(missionMode) ? missionMode === "learning" : null,
        visual_memory_demo: missionMode === "e2",
        gyro_bias: Number(document.getElementById("rngBias").value),
        gyro_noise_std: Number(document.getElementById("rngGNoise").value),
        speed_noise_std: Number(document.getElementById("rngSNoise").value),
        seed,
        auto_return_step: Number(document.getElementById("numAutoReturn").value),
      });
    }

    document.getElementById("rngFps").oninput = (e) => {
      document.getElementById("lblFps").textContent = e.target.value;
      if (playing) startLoop();
    };
    document.getElementById("rngBias").oninput = (e) => {
      document.getElementById("lblBias").textContent = Number(e.target.value).toFixed(3);
    };
    document.getElementById("rngGNoise").oninput = (e) => {
      document.getElementById("lblGNoise").textContent = Number(e.target.value).toFixed(3);
    };
    document.getElementById("rngSNoise").oninput = (e) => {
      document.getElementById("lblSNoise").textContent = Number(e.target.value).toFixed(3);
    };

    canvas.addEventListener("click", (e) => {
      if (state?.forage || state?.e2 || state?.e3) return;
      const rect = canvas.getBoundingClientRect();
      const [wx, wy] = screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
      api("/api/obstacle/add", { x: wx, y: wy, radius: 0.4 });
    });

    canvas.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      if (state?.forage || state?.e2 || state?.e3) return;
      if (!state) return;
      const rect = canvas.getBoundingClientRect();
      const [wx, wy] = screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
      let hit = -1;
      state.obstacles.forEach((o, i) => {
        if (Math.hypot(o[0] - wx, o[1] - wy) <= o[2] + 0.15) hit = i;
      });
      if (hit >= 0) api("/api/obstacle/remove", { index: hit });
    });

    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      view.scale = Math.max(12, Math.min(200, view.scale * factor));
      if (state) render();
    }, { passive: false });

    resizeCanvas();
    api("/api/state").then(() => {
      if (!state) return;
      const learning = state.config.forage_learning;
      document.getElementById("selMission").value = state.e3
        ? (state.config.looming_reflex_enabled ? "e3_on" : "e3_off")
        : state.e2 ? "e2" : learning === null ? "explore" : learning ? "learning" : "frozen";
      document.getElementById("numSeed").value = state.config.seed;
    });
  </script>
</body>
</html>
"""


class SimulatorHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the simulator UI and JSON control endpoints."""

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/api/state":
            self._send_json(SESSION.state())
            return
        body = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        data = self._read_json()
        if self.path == "/api/step":
            SESSION.step(count=int(data.get("count", 1)))
        elif self.path == "/api/return_home":
            SESSION.trigger_return_home()
        elif self.path == "/api/obstacle/add":
            SESSION.add_obstacle(
                data.get("x", 0.0), data.get("y", 0.0), data.get("radius", 0.4)
            )
        elif self.path == "/api/obstacle/behind":
            SESSION.add_obstacle_behind()
        elif self.path == "/api/obstacle/remove":
            SESSION.remove_obstacle(int(data.get("index", -1)))
        elif self.path == "/api/reset":
            forage_learning = data.get("forage_learning")
            visual_memory_demo = data.get("visual_memory_demo", False)
            seed = data.get("seed", 42)
            wheel_demo = data.get("wheel_demo", False)
            if (
                type(visual_memory_demo) is not bool or type(wheel_demo) is not bool
                or visual_memory_demo + wheel_demo + (forage_learning is not None) > 1
                or (wheel_demo and type(data.get("looming_reflex_enabled", True)) is not bool)
            ):
                self._send_json({"error": "Select one simulation mode."}, status=400)
                return
            if forage_learning is not None and (
                not isinstance(forage_learning, bool) or type(seed) is not int or seed < 0
            ):
                self._send_json({"error": "Foraging needs a boolean learning option and a non-negative integer seed."}, status=400)
                return
            preset_key = data.get("preset")
            if preset_key and preset_key in PRESETS:
                preset = PRESETS[preset_key]
                obstacles = preset["obstacles"]
                auto_ret = preset["auto_return_step"]
            else:
                obstacles = data.get("obstacles")
                auto_ret = data.get("auto_return_step", 0)
            SESSION.reset(
                obstacles=obstacles,
                use_ground_truth=data.get("use_ground_truth", False),
                gyro_bias=data.get("gyro_bias", 0.0),
                gyro_noise_std=data.get("gyro_noise_std", 0.0),
                speed_noise_std=data.get("speed_noise_std", 0.0),
                seed=seed,
                auto_return_step=auto_ret,
                looming_reflex_enabled=data.get("looming_reflex_enabled", wheel_demo),
                visual_reset_enabled=data.get("visual_reset_enabled", False),
                optomotor_enabled=data.get("optomotor_enabled", False),
                forage_learning=forage_learning,
                visual_memory_demo=visual_memory_demo,
                wheel_demo=wheel_demo,
            )
        else:
            self._send_json({"error": "unknown endpoint"}, status=404)
            return
        self._send_json(SESSION.state())


def main(host: str = "127.0.0.1", port: int = 8000):
    server = ThreadingHTTPServer((host, port), SimulatorHandler)
    print(f"Fruit-Fly Brain Rover simulator running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
