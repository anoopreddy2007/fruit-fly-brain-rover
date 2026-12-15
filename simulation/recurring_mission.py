"""Run the P1 mission controller on the shared simulated rover plant."""

from dataclasses import dataclass
import math
import random

import numpy as np

from learning.dopamine import DopamineModulator
from learning.mbon import MBONConfig, MBONReadout
from navigation.heading import normalize_angle
from navigation.mission import MissionConfig, MissionFSM, MissionState
from safety.governor import MotionCommand
from simulation.rover import Rover


FOOD_RADIUS = 0.30
FORAGE_CYCLES = 4
FORAGE_MAX_STEPS = 500


def build_forage_layout(seed: int) -> tuple[tuple[float, float], list[tuple[float, float, float]]]:
    """Generate the paired E4 arena and food position for a seed."""
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(-math.pi, math.pi))
    dist = float(rng.uniform(1.1, 1.5))
    food_xy = (dist * math.cos(angle), dist * math.sin(angle))

    obstacles: list[tuple[float, float, float]] = []
    for _ in range(40):
        ox = float(rng.uniform(-1.4, 1.4))
        oy = float(rng.uniform(-1.4, 1.4))
        rad = float(rng.uniform(0.18, 0.28))
        if math.hypot(ox, oy) < rad + 0.45:
            continue
        if math.hypot(ox - food_xy[0], oy - food_xy[1]) < rad + FOOD_RADIUS + 0.25:
            continue
        obstacles.append((ox, oy, rad))
        if len(obstacles) == 4:
            break

    return food_xy, obstacles


@dataclass(frozen=True)
class MissionTick:
    collected_food: bool
    returned_home: bool
    bump: bool
    stalled: bool
    reward: float


class RecurringMission:
    """Keep one learning circuit per seed and reset the simulator at each trial."""

    def __init__(self, world, food_xy, seed, *, learning_enabled):
        self.world = world
        self.food_xy = food_xy
        self.seed = seed
        self.mbon = MBONReadout(MBONConfig(learning_enabled=learning_enabled))
        self.dopamine = DopamineModulator()

    def start_cycle(self, cycle):
        trial_seed = self.seed * 1009 + cycle
        self.noise = random.Random(trial_seed)
        heading = self.noise.uniform(-math.pi, math.pi)
        self.rover = Rover(heading=heading, seed=trial_seed)
        self.rover.mbon = self.mbon
        self.rover.dopamine = self.dopamine
        self.mission = MissionFSM(
            config=MissionConfig(target_cycles=1),
            initial_heading_rad=heading,
            seed=trial_seed,
        )
        self.dopamine.reset_trace()
        self.left_ticks = self.right_ticks = self.yaw = 0.0
        self.was_bumping = self.was_stalled = False
        self.eye_view = None
        self.last_command = MotionCommand(0.0, 0.0)
        self.last_obstacle = None

    def _food_sensor(self):
        rover = self.rover
        dx, dy = self.food_xy[0] - rover.x, self.food_xy[1] - rover.y
        distance = math.hypot(dx, dy)
        bearing = normalize_angle(math.atan2(dy, dx) - rover.heading)
        if distance > 1.1 or abs(bearing) > math.pi / 3:
            return None, None
        if self.world.front_distance(rover.x, rover.y, rover.heading + bearing) < distance:
            return None, None
        return bearing, distance

    def step(self, dt=0.1):
        rover = self.rover
        obstacle = self.world.front_obstacle(rover.x, rover.y, rover.heading)
        front = self.world.max_sensor_range if obstacle is None else obstacle["distance"]
        contact = any(math.hypot(rover.x - x, rover.y - y) <= radius + 0.12
                      for x, y, radius in self.world.obstacles)
        stalled = rover.no_progress_steps >= 10
        bump_event = contact and not self.was_bumping
        stall_event = stalled and not self.was_stalled
        self.was_bumping, self.was_stalled = contact, stalled

        frame = self.world.render_eye_frame(rover.x, rover.y, rover.heading)
        view = rover.ommatidia.encode(frame, t_ms=rover.t_ms)
        self.eye_view = view
        bias, kc = self.mbon.evaluate(view, rover.kc_layer)
        bearing, distance = self._food_sensor()
        out = self.mission.step(
            gyro_z=self.yaw + self.noise.gauss(0.0, 0.004),
            left_ticks=round(self.left_ticks),
            right_ticks=round(self.right_ticks),
            dt=dt,
            range_m=front,
            bumper=contact,
            food_detected=distance is not None,
            food_bearing_rad=bearing,
            food_distance_m=distance,
            mbon_bias=bias.turn_bias,
        )
        learning = self.dopamine.step(
            kc, self.mbon, bias,
            food_found=out.food_collected_this_step,
            arrived_home=out.cycle_completed_this_step,
            bumper=bump_event,
            stalled=stall_event,
            t_ms=rover.t_ms,
        )

        geometry = self.mission.estimator.geometry
        left, right = out.command.left * 0.5, out.command.right * 0.5
        command = MotionCommand((left + right) / 2, (right - left) / geometry.wheel_base_m)
        self.last_obstacle = obstacle
        self.last_command = MotionCommand(0.0, 0.0)
        if out.state is not MissionState.COMPLETE:
            _, applied = rover._execute(command, dt, obstacle, front)
            self.last_command = applied
            self.yaw = applied.turn_rate
            half_difference = self.yaw * geometry.wheel_base_m / 2
            self.left_ticks += (applied.speed - half_difference) * dt / geometry.meters_per_tick
            self.right_ticks += (applied.speed + half_difference) * dt / geometry.meters_per_tick

        rover.brain_telemetry = {
            "epg_bump": self.mission.cx.epg.tolist(),
            "cpu4_memory": self.mission.cx.cpu4.tolist(),
            "kc_active": learning.kc_active_count,
            "mbon_valence": learning.net_valence,
            "mbon_turn_bias": learning.turn_bias,
            "pam": learning.pam,
            "ppl1": learning.ppl1,
        }
        return MissionTick(out.food_collected_this_step, out.cycle_completed_this_step,
                           bump_event, stall_event, learning.pam)
