"""A matched pair of live rover runs for the E2 dashboard demonstration."""

from collections import Counter
import math

from simulation.rover import Rover
from simulation.world import World


SEED = 107
DT = 0.1
GYRO_BIAS = 0.015
GYRO_NOISE_STD = 0.004
SPEED_NOISE_STD = 0.01
OUTBOUND_TICKS = 35
MAX_RETURN_TICKS = 250
HOME_SUCCESS_M = 0.25


class VisualMemoryTrial:
    def __init__(
        self, *, enable_reset_on_return: bool, seed: int = SEED, guard_reset: bool = False,
        check_return_route: bool = False,
    ):
        self.rover = Rover(
            seed=seed, gyro_bias=GYRO_BIAS,
            gyro_noise_std=GYRO_NOISE_STD, speed_noise_std=SPEED_NOISE_STD,
            visual_reset_guard_enabled=guard_reset,
            visual_reset_route_check_enabled=check_return_route,
        )
        self.enable_reset_on_return = enable_reset_on_return
        self.tick = 0
        self.outbound_trail = [(self.rover.x, self.rover.y)]
        self.return_trail = []
        self.reset_events = []
        self.reset_guard_counts: Counter[str] = Counter()
        self.outcome = None
        self.home_error_m = None
        self.last_obstacle = None
        self.last_speed = self.last_turn_rate = 0.0

    def step(self, world: World):
        if self.outcome is not None:
            return
        rover = self.rover
        if self.tick == OUTBOUND_TICKS:
            rover.return_home()
            rover.visual_reset_enabled = self.enable_reset_on_return
            self.return_trail.append((rover.x, rover.y))

        observation_position = (rover.x, rover.y)
        self.last_obstacle, command = rover.step(world, dt=DT)
        self.last_speed, self.last_turn_rate = command.speed, command.turn_rate
        self.tick += 1
        if self.tick <= OUTBOUND_TICKS:
            self.outbound_trail.append((rover.x, rover.y))
            return

        self.return_trail.append((rover.x, rover.y))
        event = rover.brain_telemetry.get("visual_reset_event")
        if event is not None and rover.brain_telemetry["visual_reset_applied"]:
            self.reset_events.append({"tick": self.tick, "position": observation_position, **event})
        guard_reason = rover.brain_telemetry.get("visual_reset_guard_reason")
        if guard_reason is not None:
            self.reset_guard_counts[guard_reason] += 1
        if rover._estimated_distance_home() <= rover.home_radius:
            self.outcome = "Estimated home reached"
        elif self.tick >= OUTBOUND_TICKS + MAX_RETURN_TICKS:
            self.outcome = "Timed out"
        if self.outcome:
            self.home_error_m = math.hypot(rover.x, rover.y)
            self.last_speed = self.last_turn_rate = 0.0

    def state(self):
        return {
            "pose": {"x": self.rover.x, "y": self.rover.y, "heading": self.rover.heading},
            "return_trail": list(self.return_trail),
            "reset_count": len(self.reset_events),
            "last_reset": self.reset_events[-1] if self.reset_events else None,
            "status": self.outcome or ("Returning" if self.return_trail else "Outbound"),
            "home_error_m": self.home_error_m,
            "within_home_tolerance": (
                self.home_error_m <= HOME_SUCCESS_M if self.home_error_m is not None else None
            ),
        }


class VisualMemoryDemo:
    def __init__(self, world: World, *, seed: int = SEED):
        self.world = world
        self.seed = seed
        self.reset_off = VisualMemoryTrial(enable_reset_on_return=False, seed=seed)
        self.reset_on = VisualMemoryTrial(enable_reset_on_return=True, seed=seed)

    @property
    def complete(self):
        return self.reset_off.outcome is not None and self.reset_on.outcome is not None

    def step(self):
        if self.complete:
            return False
        self.reset_off.step(self.world)
        self.reset_on.step(self.world)
        return True

    def state(self):
        return {
            "seed": self.seed,
            "gyro_bias": GYRO_BIAS,
            "gyro_noise_std": GYRO_NOISE_STD,
            "speed_noise_std": SPEED_NOISE_STD,
            "home_tolerance_m": HOME_SUCCESS_M,
            "complete": self.complete,
            "outbound_trail": list(self.reset_off.outbound_trail),
            "off": self.reset_off.state(),
            "on": self.reset_on.state(),
        }
