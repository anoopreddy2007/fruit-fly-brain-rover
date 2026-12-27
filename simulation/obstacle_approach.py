"""Shared E3 approach for the experiment and the live wheel display."""

import random

from navigation.estimator import WheelGeometry
from safety.governor import MotionCommand, apply_safety
from simulation.rover import Rover
from simulation.world import World


class ObservedRover(Rover):
    """Count changes to commands sent through the existing governor."""

    range_interventions = 0
    looming_interventions = 0

    eye = None
    front_distance = None
    source = "ready"
    requested = MotionCommand(0.0, 0.0)

    @property
    def approach_complete(self):
        return self.source in ("vision", "range")

    def _observe_looming(self, world):
        frame, flow, advisory = super()._observe_looming(world)
        self.eye = frame
        self.brain_telemetry.update(
            flow_yaw=flow.yaw_rate_rad_s,
            looming_triggered=advisory.triggered,
            looming_conf=advisory.confidence,
        )
        return frame, flow, advisory

    def _execute(self, command, dt, obstacle, front_dist=None):
        range_only = apply_safety(command, front_dist, threshold=0.35)
        result = super()._execute(command, dt, obstacle, front_dist)
        self.range_interventions += range_only != command
        self.looming_interventions += result[1] != range_only
        self.requested = command
        self.front_distance = front_dist
        self.source = "forward"
        if range_only != command:
            self.source = "range"
        elif result[1] != range_only:
            self.source = "vision"
        return result


def build_approach(scenario, seed, enabled):
    rng = random.Random(seed)
    distance = rng.uniform(1.7, 1.9)
    radius = rng.uniform(0.43, 0.47)
    obstacles = {"head_on": [(distance, 0.0, radius)], "empty": []}[scenario]
    world = World(obstacles)
    rover = ObservedRover(
        heading=rng.uniform(-0.02, 0.02), seed=seed,
        gyro_noise_std=0.004, looming_reflex_enabled=enabled,
    )
    return rover, world


def approach_tick(rover, world):
    """Use the normal sensor and governor path with a constant forward request."""
    requested = MotionCommand(0.7, 0.0)
    rover._observe_looming(world)
    rays = world.ray_sensors(rover.x, rover.y, rover.heading, max_range=rover.ray_range)
    rover.last_rays = rays
    front_dist, _, _, _ = rover._analyze_rays(rays)
    _, applied = rover._execute(requested, 0.1, None, front_dist)
    return applied


def wheel_display(rover, speed, turn_rate):
    """Convert the governor output into signed differential-drive targets."""
    half_delta = turn_rate * WheelGeometry().wheel_base_m / 2
    return {
        "eye": rover.eye.grid.tolist() if rover.eye is not None else None,
        "front_m": rover.front_distance,
        "source": rover.source,
        "requested_m_s": rover.requested.speed,
        "left_m_s": speed - half_delta,
        "right_m_s": speed + half_delta,
        "complete": rover.approach_complete,
    }
