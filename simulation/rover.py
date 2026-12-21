import math
import random

from learning.dopamine import DopamineModulator
from learning.familiarity import (
    FamiliarityConfig,
    VisualFamiliarityController,
    apply_cpu4_reset,
    apply_cx_visual_reset,
)
from learning.kenyon import KenyonCellLayer
from learning.mbon import MBONReadout
from navigation.cx import CentralComplex
from navigation.heading import normalize_angle
from navigation.home_vector import HomeVector
from navigation.place_graph import PlaceGraph
from navigation.steering import PFLSteering
from perception.flow import OpticFlowEstimator
from perception.looming import LoomingReflex, ReflexAdvisory
from perception.ommatidia import OmmatidiaEncoder
from perception.snapshots import SnapshotGraph
from safety.governor import MotionCommand, apply_safety


VISUAL_RESET_POSITION_LIMIT_M = 0.25
VISUAL_RESET_CONFIRMATION_FRAMES = 2
VISUAL_RESET_ROUTE_CONFIRMATION_MS = 2000


class Rover:
    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        heading: float = 0.0,
        use_ground_truth: bool = False,
        gyro_bias: float = 0.0,
        gyro_noise_std: float = 0.0,
        speed_noise_std: float = 0.0,
        seed: int = 42,
        *,
        looming_reflex_enabled: bool = False,
        visual_reset_enabled: bool = False,
        visual_reset_guard_enabled: bool = False,
        visual_reset_route_check_enabled: bool = False,
        optomotor_enabled: bool = False,
    ):
        # True pose (simulator internal state — hidden from brain when use_ground_truth=False)
        self.x = x
        self.y = y
        self.heading = heading

        # Brain's estimated state
        self.use_ground_truth = use_ground_truth
        self.est_heading = heading
        self.home_vector = HomeVector()
        self.mode = "EXPLORE"

        # Sensor noise / drift parameters
        self.gyro_bias = gyro_bias
        self.gyro_noise_std = gyro_noise_std
        self.speed_noise_std = speed_noise_std
        self._rng = random.Random(seed)

        # Obstacle avoidance state
        self.avoiding_obstacle = False
        self.homing_detour = False
        self.turn_direction = 1.0
        self.avoidance_steps = 0
        self.clear_steps = 0
        self.detour_clear_steps = 0
        self.required_detour_clear_steps = 8
        self.detour_hit_distance = float("inf")
        self.detour_leave_margin = 0.25

        self.obstacle_threshold = 0.8
        self.clearance_threshold = 1.2
        self.turn_rate = 1.5
        self.heading_tolerance = 0.12
        self.home_radius = 0.05

        self.max_avoidance_steps = 50
        self.avoidance_turn_steps = 8
        self.avoidance_forward_speed = 0.25
        self.avoidance_forward_threshold = 0.75
        self.required_clear_steps = 5

        # Exploration heading restoration
        self.exploration_heading = self._belief_heading()
        self.restore_exploration_heading = False
        self.explore_avoid_count = 0
        self.max_explore_avoid_before_reorient = 2

        # Recovery state
        self.recovering = False
        self.recovery_steps = 0
        self.max_recovery_steps = 30
        self.recovery_clearance = 1.2
        self.recovery_turn_steps = 0
        self.max_recovery_turn_steps = 24
        self.recovery_forward_steps = 0
        self.max_recovery_forward_steps = 5

        # Progress & limit-cycle tracking
        self.last_position = self._belief_position()
        self.no_progress_steps = 0
        self.progress_epsilon = 0.001

        self.best_home_distance = float("inf")
        self.homing_stagnation_steps = 0
        self.max_homing_stagnation_steps = 60
        self.locked_turn_steps = 0

        # Near-home approach settings
        self.home_approach_radius = 0.6
        self.home_approach_threshold = 0.25

        # Topological breadcrumb graph & PPL1 blockage memory
        self.place_graph = PlaceGraph()
        self.escape_mode = False
        self.escape_steps = 0

        # Directional whisker ray sensors
        self.ray_range = 2.2
        self.last_rays = []

        # Integrated Drosophila neural brain stack
        self.cx = CentralComplex(initial_heading_rad=heading)
        self.cx_output = self.cx.decode()
        self.pfl = PFLSteering()
        self.ommatidia = OmmatidiaEncoder()
        self.optic_flow = OpticFlowEstimator()
        self.optomotor_enabled = optomotor_enabled
        self.looming_reflex = LoomingReflex()
        self.looming_reflex_enabled = looming_reflex_enabled
        self._looming_advisory: ReflexAdvisory | None = None
        self.snapshot_graph = SnapshotGraph()
        self.visual_reset_enabled = visual_reset_enabled
        guarded = visual_reset_guard_enabled or visual_reset_route_check_enabled
        self.visual_familiarity = VisualFamiliarityController(
            FamiliarityConfig(
                reset_threshold=0.94, route_threshold=0.70, reset_match_margin=0.03,
                reset_position_limit_m=VISUAL_RESET_POSITION_LIMIT_M if guarded else None,
                reset_confirmation_frames=VISUAL_RESET_CONFIRMATION_FRAMES if guarded else 1,
                return_route_confirmation_ms=(
                    VISUAL_RESET_ROUTE_CONFIRMATION_MS if visual_reset_route_check_enabled else None
                ),
            )
        )
        self.kc_layer = KenyonCellLayer(cache_repeated_inputs=True)
        self.mbon = MBONReadout()
        self.dopamine = DopamineModulator()
        self.t_ms = 0
        self.brain_telemetry = {}

    def _belief_heading(self) -> float:
        return self.heading if self.use_ground_truth else self.est_heading

    def _belief_position(self) -> tuple[float, float]:
        if self.use_ground_truth:
            return (self.x, self.y)
        return (self.home_vector.x, self.home_vector.y)

    def _estimated_distance_home(self) -> float:
        if self.use_ground_truth:
            return math.hypot(self.x, self.y)
        return self.home_vector.distance_from_home()

    def return_home(self):
        if self.mode != "RETURN_HOME":
            self.visual_familiarity.capture_outbound_route(self.snapshot_graph)
        self.mode = "RETURN_HOME"
        self.restore_exploration_heading = False
        self.best_home_distance = self._estimated_distance_home()
        self.homing_stagnation_steps = 0
        self.locked_turn_steps = 0

    def _distance_at_heading(self, world, world_heading):
        obstacle = world.front_obstacle(
            self.x,
            self.y,
            world_heading,
        )
        if obstacle is None:
            return world.max_sensor_range
        return obstacle["distance"]

    def _analyze_rays(self, rays):
        """Compute forward clearance and intensity-weighted Braitenberg turn bias."""
        front_dists = [r["distance"] for r in rays if abs(r["angle_deg"]) <= 15.0]
        front_dist = min(front_dists) if front_dists else self.ray_range

        angle_weights = {15.0: 1.3, 40.0: 1.0, 75.0: 0.65}
        net_turn = 0.0
        left_clear = 0.0
        right_clear = 0.0

        for r in rays:
            deg = r["angle_deg"]
            dist = r["distance"]
            if deg > 0:
                left_clear += dist
            elif deg < 0:
                right_clear += dist

            if deg == 0.0:
                continue
            intensity = max(0.0, (self.ray_range - dist) / self.ray_range)
            weight = angle_weights.get(abs(deg), 0.8)
            # Obstacle on right (deg < 0) pushes left (+); on left (deg > 0) pushes right (-).
            net_turn += (-1.0 if deg > 0 else 1.0) * intensity * weight

        net_turn = max(-self.turn_rate, min(self.turn_rate, net_turn * 1.1))
        return front_dist, net_turn, left_clear, right_clear

    def _choose_turn_direction(self, world):
        if self.locked_turn_steps > 0:
            return self.turn_direction

        left_heading = normalize_angle(self.heading + math.radians(45))
        right_heading = normalize_angle(self.heading - math.radians(45))

        left_clearance = self._distance_at_heading(world, left_heading)
        right_clearance = self._distance_at_heading(world, right_heading)

        if left_clearance > right_clearance:
            return 1.0
        if right_clearance > left_clearance:
            return -1.0
        return self.turn_direction

    def _home_heading(self) -> float:
        if self.use_ground_truth:
            return math.atan2(-self.y, -self.x)
        return self.home_vector.direction_home()

    def _home_sensor_heading(self) -> float:
        if self.use_ground_truth:
            return self._home_heading()
        relative_home_angle = normalize_angle(
            self._home_heading() - self.est_heading
        )
        return normalize_angle(self.heading + relative_home_angle)

    def _clear_toward_home(self, world):
        distance = self._distance_at_heading(world, self._home_sensor_heading())
        return distance >= self.home_approach_threshold

    def _home_route_clear(self, world):
        distance = self._distance_at_heading(world, self._home_sensor_heading())
        return distance >= self.clearance_threshold

    def _integrate(self, command, dt):
        self.heading = normalize_angle(self.heading + command.turn_rate * dt)
        self.x += command.speed * math.cos(self.heading) * dt
        self.y += command.speed * math.sin(self.heading) * dt

        measured_turn_rate = (
            command.turn_rate
            + self.gyro_bias
            + (
                self._rng.gauss(0.0, self.gyro_noise_std)
                if self.gyro_noise_std > 0.0
                else 0.0
            )
        )
        measured_speed = max(
            0.0,
            command.speed
            + (
                self._rng.gauss(0.0, self.speed_noise_std)
                if self.speed_noise_std > 0.0
                else 0.0
            ),
        )

        self.est_heading = normalize_angle(
            self.est_heading + measured_turn_rate * dt
        )
        self.home_vector.update(self.est_heading, measured_speed, dt)
        self.cx_output = self.cx.update(measured_turn_rate, measured_speed, dt)
        self.t_ms += int(round(dt * 1000.0))

    def _update_progress(self):
        current_position = self._belief_position()
        movement = math.hypot(
            current_position[0] - self.last_position[0],
            current_position[1] - self.last_position[1],
        )

        if movement < self.progress_epsilon:
            self.no_progress_steps += 1
        else:
            self.no_progress_steps = 0

        self.last_position = current_position
        self.place_graph.update(current_position[0], current_position[1])

        if self.locked_turn_steps > 0:
            self.locked_turn_steps -= 1

        if self.mode == "RETURN_HOME":
            dist_home = self._estimated_distance_home()
            if dist_home < self.best_home_distance - 0.02:
                self.best_home_distance = dist_home
                self.homing_stagnation_steps = 0
            else:
                self.homing_stagnation_steps += 1

    def _execute(self, command, dt, obstacle, front_dist=None):
        safe_cmd = apply_safety(
            command, front_dist, threshold=0.35, looming_advisory=self._looming_advisory
        )
        self._integrate(safe_cmd, dt)
        self._update_progress()
        return obstacle, safe_cmd

    def _start_recovery(self, world):
        self.avoiding_obstacle = False
        self.avoidance_steps = 0
        self.clear_steps = 0

        self.recovering = True
        self.recovery_steps = 0
        self.recovery_turn_steps = 0
        self.recovery_forward_steps = 0

        self.turn_direction = self._choose_turn_direction(world)

    def _finish_recovery(self):
        self.recovering = False
        self.recovery_steps = 0
        self.recovery_turn_steps = 0
        self.recovery_forward_steps = 0

        self.avoiding_obstacle = False
        self.avoidance_steps = 0
        self.clear_steps = 0

    def _stop_at_home(self):
        self._finish_recovery()
        self.homing_detour = False
        self.escape_mode = False
        return None, MotionCommand(0.0, 0.0)

    def _observe_looming(self, world):
        eye_frame = world.render_eye_frame(self.x, self.y, self.heading)
        omm_frame = self.ommatidia.encode(eye_frame, t_ms=self.t_ms)
        # Frame timestamps account for elapsed time across dropped frames.
        flow_est = self.optic_flow.update(omm_frame)
        looming_adv = self.looming_reflex.step(flow_est, omm_frame)
        self._looming_advisory = looming_adv if self.looming_reflex_enabled else None
        return omm_frame, flow_est, looming_adv

    def step(self, world, dt=0.1):
        if dt <= 0:
            raise ValueError("dt must be positive")

        self._looming_advisory = None
        belief_heading = self._belief_heading()
        distance_home = self._estimated_distance_home()

        # Stop after reaching home
        if self.mode == "RETURN_HOME" and distance_home <= self.home_radius:
            self.brain_telemetry["visual_reset_applied"] = False
            return self._stop_at_home()

        obstacle = world.front_obstacle(self.x, self.y, self.heading)
        rays = world.ray_sensors(self.x, self.y, self.heading, max_range=self.ray_range)
        self.last_rays = rays
        front_dist, ray_turn, left_clear, right_clear = self._analyze_rays(rays)
        obstacle_distance = front_dist

        # Run full neural perception + learning pipeline on compound-eye view
        omm_frame, flow_est, looming_adv = self._observe_looming(world)

        visual_reset_applied = False
        visual_reset_event = None
        visual_reset_guard_reason = None
        familiarity_turn = 0.0
        if self.visual_reset_enabled and not self.use_ground_truth:
            # Compare against memory before this observation can create a node.
            familiarity = self.visual_familiarity.evaluate(
                omm_frame, self.snapshot_graph, belief_heading, self.cx_output.displacement_xy
            )
            familiarity_turn = familiarity.route_turn_bias
            visual_reset_guard_reason = familiarity.reset_guard_reason
            visual_reset_applied = apply_cx_visual_reset(self.cx, familiarity, apply_heading=False)
            if visual_reset_applied:
                distance_before_reset = self._estimated_distance_home()
                position_before_reset = self._belief_position()
                self.cx_output = self.cx.decode()
                apply_cpu4_reset(self.home_vector, familiarity)
                self.last_position = self._belief_position()
                distance_home = self._estimated_distance_home()
                visual_reset_event = {
                    "snapshot_id": familiarity.matched_node_id,
                    "similarity": familiarity.best_familiarity,
                    "before_m": distance_before_reset,
                    "after_m": distance_home,
                    "position_before": position_before_reset,
                    "position_after": self.last_position,
                }

        snap_match = self.snapshot_graph.step(
            omm_frame, belief_heading, self.cx_output.displacement_xy
        )
        mb_bias, kc_state = self.mbon.evaluate(omm_frame, self.kc_layer)
        mb_log = self.dopamine.step(
            kc_state,
            self.mbon,
            mb_bias,
            arrived_home=(self.mode == "RETURN_HOME" and distance_home <= self.home_radius),
            bumper=(front_dist < 0.45),
            stalled=(self.no_progress_steps >= 10),
            t_ms=self.t_ms,
        )
        desired_pfl_heading = (
            self._home_heading() if self.mode == "RETURN_HOME" else belief_heading
        )
        pfl_cmd = self.pfl.compute(
            desired_pfl_heading,
            self.cx_output.decoded_heading_rad,
            distance_to_target_m=(distance_home if self.mode == "RETURN_HOME" else None),
        )
        self.brain_telemetry = {
            "epg_bump": [round(float(v), 3) for v in self.cx_output.epg_bump],
            "cpu4_memory": [round(float(v), 3) for v in self.cx_output.cpu4_memory],
            "cx_heading_deg": round(math.degrees(self.cx_output.decoded_heading_rad), 1),
            "cx_home_dist": round(self.cx_output.home_distance_m, 3),
            "pfl_left": round(pfl_cmd.left, 3),
            "pfl_right": round(pfl_cmd.right, 3),
            "kc_active": mb_log.kc_active_count,
            "mbon_valence": round(mb_log.net_valence, 3),
            "mbon_turn_bias": round(mb_log.turn_bias, 3),
            "pam": round(mb_log.pam, 2),
            "ppl1": round(mb_log.ppl1, 2),
            "flow_yaw": round(flow_est.yaw_rate_rad_s, 3),
            "looming_triggered": looming_adv.triggered,
            "looming_conf": round(looming_adv.confidence, 3),
            "snapshot_nodes": self.snapshot_graph.node_count,
            "snapshot_sim": round(snap_match.similarity, 3),
            "visual_reset_applied": visual_reset_applied,
        }
        if visual_reset_event is not None:
            self.brain_telemetry["visual_reset_event"] = visual_reset_event
        if visual_reset_guard_reason is not None:
            self.brain_telemetry["visual_reset_guard_reason"] = visual_reset_guard_reason
        if self.mode == "RETURN_HOME" and distance_home <= self.home_radius:
            return self._stop_at_home()

        # --------------------------------------------------
        # Break out of homing limit cycles (Task 1.7 fix).
        # Flip preferred bypass side and hold it long enough to clear wide clusters.
        # --------------------------------------------------
        if (
            self.mode == "RETURN_HOME"
            and not self.recovering
            and self.homing_stagnation_steps >= self.max_homing_stagnation_steps
        ):
            bx, by = self._belief_position()
            self.place_graph.mark_blocked(
                bx + 0.65 * math.cos(belief_heading),
                by + 0.65 * math.sin(belief_heading),
            )
            self.homing_stagnation_steps = 0
            self.turn_direction = -self.turn_direction
            self.locked_turn_steps = 60
            self.homing_detour = True
            self.detour_clear_steps = 0
            self.detour_hit_distance = distance_home
            self.escape_mode = True
            self.escape_steps = 0
            self.avoiding_obstacle = True
            self.avoidance_steps = 0
            self.clear_steps = 0

        # --------------------------------------------------
        # Recovery state machine.
        # --------------------------------------------------
        if self.recovering:
            self.recovery_steps += 1

            if obstacle_distance >= self.recovery_clearance:
                self.recovery_forward_steps += 1
                command = MotionCommand(self.avoidance_forward_speed, 0.0)

                if self.recovery_forward_steps >= self.max_recovery_forward_steps:
                    self._finish_recovery()

                return self._execute(command, dt, obstacle)

            self.recovery_forward_steps = 0
            self.recovery_turn_steps += 1

            if self.recovery_turn_steps >= self.max_recovery_turn_steps:
                self.turn_direction = self._choose_turn_direction(world)
                self.recovery_turn_steps = 0

            command = MotionCommand(0.0, self.turn_direction * self.turn_rate)
            return self._execute(command, dt, obstacle)

        # --------------------------------------------------
        # Near-home direct approach.
        # --------------------------------------------------
        near_home = (
            self.mode == "RETURN_HOME"
            and distance_home <= self.home_approach_radius
        )

        if (
            near_home
            and self._clear_toward_home(world)
            and not self.homing_detour
        ):
            self.avoiding_obstacle = False
            self.avoidance_steps = 0
            self.clear_steps = 0

            target_heading = self._home_heading()
            heading_error = normalize_angle(target_heading - belief_heading)

            if abs(heading_error) > self.heading_tolerance:
                command = MotionCommand(
                    0.0, math.copysign(self.turn_rate, heading_error)
                )
            else:
                command = MotionCommand(0.35, 0.0)

            return self._execute(command, dt, obstacle)

        # --------------------------------------------------
        # Start obstacle avoidance.
        # --------------------------------------------------
        if (
            not self.avoiding_obstacle
            and obstacle_distance < self.obstacle_threshold
        ):
            self.avoiding_obstacle = True
            self.avoidance_steps = 0
            self.clear_steps = 0

            if self.mode == "EXPLORE":
                # Keep the new clear heading after veering around an obstacle instead of snapping back into it.
                self.restore_exploration_heading = False

            if self.mode == "RETURN_HOME":
                home_err = abs(normalize_angle(self._home_heading() - belief_heading))
                if home_err < math.radians(70):
                    bx, by = self._belief_position()
                    self.place_graph.mark_blocked(
                        bx + 0.65 * math.cos(belief_heading),
                        by + 0.65 * math.sin(belief_heading),
                    )
                    if self.place_graph.shortest_path_to_home(bx, by) is None:
                        self.escape_mode = True
                        self.escape_steps = 0
                if not self.homing_detour:
                    self.detour_hit_distance = distance_home
                self.homing_detour = True
                self.detour_clear_steps = 0

            self.turn_direction = self._choose_turn_direction(world)

        # --------------------------------------------------
        # Active obstacle avoidance with clearance hysteresis.
        # --------------------------------------------------
        if self.avoiding_obstacle:
            self.avoidance_steps += 1

            if self.avoidance_steps >= self.max_avoidance_steps:
                self._start_recovery(world)
                command = MotionCommand(0.0, self.turn_direction * self.turn_rate)
                return self._execute(command, dt, obstacle)

            if obstacle_distance >= self.clearance_threshold:
                self.clear_steps += 1
                command = MotionCommand(self.avoidance_forward_speed, 0.0)

                if self.clear_steps >= self.required_clear_steps:
                    self.avoiding_obstacle = False
                    self.avoidance_steps = 0
                    self.clear_steps = 0

                return self._execute(command, dt, obstacle)

            self.clear_steps = 0

            if self.locked_turn_steps <= 0:
                if abs(ray_turn) > 0.08:
                    self.turn_direction = math.copysign(1.0, ray_turn)
                elif left_clear != right_clear:
                    self.turn_direction = 1.0 if left_clear > right_clear else -1.0

            closeness = max(
                0.0,
                min(
                    1.0,
                    (self.clearance_threshold - obstacle_distance)
                    / max(self.clearance_threshold, 1e-6),
                ),
            )
            turn_mag = max(0.5, min(self.turn_rate, abs(ray_turn) + 0.6 * closeness))

            center_ray = next((r["distance"] for r in rays if r["angle_deg"] == 0.0), front_dist)
            if obstacle_distance < 0.45 or (
                center_ray < self.avoidance_forward_threshold
                and abs(ray_turn) < 0.25
            ):
                command = MotionCommand(0.0, self.turn_direction * self.turn_rate)
            elif obstacle_distance < self.avoidance_forward_threshold:
                command = MotionCommand(
                    self.avoidance_forward_speed,
                    self.turn_direction * turn_mag,
                )
            else:
                command = MotionCommand(
                    0.5,
                    ray_turn if abs(ray_turn) > 0.05 else 0.0,
                )

            return self._execute(command, dt, obstacle)

        # --------------------------------------------------
        # Persistent homing detour with clearance hysteresis.
        # --------------------------------------------------
        if self.homing_detour and self.mode == "RETURN_HOME":
            leave_margin = min(self.detour_leave_margin, 0.3 * self.detour_hit_distance)
            made_progress = (
                distance_home < self.detour_hit_distance - leave_margin
                or obstacle_distance >= self.ray_range - 0.1
            )
            if self._home_route_clear(world) and made_progress:
                self.detour_clear_steps += 1
            else:
                self.detour_clear_steps = 0

            if self.detour_clear_steps >= self.required_detour_clear_steps:
                self.homing_detour = False
                self.detour_clear_steps = 0
            else:
                detour_speed = (
                    0.55
                    if obstacle_distance >= self.clearance_threshold
                    else self.avoidance_forward_speed
                )
                if obstacle_distance >= self.avoidance_forward_threshold:
                    command = MotionCommand(detour_speed, 0.0)
                else:
                    command = MotionCommand(0.0, self.turn_direction * self.turn_rate)

                return self._execute(command, dt, obstacle)

        # --------------------------------------------------
        # Committed corridor escape when direct Home route is penalized.
        # --------------------------------------------------
        if self.escape_mode and self.mode == "RETURN_HOME":
            self.escape_steps += 1
            bx, by = self._belief_position()
            home_penalized = self.place_graph.is_direction_penalized(
                bx, by, self._home_heading()
            )
            near_penalty = any(
                math.hypot(bx - px, by - py) < 1.3
                for px, py in self.place_graph.penalties
            )
            heading_toward_home = (
                abs(normalize_angle(self._home_heading() - belief_heading))
                < math.radians(75)
            )
            all_rays_clear = all(r["distance"] >= self.ray_range - 0.1 for r in rays)
            if (
                not near_penalty
                and not home_penalized
                and self.escape_steps >= 15
                and (self._home_route_clear(world) or heading_toward_home or all_rays_clear)
            ):
                self.escape_mode = False
                self.homing_detour = False
            else:
                return self._execute(MotionCommand(0.75, ray_turn), dt, obstacle)

        # --------------------------------------------------
        # Normal navigation.
        # --------------------------------------------------
        if self.mode == "RETURN_HOME":
            bx, by = self._belief_position()
            target_heading = self._home_heading()
            if self.place_graph.penalties:
                graph_path = self.place_graph.shortest_path_to_home(bx, by)
                if graph_path:
                    wx, wy = graph_path[0]
                    if math.hypot(wx - bx, wy - by) > 0.25:
                        target_heading = math.atan2(wy - by, wx - bx)
                elif self.place_graph.is_direction_penalized(bx, by, target_heading):
                    self.escape_mode = True
                    self.escape_steps = 0
                    return self._execute(MotionCommand(0.65, 0.0), dt, obstacle)
            heading_error = normalize_angle(target_heading - belief_heading)

            if abs(heading_error) > self.heading_tolerance:
                desired_turn = math.copysign(self.turn_rate, heading_error)
                command = MotionCommand(0.0, desired_turn)
            else:
                command = MotionCommand(0.7, ray_turn)
        else:
            explore_turn = ray_turn + 0.15 * familiarity_turn
            if mb_bias.confidence > 0.01:
                explore_turn += 0.15 * mb_bias.turn_bias
            if self.optomotor_enabled and flow_est.valid:
                explore_turn += 0.35 * self.turn_rate * flow_est.optomotor_yaw_cmd
            command = MotionCommand(1.0, max(-self.turn_rate, min(self.turn_rate, explore_turn)))

        return self._execute(command, dt, obstacle, front_dist=front_dist)
