import math
import numpy as np


class World:
    def __init__(self, obstacles=None, max_sensor_range=5.0):
        self.obstacles = obstacles or []
        self.max_sensor_range = max_sensor_range

    def front_obstacle(self, x, y, heading, half_angle=math.radians(55)):
        nearest = None
        nearest_distance = self.max_sensor_range

        for ox, oy, radius in self.obstacles:
            dx = ox - x
            dy = oy - y
            center_distance = math.hypot(dx, dy)
            clearance = center_distance - radius

            if center_distance <= radius:
                return {
                    "distance": 0.0,
                    "angle": 0.0,
                    "clearance": 0.0,
                }

            relative_angle = (
                math.atan2(dy, dx) - heading + math.pi
            ) % (2 * math.pi) - math.pi

            # Include the obstacle's angular size in the sensor cone.
            angular_radius = math.asin(
                min(1.0, radius / center_distance)
            )

            if abs(relative_angle) <= half_angle + angular_radius:
                if clearance < nearest_distance:
                    nearest_distance = clearance
                    nearest = {
                        "distance": max(0.0, clearance),
                        "angle": relative_angle,
                        "clearance": clearance,
                    }

        return nearest

    def front_distance(self, x, y, heading):
        obstacle = self.front_obstacle(x, y, heading)
        if obstacle is None:
            return self.max_sensor_range
        return obstacle["distance"]

    def ray_sensors(self, x, y, heading, angles_deg=None, max_range=None):
        """Cast individual directional rays and return hit distance for each ray."""
        if angles_deg is None:
            angles_deg = (75.0, 40.0, 15.0, 0.0, -15.0, -40.0, -75.0)
        limit = self.max_sensor_range if max_range is None else max_range
        readings = []

        for deg in angles_deg:
            ang = heading + math.radians(deg)
            dx = math.cos(ang)
            dy = math.sin(ang)
            best = limit

            for ox, oy, radius in self.obstacles:
                # Vector from ray origin to circle center
                fx = ox - x
                fy = oy - y
                proj = fx * dx + fy * dy
                if proj < 0.0:
                    continue
                perp_sq = fx * fx + fy * fy - proj * proj
                r_sq = radius * radius
                if perp_sq > r_sq:
                    continue
                hit = proj - math.sqrt(max(0.0, r_sq - perp_sq))
                if 0.0 <= hit < best:
                    best = hit
                elif hit < 0.0 and fx * fx + fy * fy <= r_sq:
                    best = 0.0

            readings.append({"angle_deg": deg, "distance": best})

        return readings

    def render_eye_frame(
        self,
        x: float,
        y: float,
        heading: float,
        rows: int = 8,
        cols: int = 16,
        fov_deg: float = 60.0,
    ) -> np.ndarray:
        """Synthesize a (rows, cols) compound-eye grayscale view of 2D obstacles."""
        half_fov = fov_deg / 2.0
        angles = np.linspace(half_fov, -half_fov, cols)
        rays = self.ray_sensors(x, y, heading, angles_deg=angles)

        # Subtle sky-to-ground gradient so open arena has valid baseline contrast.
        row_grad = np.linspace(0.85, 0.45, rows)[:, None]
        frame = np.repeat(row_grad, cols, axis=1)

        mid_row = (rows - 1) / 2.0
        for c, r in enumerate(rays):
            dist = r["distance"]
            if dist >= self.max_sensor_range - 1e-6:
                continue
            # Apparent vertical span grows as obstacle gets closer (drives looming).
            span = max(0.8, min(rows / 2.0, 1.4 / max(dist, 0.25)))
            darkness = max(0.05, min(0.55, dist / self.max_sensor_range))
            for row in range(rows):
                if abs(row - mid_row) <= span:
                    frame[row, c] = min(frame[row, c], darkness)

        return frame
