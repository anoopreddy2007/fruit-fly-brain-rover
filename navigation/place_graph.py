"""Topological breadcrumb graph with PPL1-style blockage penalties."""

import heapq
import math
from typing import Dict, List, Optional, Tuple


class PlaceGraph:
    """Lightweight insect-inspired spatial graph built from estimated poses."""

    def __init__(
        self,
        node_spacing: float = 0.55,
        connect_radius: float = 0.95,
        penalty_radius: float = 0.9,
    ):
        self.node_spacing = node_spacing
        self.connect_radius = connect_radius
        self.penalty_radius = penalty_radius

        self.nodes: List[Tuple[float, float]] = [(0.0, 0.0)]
        self.edges: Dict[int, List[Tuple[int, float]]] = {0: []}
        self.penalties: List[Tuple[float, float]] = []
        self.edge_penalties: Dict[Tuple[int, int], float] = {}
        self.last_node_id: int = 0

    def update(self, x: float, y: float) -> int:
        """Record a new node if far enough from existing nodes and link neighbors."""
        nearest_id = 0
        nearest_dist = float("inf")
        for idx, (nx, ny) in enumerate(self.nodes):
            d = math.hypot(x - nx, y - ny)
            if d < nearest_dist:
                nearest_dist = d
                nearest_id = idx

        if nearest_dist < self.node_spacing:
            if nearest_id != self.last_node_id:
                self._add_edge(self.last_node_id, nearest_id)
                self.last_node_id = nearest_id
            return nearest_id

        new_id = len(self.nodes)
        self.nodes.append((x, y))
        self.edges[new_id] = []

        self._add_edge(self.last_node_id, new_id)
        for idx, (nx, ny) in enumerate(self.nodes[:-1]):
            if math.hypot(x - nx, y - ny) <= self.connect_radius:
                self._add_edge(idx, new_id)

        self.last_node_id = new_id
        return new_id

    def _add_edge(self, a: int, b: int) -> None:
        if a == b:
            return
        ax, ay = self.nodes[a]
        bx, by = self.nodes[b]
        dist = math.hypot(bx - ax, by - ay)
        if all(nbr != b for nbr, _ in self.edges[a]):
            self.edges[a].append((b, dist))
        if all(nbr != a for nbr, _ in self.edges[b]):
            self.edges[b].append((a, dist))

    def mark_blocked(self, bx: float, by: float) -> None:
        """Record a PPL1 aversive/blocked marker and penalize nearby graph edges."""
        for px, py in self.penalties:
            if math.hypot(bx - px, by - py) < 0.45:
                return
        self.penalties.append((bx, by))

        for a, neighbors in self.edges.items():
            ax, ay = self.nodes[a]
            for b, _ in neighbors:
                bx_n, by_n = self.nodes[b]
                mx, my = 0.5 * (ax + bx_n), 0.5 * (ay + by_n)
                if (
                    math.hypot(mx - bx, my - by) <= self.penalty_radius
                    or math.hypot(ax - bx, ay - by) <= 0.65
                    or math.hypot(bx_n - bx, by_n - by) <= 0.65
                ):
                    key = (min(a, b), max(a, b))
                    self.edge_penalties[key] = self.edge_penalties.get(key, 0.0) + 50.0

    def is_direction_penalized(
        self, x: float, y: float, heading: float, lookahead: float = 0.9
    ) -> bool:
        """Return True if moving along heading leads toward a penalized marker."""
        tx = x + lookahead * math.cos(heading)
        ty = y + lookahead * math.sin(heading)
        for px, py in self.penalties:
            if math.hypot(tx - px, ty - py) <= self.penalty_radius:
                return True
        return False

    def shortest_path_to_home(self, x: float, y: float) -> Optional[List[Tuple[float, float]]]:
        """Find lowest-cost path from current position to Home (node 0), avoiding penalties."""
        if not self.nodes:
            return None

        start_id = min(
            range(len(self.nodes)),
            key=lambda i: math.hypot(x - self.nodes[i][0], y - self.nodes[i][1]),
        )
        if start_id == 0:
            return [(0.0, 0.0)]

        dist: Dict[int, float] = {start_id: 0.0}
        prev: Dict[int, int] = {}
        pq: List[Tuple[float, int]] = [(0.0, start_id)]

        while pq:
            cost, u = heapq.heappop(pq)
            if cost > dist.get(u, float("inf")):
                continue
            if u == 0:
                break
            for v, edge_len in self.edges.get(u, []):
                key = (min(u, v), max(u, v))
                penalty = self.edge_penalties.get(key, 0.0)
                if penalty > 0.0:
                    continue
                new_cost = cost + edge_len
                if new_cost < dist.get(v, float("inf")):
                    dist[v] = new_cost
                    prev[v] = u
                    heapq.heappush(pq, (new_cost, v))

        if 0 not in dist:
            return None

        path_ids = []
        cur = 0
        while cur != start_id:
            path_ids.append(cur)
            cur = prev[cur]
        path_ids.reverse()
        return [self.nodes[i] for i in path_ids]
