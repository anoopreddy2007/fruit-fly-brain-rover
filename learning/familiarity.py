"""Layer C visual reset and familiarity-based route following (Task 2.6).

Compares current ommatidial views against the topological SnapshotGraph across
small candidate heading shifts (mental-rotation / Infomax-style familiarity scan):
  1. Visual Reset: A high-confidence match blends or overwrites P1's drifted
     CPU4 / HomeVector estimate with the matched node's stored vector, gated by
     a cooldown to prevent oscillation.
  2. Route Following: Picks the angular offset maximizing visual familiarity to
     emit a bounded `route_turn_bias` back toward familiar terrain.
"""

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from navigation.cx import CentralComplex
from navigation.heading import normalize_angle
from navigation.home_vector import HomeVector
from perception.ommatidia import OmmatidiaFrame
from perception.snapshots import (
    SnapshotGraph,
    SnapshotNode,
    align_ommatidia_view,
    view_similarity,
)


@dataclass(frozen=True)
class FamiliarityConfig:
    """Configuration for visual reset and rotational familiarity scanning."""

    reset_threshold: float = 0.85     # similarity >= threshold triggers CPU4 reset
    route_threshold: float = 0.50     # minimum familiarity to emit route_turn_bias
    blend_alpha: float = 0.70         # 1.0 = hard overwrite, <1.0 = weighted blend
    cooldown_steps: int = 15          # minimum steps between consecutive resets
    scan_offsets_rad: tuple[float, ...] = (-0.35, -0.175, 0.0, 0.175, 0.35)
    turn_gain: float = 1.5            # proportional gain from offset (rad) to [-1, 1]
    infomax_weight: float = 0.20      # weight of secondary neighborhood support in scan
    reset_match_margin: float = 0.0   # minimum separation from a different snapshot
    reset_position_limit_m: float | None = None
    reset_confirmation_frames: int = 1
    return_route_confirmation_ms: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.reset_threshold <= 1.0:
            raise ValueError("reset_threshold must be in [0.0, 1.0]")
        if not 0.0 <= self.route_threshold <= 1.0:
            raise ValueError("route_threshold must be in [0.0, 1.0]")
        if not 0.0 < self.blend_alpha <= 1.0:
            raise ValueError("blend_alpha must be in (0.0, 1.0]")
        if self.cooldown_steps < 0:
            raise ValueError("cooldown_steps must be >= 0")
        if not self.scan_offsets_rad:
            raise ValueError("scan_offsets_rad must be non-empty")
        if not 0.0 <= self.reset_match_margin <= 1.0:
            raise ValueError("reset_match_margin must be in [0.0, 1.0]")
        if self.reset_position_limit_m is not None and (
            not math.isfinite(self.reset_position_limit_m) or self.reset_position_limit_m <= 0.0
        ):
            raise ValueError("reset_position_limit_m must be finite and positive")
        if self.reset_confirmation_frames < 1:
            raise ValueError("reset_confirmation_frames must be at least one")
        if self.return_route_confirmation_ms is not None and self.return_route_confirmation_ms < 1:
            raise ValueError("return_route_confirmation_ms must be positive")


@dataclass(frozen=True)
class VisualResetResult:
    """Output of visual familiarity evaluation for one step."""

    best_familiarity: float
    matched_node_id: Optional[int]
    should_reset: bool
    reset_cpu4_vector: Optional[tuple[float, float]]
    estimated_heading_offset_rad: float
    route_turn_bias: float
    reset_guard_reason: str | None = None


class VisualFamiliarityController:
    """Evaluates visual familiarity against a SnapshotGraph and triggers CPU4 resets."""

    def __init__(self, config: Optional[FamiliarityConfig] = None) -> None:
        self.config = config or FamiliarityConfig()
        self._cooldown = 0
        self._clear_confirmation()
        self._return_edges: frozenset[tuple[int, int]] = frozenset()
        self._return_nodes: frozenset[int] = frozenset()
        self._route_anchor: tuple[int, int] | None = None

    def reset(self) -> None:
        """Reset internal anti-oscillation cooldown."""
        self._cooldown = 0
        self._clear_confirmation()
        self._return_edges = frozenset()
        self._return_nodes = frozenset()
        self._route_anchor = None

    def capture_outbound_route(self, graph: SnapshotGraph) -> None:
        """Freeze the outbound edges before return observations update the graph."""
        if self.config.return_route_confirmation_ms is None:
            return
        self._return_edges = frozenset(graph.edges)
        self._return_nodes = frozenset(node_id for edge in self._return_edges for node_id in edge)
        self._route_anchor = None
        self._clear_confirmation()

    def _route_allows_reset(self, node_id: int, timestamp: int) -> bool:
        window = self.config.return_route_confirmation_ms
        if window is None:
            return True
        if node_id not in self._return_nodes:
            return False
        if self._route_anchor is not None:
            previous_node, previous_timestamp = self._route_anchor
            age = timestamp - previous_timestamp
            if age <= 0:
                return False
            if age <= window:
                if node_id == previous_node:
                    return False
                # Returning from B to A reverses the outbound edge A -> B.
                if (node_id, previous_node) in self._return_edges:
                    self._route_anchor = None
                    return True
        self._route_anchor = (node_id, timestamp)
        return False

    def _clear_confirmation(self) -> None:
        self._pending_node = None
        self._pending_timestamp = None
        self._confirmations = 0

    def _guard_reason(
        self, node: SnapshotNode, current_cpu4: tuple[float, float], timestamp: int
    ) -> str | None:
        limit = self.config.reset_position_limit_m
        if limit is not None and math.dist(node.cpu4_vector, current_cpu4) > limit:
            self._clear_confirmation()
            return "position_limit"
        if self.config.reset_confirmation_frames == 1:
            return None

        if node.node_id != self._pending_node:
            self._clear_confirmation()
            self._pending_node = node.node_id
        if self._pending_timestamp is None or timestamp > self._pending_timestamp:
            self._pending_timestamp = timestamp
            self._confirmations += 1
        if self._confirmations < self.config.reset_confirmation_frames:
            return "awaiting_confirmation"
        self._clear_confirmation()
        return None

    @staticmethod
    def _empty_result() -> VisualResetResult:
        return VisualResetResult(
            best_familiarity=0.0,
            matched_node_id=None,
            should_reset=False,
            reset_cpu4_vector=None,
            estimated_heading_offset_rad=0.0,
            route_turn_bias=0.0,
        )

    def _scan_offset_familiarity(
        self,
        grid: np.ndarray,
        graph: SnapshotGraph,
        candidate_heading_rad: float,
        node_peaks: dict[int, float],
    ) -> tuple[float, Optional[SnapshotNode], float]:
        """Compute peak and Infomax-blended familiarity at one candidate heading."""
        sims: list[float] = []
        best_node: Optional[SnapshotNode] = None
        best_sim = 0.0

        for node in graph.nodes:
            aligned, mask = align_ommatidia_view(
                grid=grid,
                source_heading_rad=candidate_heading_rad,
                target_heading_rad=node.heading_rad,
                fov_rad=graph.config.fov_rad,
            )
            sim, has_contrast = view_similarity(
                aligned,
                node.grid,
                valid_mask=mask,
                min_overlap_cols=graph.config.min_overlap_cols,
                contrast_eps=graph.config.contrast_eps,
            )
            if has_contrast:
                sims.append(sim)
                node_peaks[node.node_id] = max(sim, node_peaks.get(node.node_id, 0.0))
                if sim > best_sim:
                    best_sim = sim
                    best_node = node

        if not sims:
            return 0.0, None, 0.0

        # Blend peak match with top-3 neighborhood support for smooth route-following peaks.
        top_k = sorted(sims, reverse=True)[: min(3, len(sims))]
        neighborhood_mean = float(sum(top_k) / len(top_k))
        w = self.config.infomax_weight
        scan_score = (1.0 - w) * best_sim + w * neighborhood_mean
        return best_sim, best_node, scan_score

    def evaluate(
        self,
        ommatidia: Optional[OmmatidiaFrame],
        graph: SnapshotGraph,
        est_heading_rad: float,
        current_cpu4: tuple[float, float],
    ) -> VisualResetResult:
        """Score visual familiarity across rotational offsets and emit reset/turn outputs."""
        on_cooldown = self._cooldown > 0
        if on_cooldown:
            self._cooldown -= 1

        if ommatidia is None or graph.node_count == 0:
            self._clear_confirmation()
            return self._empty_result()

        if float(np.linalg.norm(ommatidia.grid)) < graph.config.contrast_eps:
            self._clear_confirmation()
            return self._empty_result()

        best_scan_score = -1.0
        best_offset = 0.0
        best_node_at_best_offset: Optional[SnapshotNode] = None
        best_node_sim = 0.0
        node_peaks: dict[int, float] = {}

        # Mental rotation scan across candidate offsets around estimated heading.
        for delta in self.config.scan_offsets_rad:
            cand_heading = normalize_angle(est_heading_rad + delta)
            peak_sim, peak_node, scan_score = self._scan_offset_familiarity(
                grid=ommatidia.grid,
                graph=graph,
                candidate_heading_rad=cand_heading,
                node_peaks=node_peaks,
            )
            if peak_node is not None and scan_score > best_scan_score:
                best_scan_score = scan_score
                best_offset = delta
                best_node_at_best_offset = peak_node
                best_node_sim = peak_sim

        if best_node_at_best_offset is None:
            self._clear_confirmation()
            return self._empty_result()

        runner_up = max(
            (sim for node_id, sim in node_peaks.items() if node_id != best_node_at_best_offset.node_id),
            default=0.0,
        )
        unambiguous = (
            self.config.reset_match_margin == 0.0
            or best_node_sim - runner_up >= self.config.reset_match_margin
        )

        # Route-following turn bias steers from the visually corrected heading
        # (est_heading_rad + best_offset) back toward the matched route node's heading.
        if best_node_sim >= self.config.route_threshold and unambiguous:
            corrected_heading = normalize_angle(est_heading_rad + best_offset)
            heading_err = normalize_angle(
                best_node_at_best_offset.heading_rad - corrected_heading
            )
            route_turn_bias = float(
                np.clip(self.config.turn_gain * heading_err, -1.0, 1.0)
            )
        else:
            route_turn_bias = 0.0

        should_reset = False
        reset_cpu4: Optional[tuple[float, float]] = None
        eligible = best_node_sim >= self.config.reset_threshold and unambiguous and not on_cooldown
        guard_reason = None
        if eligible:
            guard_reason = self._guard_reason(best_node_at_best_offset, current_cpu4, ommatidia.t_ms)
            if guard_reason is None and not self._route_allows_reset(
                best_node_at_best_offset.node_id, ommatidia.t_ms
            ):
                guard_reason = "awaiting_route_confirmation"
        else:
            self._clear_confirmation()
        if eligible and guard_reason is None:
            alpha = self.config.blend_alpha
            target_x, target_y = best_node_at_best_offset.cpu4_vector
            new_x = alpha * target_x + (1.0 - alpha) * float(current_cpu4[0])
            new_y = alpha * target_y + (1.0 - alpha) * float(current_cpu4[1])
            reset_cpu4 = (new_x, new_y)
            should_reset = True
            self._cooldown = self.config.cooldown_steps

        return VisualResetResult(
            best_familiarity=best_node_sim,
            matched_node_id=best_node_at_best_offset.node_id,
            should_reset=should_reset,
            reset_cpu4_vector=reset_cpu4,
            estimated_heading_offset_rad=best_offset,
            route_turn_bias=route_turn_bias,
            reset_guard_reason=guard_reason,
        )


def apply_cpu4_reset(home_vector: HomeVector, result: VisualResetResult) -> bool:
    """Apply a triggered VisualResetResult to P1's HomeVector in place."""
    if not result.should_reset or result.reset_cpu4_vector is None:
        return False
    home_vector.x, home_vector.y = result.reset_cpu4_vector
    return True


def apply_cx_visual_reset(
    cx: CentralComplex,
    result: VisualResetResult,
    *,
    apply_heading: bool = True,
) -> bool:
    """Apply a triggered VisualResetResult directly to P1's CentralComplex (EPG + CPU4)."""
    if not result.should_reset or result.reset_cpu4_vector is None:
        return False

    target_heading: Optional[float] = None
    if apply_heading and abs(result.estimated_heading_offset_rad) > 1e-9:
        cur_heading = cx.decode().decoded_heading_rad
        target_heading = normalize_angle(
            cur_heading + result.estimated_heading_offset_rad
        )

    # result.reset_cpu4_vector is already blended by FamiliarityConfig.blend_alpha,
    # so pass weight=1.0 to set CPU4 without double-attenuating.
    cx.blend_visual_reset(
        target_displacement_xy=result.reset_cpu4_vector,
        weight=1.0,
        target_heading_rad=target_heading,
    )
    return True
