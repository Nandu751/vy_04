"""
vy_07 — Air Drawing
Records 3D paths from hand gestures and converts them to objects.
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DrawStroke:
    """A recorded 3-D stroke."""
    points: list = field(default_factory=list)   # list of (x, y, z) world coords
    active: bool = True

    def add_point(self, pt: tuple, min_dist: float = 0.02):
        """Append pt only if it's farther than min_dist from the last point."""
        if not self.points:
            self.points.append(pt)
            return
        last = self.points[-1]
        d = math.sqrt(sum((a - b)**2 for a, b in zip(pt, last)))
        if d >= min_dist:
            self.points.append(pt)

    def length(self) -> float:
        total = 0.0
        for i in range(1, len(self.points)):
            a, b = self.points[i - 1], self.points[i]
            total += math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))
        return total

    def bounding_box(self):
        if not self.points:
            return (0, 0, 0), (0, 0, 0)
        arr = np.array(self.points)
        return tuple(arr.min(axis=0)), tuple(arr.max(axis=0))

    def centroid(self) -> tuple:
        if not self.points:
            return (0.0, 0.0, 0.0)
        arr = np.array(self.points)
        return tuple(arr.mean(axis=0))

    def close(self):
        self.active = False


class AirDrawManager:
    """
    Tracks whether the user is currently drawing and manages strokes.

    Usage:
        Every frame, call update(is_drawing, world_pt).
        Finished strokes are in self.completed_strokes.
    """

    MIN_POINTS = 5        # minimum points to keep a stroke
    MAX_POINTS = 512      # cap to avoid memory blowup

    def __init__(self):
        self.current_stroke:    Optional[DrawStroke] = None
        self.completed_strokes: list[DrawStroke]     = []

    @property
    def is_drawing(self) -> bool:
        return self.current_stroke is not None and self.current_stroke.active

    def update(self, drawing: bool, world_pt: Optional[tuple]):
        if drawing and world_pt:
            if self.current_stroke is None:
                self.current_stroke = DrawStroke()
            if len(self.current_stroke.points) < self.MAX_POINTS:
                self.current_stroke.add_point(world_pt)
        elif self.current_stroke and self.current_stroke.active:
            self._finish_stroke()

    def _finish_stroke(self):
        stroke = self.current_stroke
        stroke.close()
        if len(stroke.points) >= self.MIN_POINTS:
            self.completed_strokes.append(stroke)
            print(f"[AirDraw] Stroke recorded: {len(stroke.points)} pts, "
                  f"len={stroke.length():.2f}")
        self.current_stroke = None

    def clear(self):
        self.completed_strokes.clear()
        self.current_stroke = None

    # ── Stroke → shape classification ─────────

    def classify_stroke(self, stroke: DrawStroke) -> str:
        """
        Heuristic classifier for simple shapes.
        Returns one of: circle, line, curve, unknown
        """
        if len(stroke.points) < self.MIN_POINTS:
            return "unknown"

        pts = np.array(stroke.points)
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        span = mx - mn
        xy_span = span[:2]
        xy_ratio = (min(xy_span) / max(xy_span + 1e-9))

        # Start-end distance vs total length
        start, end = pts[0], pts[-1]
        close_dist = np.linalg.norm(start - end)
        total_len  = stroke.length()

        if total_len > 0.01 and close_dist / total_len < 0.25 and xy_ratio > 0.55:
            return "circle"
        if xy_ratio < 0.15:
            return "line"
        return "curve"

    # ── GL drawing data ────────────────────────

    def stroke_gl_verts(self, stroke: DrawStroke) -> list:
        """Return flat list of (x, y, z) for GL_LINE_STRIP."""
        return stroke.points[:]

    def all_verts_for_drawing(self):
        """Yield (stroke_obj, [verts]) for each completed stroke + active."""
        for s in self.completed_strokes:
            yield s, s.points
        if self.current_stroke and self.current_stroke.points:
            yield self.current_stroke, self.current_stroke.points
