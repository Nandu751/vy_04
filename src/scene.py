"""
vy_07 — Scene Manager
Owns all 3-D objects, selection state, and scene serialisation.
"""

import json
import math
import uuid
import time
from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np


# ──────────────────────────────────────────────
# Object definition
# ──────────────────────────────────────────────

@dataclass
class HoloObject:
    """A single 3-D holographic object."""
    id:           str   = field(default_factory=lambda: str(uuid.uuid4())[:8])
    shape:        str   = "cube"          # cube | sphere | cylinder | cone | plane | path
    position:     list  = field(default_factory=lambda: [0.0, 0.0, -3.0])
    rotation:     list  = field(default_factory=lambda: [0.0, 0.0, 0.0])   # euler degrees
    scale:        list  = field(default_factory=lambda: [1.0, 1.0, 1.0])
    points:       list  = field(default_factory=list)  # for path strokes
    color:        list  = field(default_factory=lambda: [0.0, 0.8, 1.0])   # RGB 0–1
    alpha:        float = 0.45
    glow:         float = 1.2
    selected:     bool  = False
    created_at:   float = field(default_factory=time.time)

    # Runtime-only (not serialised)
    hover:        bool  = False
    pulse_phase:  float = field(default_factory=lambda: float(np.random.uniform(0, math.tau)))

    # ── helpers ───────────────────────────────
    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("hover", "pulse_phase"):
            d.pop(key, None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HoloObject":
        d.pop("hover", None)
        d.pop("pulse_phase", None)
        return cls(**d)

    def bounding_radius(self) -> float:
        return max(self.scale) * 0.866   # half-diagonal of unit cube

    def screen_position(self, view_matrix, proj_matrix, vp_w, vp_h):
        """
        Project world-space centre to 2-D screen coords.
        Returns (sx, sy) in pixels, or None if behind camera.
        """
        p = np.array([*self.position, 1.0], dtype=np.float32)
        clip = proj_matrix @ view_matrix @ p
        if clip[3] <= 0:
            return None
        ndc = clip[:3] / clip[3]
        sx = (ndc[0] + 1.0) * 0.5 * vp_w
        sy = (1.0 - (ndc[1] + 1.0) * 0.5) * vp_h
        return (int(sx), int(sy))


# ──────────────────────────────────────────────
# Scene
# ──────────────────────────────────────────────

class Scene:
    """
    Container for all HoloObjects.
    Handles CRUD, selection, hover, and save/load.
    """

    def __init__(self):
        self.objects:  list[HoloObject] = []
        self.selected: Optional[HoloObject] = None
        self._hover_id: Optional[str] = None

    # ── lifecycle ─────────────────────────────

    def add(self, obj: HoloObject):
        self.objects.append(obj)

    def remove(self, obj_id: str):
        self.objects = [o for o in self.objects if o.id != obj_id]
        if self.selected and self.selected.id == obj_id:
            self.selected = None

    def clear(self):
        self.objects.clear()
        self.selected = None
        self._hover_id = None

    # ── selection ─────────────────────────────

    def select(self, obj: Optional[HoloObject]):
        for o in self.objects:
            o.selected = False
        self.selected = obj
        if obj:
            obj.selected = True

    def deselect(self):
        self.select(None)

    # ── hover ─────────────────────────────────

    def set_hover(self, obj_id: Optional[str]):
        for o in self.objects:
            o.hover = (o.id == obj_id) if obj_id else False
        self._hover_id = obj_id

    def hovered_object(self) -> Optional[HoloObject]:
        return next((o for o in self.objects if o.hover), None)

    # ── picking ───────────────────────────────

    def pick_nearest(self, cursor_ndc: tuple, max_dist: float = 0.18) -> Optional[HoloObject]:
        """
        Given cursor position in NDC space (-1..1), find the nearest object.
        Uses simple 2-D screen-space distance to object projected centre.
        `cursor_ndc` is (cx, cy) already in -1..+1 range.
        """
        cx, cy = cursor_ndc
        best, best_d = None, max_dist
        for obj in self.objects:
            # cheap 2-D projection using only x, y, ignore z
            ox = obj.position[0] * 0.25        # rough perspective divide
            oy = obj.position[1] * 0.25
            d = math.sqrt((cx - ox)**2 + (cy - oy)**2)
            if d < best_d:
                best_d = d
                best = obj
        return best

    # ── object factories ──────────────────────

    def spawn_cube(self, pos=None) -> HoloObject:
        obj = HoloObject(shape="cube",
                         position=pos or [0.0, 0.0, -3.0],
                         color=[0.0, 0.8, 1.0])
        self.add(obj)
        return obj

    def spawn_sphere(self, pos=None) -> HoloObject:
        obj = HoloObject(shape="sphere",
                         position=pos or [0.0, 0.0, -3.0],
                         color=[0.5, 0.2, 1.0])
        self.add(obj)
        return obj

    def spawn_cylinder(self, pos=None) -> HoloObject:
        obj = HoloObject(shape="cylinder",
                         position=pos or [0.0, 0.0, -3.0],
                         color=[0.0, 1.0, 0.5])
        self.add(obj)
        return obj

    def spawn_path(self, points=None, pos=None) -> HoloObject:
        obj = HoloObject(shape="path",
                         position=pos or [0.0, 0.0, -3.0],
                         color=[0.9, 0.4, 1.0],
                         points=list(points or []))
        self.add(obj)
        return obj

    def duplicate_selected(self) -> Optional[HoloObject]:
        if not self.selected:
            return None
        d = self.selected.to_dict()
        d["id"] = str(uuid.uuid4())[:8]
        d["position"] = [p + 0.5 for p in d["position"]]
        d["selected"] = False
        clone = HoloObject.from_dict(d)
        self.add(clone)
        return clone

    # ── serialisation ─────────────────────────

    def save(self, path: str):
        data = {
            "version": 1,
            "objects": [o.to_dict() for o in self.objects]
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[Scene] Saved {len(self.objects)} objects → {path}")

    def load(self, path: str):
        with open(path, "r") as f:
            data = json.load(f)
        self.clear()
        for od in data.get("objects", []):
            self.add(HoloObject.from_dict(od))
        print(f"[Scene] Loaded {len(self.objects)} objects ← {path}")

    # ── stats ─────────────────────────────────

    def stats(self) -> dict:
        return {
            "total": len(self.objects),
            "selected": self.selected.id if self.selected else None,
            "shapes": {s: sum(1 for o in self.objects if o.shape == s)
                       for s in ("cube", "sphere", "cylinder", "cone", "plane")},
        }
