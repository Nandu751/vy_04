"""
vy_07 — Interaction Controller
Maps live gesture states to scene mutations (grab, move, rotate, scale, spawn, delete).
"""

import math
import time
from typing import Optional

from gesture_engine import HandState, GestureEvent, TwoHandGestureEngine
from scene import Scene, HoloObject


class InteractionController:
    """
    Stateful bridge between GestureEngine and Scene.
    Call update() every frame after GestureEngine.update().
    """

    # ── Sensitivity knobs ─────────────────────
    MOVE_SCALE   = 4.0    # hand-delta → world-delta multiplier (X/Y)
    DEPTH_SCALE  = 2.5    # z delta multiplier
    ROTATE_GAIN  = 1.8    # wrist angle delta → rotation degrees per frame
    SCALE_GAIN   = 6.0    # two-hand span delta → scale multiplier

    # Debounce intervals (seconds)
    SPAWN_COOLDOWN  = 0.6
    DELETE_COOLDOWN = 0.4

    def __init__(self, scene: Scene):
        self.scene = scene
        self._two_hand = TwoHandGestureEngine()

        # Grab state
        self._grabbed:      Optional[HoloObject] = None
        self._grab_hand:    Optional[str]        = None
        self._prev_pos:     Optional[tuple]      = None
        self._prev_wrist:   Optional[float]      = None

        # Cooldown timers
        self._last_spawn  = 0.0
        self._last_delete = 0.0

        # Air-draw buffer
        self._drawing       = False
        self._draw_path:    list[tuple] = []

    # ── Public API ────────────────────────────

    def update(self, hand_states: list[HandState], gesture_events: list[GestureEvent]):
        """
        Process one frame.
        hand_states  – list[HandState] from GestureEngine
        gesture_events – list[GestureEvent] fired this frame
        """
        left  = next((h for h in hand_states if h.handedness == "Left"),  None)
        right = next((h for h in hand_states if h.handedness == "Right"), None)

        # Dominant hand for single-hand ops
        dominant = right or left

        # Two-hand gestures
        two = self._two_hand.update(left, right)
        if two["active"] and self._grabbed:
            self._apply_two_hand_scale(two["scale_delta"])

        # Handle transitions from events
        for ev in gesture_events:
            self._on_gesture_event(ev, hand_states)

        # Per-frame continuous actions
        if dominant and self._grabbed:
            self._update_grab(dominant)

        # Hover detection when not grabbing
        if not self._grabbed and dominant:
            self._update_hover(dominant)

    # ── Event handler ─────────────────────────

    def _on_gesture_event(self, ev: GestureEvent, hand_states: list[HandState]):
        now = time.time()
        g   = ev.gesture
        h   = ev.hand
        hs  = next((s for s in hand_states if s.handedness == h), None)

        if g == "pinch":
            self._begin_grab(hs)

        elif g in ("open", "none") and self._grab_hand == h:
            self._end_grab()

        elif g == "fist":
            # Delete selected object
            if now - self._last_delete > self.DELETE_COOLDOWN:
                if self.scene.selected:
                    self.scene.remove(self.scene.selected.id)
                    self._last_delete = now

        elif g == "peace":
            # Spawn a new cube at cursor position
            if now - self._last_spawn > self.SPAWN_COOLDOWN and hs:
                wx, wy, wz = self._tip_to_world(hs.index_tip)
                obj = self.scene.spawn_cube(pos=[wx, wy, wz])
                self.scene.select(obj)
                self._last_spawn = now

        elif g == "thumbs_up":
            # Duplicate selected object
            if now - self._last_spawn > self.SPAWN_COOLDOWN:
                clone = self.scene.duplicate_selected()
                if clone:
                    self.scene.select(clone)
                    self._last_spawn = now

    # ── Grab ──────────────────────────────────

    def _begin_grab(self, hs: Optional[HandState]):
        if hs is None:
            return
        cursor_ndc = self._tip_to_ndc(hs.index_tip)
        target = self.scene.pick_nearest(cursor_ndc)
        if target:
            self._grabbed   = target
            self._grab_hand = hs.handedness
            self._prev_pos  = hs.index_tip
            self._prev_wrist = hs.wrist_angle
            self.scene.select(target)

    def _end_grab(self):
        self._grabbed    = None
        self._grab_hand  = None
        self._prev_pos   = None
        self._prev_wrist = None

    def _update_grab(self, hs: HandState):
        if hs.handedness != self._grab_hand:
            return

        curr = hs.index_tip
        prev = self._prev_pos or curr

        dx = (prev[0] - curr[0]) * self.MOVE_SCALE
        dy = (prev[1] - curr[1]) * self.MOVE_SCALE * (-1)   # y flipped
        dz = (curr[2] - prev[2]) * self.DEPTH_SCALE

        obj = self._grabbed
        obj.position[0] += dx
        obj.position[1] += dy
        obj.position[2] += dz

        # Wrist-angle delta → Y rotation
        if self._prev_wrist is not None:
            dw = hs.wrist_angle - self._prev_wrist
            # Clamp to avoid jumps at ±180 wrap-around
            if abs(dw) < 90:
                obj.rotation[1] += dw * self.ROTATE_GAIN

        self._prev_pos   = curr
        self._prev_wrist = hs.wrist_angle

    # ── Scale (two hands) ─────────────────────

    def _apply_two_hand_scale(self, delta: float):
        if not self._grabbed:
            return
        s = 1.0 + delta * self.SCALE_GAIN
        s = max(0.1, min(s, 10.0))
        obj = self._grabbed
        obj.scale = [v * s for v in obj.scale]

    # ── Hover ─────────────────────────────────

    def _update_hover(self, hs: HandState):
        ndc = self._tip_to_ndc(hs.index_tip)
        nearest = self.scene.pick_nearest(ndc, max_dist=0.22)
        self.scene.set_hover(nearest.id if nearest else None)

    # ── Coordinate conversions ─────────────────

    def _tip_to_ndc(self, tip: tuple) -> tuple:
        """MediaPipe (0..1, 0..1) → rough NDC (-1..1, -1..1)."""
        cx = (0.5 - tip[0]) * 2.0
        cy = (tip[1] - 0.5) * (-2.0)
        return (cx, cy)

    def _tip_to_world(self, tip: tuple) -> tuple:
        """MediaPipe tip → approximate 3-D world spawn position."""
        wx = (0.5 - tip[0]) * 3.5
        wy = (0.5 - tip[1]) * 2.5
        wz = -3.0
        return (wx, wy, wz)
