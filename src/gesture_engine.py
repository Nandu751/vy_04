"""
vy_07 — Gesture Engine
Classifies hand gestures from MediaPipe landmarks in real time.
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ──────────────────────────────────────────────
# Data containers
# ──────────────────────────────────────────────

@dataclass
class HandState:
    """Snapshot of one hand at a single frame."""
    landmarks: list          # raw 21-point list from MediaPipe
    gesture: str = "none"
    pinch_strength: float = 0.0
    index_tip: tuple = (0.0, 0.0, 0.0)   # normalised (x, y, z)
    palm_center: tuple = (0.0, 0.0, 0.0)
    wrist_angle: float = 0.0              # degrees, used for rotate
    confidence: float = 1.0
    handedness: str = "Right"            # "Left" | "Right"


@dataclass
class GestureEvent:
    """Fired once per gesture transition."""
    gesture: str
    hand: str           # "Left" | "Right"
    position: tuple     # (x, y, z) normalised
    extra: dict = field(default_factory=dict)


# ──────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────

def _dist(a, b) -> float:
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)


def _finger_extended(lm, tip_id: int, pip_id: int) -> bool:
    """True when fingertip is above (lower y) its PIP joint in image space."""
    return lm[tip_id].y < lm[pip_id].y


def _thumb_extended(lm, handedness: str) -> bool:
    """Thumb uses x-axis comparison, mirrored for each hand."""
    tip, ip = lm[4], lm[3]
    if handedness == "Right":
        return tip.x < ip.x
    return tip.x > ip.x


# ──────────────────────────────────────────────
# Core classifier
# ──────────────────────────────────────────────

class GestureEngine:
    """
    Stateful gesture classifier.

    Call update(mp_results) every frame; it returns a list of HandState objects
    (one per detected hand) and fires GestureEvents into self.events.
    """

    # MediaPipe landmark indices
    _WRIST       = 0
    _THUMB_TIP   = 4
    _INDEX_MCP   = 5;  _INDEX_PIP  = 6;  _INDEX_TIP  = 8
    _MIDDLE_TIP  = 12; _MIDDLE_PIP = 10
    _RING_TIP    = 16; _RING_PIP   = 14
    _PINKY_TIP   = 20; _PINKY_PIP  = 18
    _PALM_IDS    = [0, 5, 9, 13, 17]

    # Pinch threshold in normalised units
    PINCH_CLOSE  = 0.055
    PINCH_OPEN   = 0.085

    def __init__(self):
        self._prev_gestures: dict[str, str] = {}   # hand → last gesture
        self.events: list[GestureEvent] = []        # cleared each frame

    # ── public API ────────────────────────────

    def update(self, mp_results) -> list[HandState]:
        """
        Process a single MediaPipe Hands result.
        Returns list[HandState] and fills self.events.
        """
        self.events.clear()
        states: list[HandState] = []

        if not mp_results or not mp_results.multi_hand_landmarks:
            self._prev_gestures.clear()
            return states

        for hand_lm, hand_info in zip(
            mp_results.multi_hand_landmarks,
            mp_results.multi_handedness,
        ):
            label = hand_info.classification[0].label   # "Left" / "Right"
            conf  = hand_info.classification[0].score
            lm    = hand_lm.landmark

            state          = HandState(landmarks=lm, handedness=label, confidence=conf)
            state.gesture  = self._classify(lm, label)
            state.pinch_strength = self._pinch_strength(lm)
            state.index_tip  = (lm[self._INDEX_TIP].x, lm[self._INDEX_TIP].y, lm[self._INDEX_TIP].z)
            state.palm_center = self._palm_center(lm)
            state.wrist_angle = self._wrist_roll(lm)

            # Emit transition events
            prev = self._prev_gestures.get(label, "none")
            if state.gesture != prev:
                self.events.append(GestureEvent(
                    gesture=state.gesture,
                    hand=label,
                    position=state.index_tip,
                    extra={"from": prev}
                ))
            self._prev_gestures[label] = state.gesture
            states.append(state)

        return states

    # ── private classifiers ───────────────────

    def _classify(self, lm, handedness: str) -> str:
        thumb  = _thumb_extended(lm, handedness)
        index  = _finger_extended(lm, self._INDEX_TIP,  self._INDEX_PIP)
        middle = _finger_extended(lm, self._MIDDLE_TIP, self._MIDDLE_PIP)
        ring   = _finger_extended(lm, self._RING_TIP,   self._RING_PIP)
        pinky  = _finger_extended(lm, self._PINKY_TIP,  self._PINKY_PIP)

        pinch_d = _dist(lm[self._THUMB_TIP], lm[self._INDEX_TIP])

        # ── Pinch ─────────────────────────────
        if pinch_d < self.PINCH_CLOSE and not middle and not ring and not pinky:
            return "pinch"

        # ── Point (index only) ────────────────
        if index and not middle and not ring and not pinky:
            return "point"

        # ── Open hand ─────────────────────────
        if index and middle and ring and pinky:
            return "open"

        # ── Fist ──────────────────────────────
        if not index and not middle and not ring and not pinky:
            return "fist"

        # ── Peace / two-finger ────────────────
        if index and middle and not ring and not pinky:
            return "peace"

        # ── Thumbs up ─────────────────────────
        if thumb and not index and not middle and not ring and not pinky:
            return "thumbs_up"

        return "none"

    def _pinch_strength(self, lm) -> float:
        """0.0 = wide open, 1.0 = fully pinched."""
        d = _dist(lm[self._THUMB_TIP], lm[self._INDEX_TIP])
        strength = 1.0 - (d - self.PINCH_CLOSE) / (self.PINCH_OPEN - self.PINCH_CLOSE)
        return max(0.0, min(1.0, strength))

    def _palm_center(self, lm) -> tuple:
        xs = [lm[i].x for i in self._PALM_IDS]
        ys = [lm[i].y for i in self._PALM_IDS]
        zs = [lm[i].z for i in self._PALM_IDS]
        return (sum(xs)/len(xs), sum(ys)/len(ys), sum(zs)/len(zs))

    def _wrist_roll(self, lm) -> float:
        """
        Approximate wrist roll (degrees) from index_mcp vs pinky_mcp vector.
        0° = hand flat; positive = rotated clockwise from camera's view.
        """
        ix, iy = lm[self._INDEX_MCP].x, lm[self._INDEX_MCP].y
        px, py = lm[17].x, lm[17].y           # pinky MCP
        return math.degrees(math.atan2(iy - py, ix - px))


# ──────────────────────────────────────────────
# Two-hand gesture detector
# ──────────────────────────────────────────────

class TwoHandGestureEngine:
    """
    Detects gestures that require both hands, e.g. scale (pinch spread).
    Wrap around two HandState objects.
    """

    SCALE_GESTURE_THRESHOLD = 0.02   # minimum movement to register

    def __init__(self):
        self._prev_span: Optional[float] = None

    def update(self, left: Optional[HandState], right: Optional[HandState]) -> dict:
        """Returns a dict with active two-hand gestures and their deltas."""
        result = {"scale_delta": 0.0, "active": False}
        if left is None or right is None:
            self._prev_span = None
            return result

        if left.gesture == "pinch" and right.gesture == "pinch":
            span = math.sqrt(
                (left.index_tip[0] - right.index_tip[0])**2 +
                (left.index_tip[1] - right.index_tip[1])**2
            )
            if self._prev_span is not None:
                result["scale_delta"] = span - self._prev_span
                result["active"] = abs(result["scale_delta"]) > self.SCALE_GESTURE_THRESHOLD
            self._prev_span = span
        else:
            self._prev_span = None

        return result
