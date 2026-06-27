"""
vy_07 — Main Application
Entry point. Owns the window, webcam, and main loop.

Run:
    python src/main.py
"""

import sys
import os
import time
import math
import argparse
import numpy as np

# ── Adjust import path ────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

# ── Optional dependency check ─────────────────
try:
    import cv2
except ImportError:
    sys.exit("[vy_07] ERROR: opencv-python not found. pip install opencv-python")

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _MP_TASKS = True
except Exception:
    _MP_TASKS = False
    mp = None

if mp is not None:
    try:
        _ = mp.solutions.hands
    except Exception:
        mp = None

try:
    import pygame
    from pygame.locals import *
    from OpenGL.GL import *
except ImportError:
    sys.exit("[vy_07] ERROR: pygame / PyOpenGL not found. pip install -r requirements.txt")

from scene import Scene
from gesture_engine import GestureEngine, TwoHandGestureEngine
from renderer import HoloRenderer
from interaction import InteractionController
from air_draw import AirDrawManager


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

DEFAULT_W = 1280
DEFAULT_H = 720
TARGET_FPS = 60
SAVE_PATH  = "saves/workspace.json"

GESTURE_COLOR_MAP = {
    "pinch":     (0, 255, 180),
    "open":      (0, 200, 255),
    "fist":      (255,  80,  80),
    "point":     (255, 220,   0),
    "peace":     (180, 255, 100),
    "thumbs_up": (255, 180,   0),
    "none":      (120, 120, 120),
}

# ──────────────────────────────────────────────
# MediaPipe wrapper
# ──────────────────────────────────────────────

class HandTracker:
    """Wraps MediaPipe Hands when available, otherwise provides a graceful fallback."""

    def __init__(self, max_hands=2, min_detection_conf=0.7, min_tracking_conf=0.5):
        self.available = mp is not None
        if self.available:
            self.mp_hands = mp.solutions.hands
            self.mp_draw  = mp.solutions.drawing_utils
            self.mp_style = mp.solutions.drawing_styles
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=min_detection_conf,
                min_tracking_confidence=min_tracking_conf,
            )
        else:
            self.hands = None

    def process(self, frame_bgr: np.ndarray):
        """Returns (annotated_rgb, mp_results)."""
        if not self.available or self.hands is None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            return rgb, None

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True

        annotated = rgb.copy()
        if results and getattr(results, 'multi_hand_landmarks', None):
            for hand_lm in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    annotated,
                    hand_lm,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_style.get_default_hand_landmarks_style(),
                    self.mp_style.get_default_hand_connections_style(),
                )
        return annotated, results

    def close(self):
        if self.hands is not None:
            self.hands.close()


# ──────────────────────────────────────────────
# Application
# ──────────────────────────────────────────────

class VY07App:
    def __init__(self, width=DEFAULT_W, height=DEFAULT_H, cam_index=0):
        self.W, self.H = width, height
        self.cam_index = cam_index
        self.running   = False

        # Core subsystems
        self.scene      = Scene()
        self.tracker    = HandTracker()
        self.gesture_engine = GestureEngine()
        self.renderer   = HoloRenderer(width, height)
        self.controller = InteractionController(self.scene)
        self.air_draw   = AirDrawManager()
        self._camera_ready = False
        self._demo_mode = False
        self._tracker_available = self.tracker.available

        # FPS tracking
        self._fps_samples: list[float] = []
        self._last_frame  = time.time()

    # ── Lifecycle ─────────────────────────────

    def init(self):
        pygame.init()
        pygame.display.set_caption("vy_07 · HoloSpace")

        flags = DOUBLEBUF | OPENGL
        self._display = pygame.display.set_mode((self.W, self.H), flags)

        self.renderer.init()
        self._init_webcam()
        self._seed_scene()
        self.running = True
        print("[vy_07] Initialised. Window ready.")

    def _init_webcam(self):
        self.cap = cv2.VideoCapture(self.cam_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.H)
        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        if not self.cap.isOpened():
            self._demo_mode = True
            print(f"[vy_07] Camera {self.cam_index} unavailable; running demo mode.")
            return
        self._camera_ready = True
        self._tracker_available = self.tracker.available
        if not self._tracker_available:
            self._demo_mode = True
            print("[vy_07] Hand tracking unavailable; running demo mode.")
        else:
            print(f"[vy_07] Camera {self.cam_index} opened.")

    def _seed_scene(self):
        """Populate the workspace with a few starter objects."""
        self.scene.spawn_cube([-1.2,  0.0, -3.5])
        self.scene.spawn_cube([ 0.0,  0.0, -3.0])
        self.scene.spawn_cube([ 1.2,  0.0, -3.5])
        self.scene.spawn_sphere([0.0,  1.0, -4.0])
        print(f"[vy_07] Scene seeded with {len(self.scene.objects)} objects.")

    def run(self):
        clock = pygame.time.Clock()
        while self.running:
            dt = self._tick_fps()
            self._handle_events()
            self._process_frame()
            clock.tick(TARGET_FPS)

    def quit(self):
        self.running = False
        try:
            self.tracker.close()
        except Exception:
            pass
        if getattr(self, "cap", None) is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        pygame.quit()
        print("[vy_07] Shutdown clean.")

    # ── Main loop ─────────────────────────────

    def _tick_fps(self) -> float:
        now = time.time()
        dt  = now - self._last_frame
        self._last_frame = now
        self._fps_samples.append(dt)
        if len(self._fps_samples) > 30:
            self._fps_samples.pop(0)
        return dt

    @property
    def fps(self) -> float:
        if not self._fps_samples:
            return 0.0
        avg = sum(self._fps_samples) / len(self._fps_samples)
        return 1.0 / avg if avg > 0 else 0.0

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == QUIT:
                self.quit()
            elif event.type == KEYDOWN:
                self._on_key(event.key)

    def _on_key(self, key):
        if key == K_ESCAPE or key == K_q:
            self.quit()
        elif key == K_s:
            os.makedirs("saves", exist_ok=True)
            self.scene.save(SAVE_PATH)
            print(f"[vy_07] Scene saved → {SAVE_PATH}")
        elif key == K_l:
            try:
                self.scene.load(SAVE_PATH)
                print(f"[vy_07] Scene loaded ← {SAVE_PATH}")
            except FileNotFoundError:
                print("[vy_07] No save file found.")
        elif key == K_c:
            self.scene.clear()
            print("[vy_07] Scene cleared.")
        elif key == K_1:
            self.scene.spawn_cube()
        elif key == K_2:
            self.scene.spawn_sphere()
        elif key == K_3:
            self.scene.spawn_cylinder()
        elif key == K_DELETE or key == K_x:
            if self.scene.selected:
                self.scene.remove(self.scene.selected.id)
        elif key == K_d:
            self.scene.duplicate_selected()
        elif key in (K_PLUS, K_EQUALS):
            self.renderer.set_zoom(self.renderer.zoom + 0.08)
        elif key == K_MINUS:
            self.renderer.set_zoom(self.renderer.zoom - 0.08)

    def _process_frame(self):
        hand_states = []
        frame_rgb = None

        if self._camera_ready and self.cap is not None and self._tracker_available:
            ret, frame_bgr = self.cap.read()
            if not ret:
                return
            frame_bgr = cv2.flip(frame_bgr, 1)
            frame_rgb, mp_results = self.tracker.process(frame_bgr)
            fh, fw = frame_rgb.shape[:2]
            if fw != self.W or fh != self.H:
                frame_rgb = cv2.resize(frame_rgb, (self.W, self.H))
            hand_states = self.gesture_engine.update(mp_results)
            events = self.gesture_engine.events
            self.controller.update(hand_states, events)

            if self._camera_ready:
                self._handle_air_draw(hand_states)
        else:
            frame_rgb = np.zeros((self.H, self.W, 3), dtype=np.uint8)
            hand_states = []
            self.controller.update([], [])

        if frame_rgb is not None:
            self.renderer.upload_webcam(frame_rgb)

        hud_data = {"fps": self.fps, "demo": self._demo_mode}
        self.renderer.draw_frame(self.scene, hand_states, hud_data)

    def _handle_air_draw(self, hand_states):
        dominant = None
        for hs in hand_states:
            if hs.handedness == "Right":
                dominant = hs
                break
        if dominant is None and hand_states:
            dominant = hand_states[0]

        if dominant is None:
            self.air_draw.update(False, None)
            return

        previous_count = len(self.air_draw.completed_strokes)
        if dominant.gesture == "peace":
            tip = dominant.index_tip
            world_pt = (
                (0.5 - tip[0]) * 2.8,
                (0.5 - tip[1]) * 2.2,
                -2.2 + tip[2] * 0.8,
            )
            self.air_draw.update(True, world_pt)
        else:
            self.air_draw.update(False, None)

        if len(self.air_draw.completed_strokes) > previous_count:
            stroke = self.air_draw.completed_strokes[-1]
            obj = self.scene.spawn_path(points=stroke.points)
            self.scene.select(obj)


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="vy_07 Holographic Workspace")
    p.add_argument("--width",  type=int, default=DEFAULT_W, help="Window width")
    p.add_argument("--height", type=int, default=DEFAULT_H, help="Window height")
    p.add_argument("--cam",    type=int, default=0,         help="Camera index (default 0)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app  = VY07App(width=args.width, height=args.height, cam_index=args.cam)
    try:
        app.init()
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.quit()
