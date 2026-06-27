"""
vy_07 — Holographic Renderer
OpenGL rendering: hologram objects, grid, glow edges, HUD overlays.
All drawing is layered over the live webcam texture.
"""

import math
import time
import ctypes
import numpy as np

try:
    from OpenGL.GL import *
    from OpenGL.GLU import *
    import pygame
    from pygame.locals import *
    HAS_GL = True
except ImportError:
    HAS_GL = False

from scene import HoloObject, Scene


# ──────────────────────────────────────────────
# Colour palette  (hologram cyan / neon)
# ──────────────────────────────────────────────

CYAN   = (0.0,  0.90, 1.0)
BLUE   = (0.1,  0.35, 1.0)
PURPLE = (0.6,  0.1,  1.0)
GREEN  = (0.0,  1.0,  0.5)
WHITE  = (1.0,  1.0,  1.0)
GRID   = (0.0,  0.55, 0.85)


# ──────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────

def _cube_vertices():
    v = [
        # Front
        (-1,-1, 1),( 1,-1, 1),( 1, 1, 1),(-1, 1, 1),
        # Back
        (-1,-1,-1),(-1, 1,-1),( 1, 1,-1),( 1,-1,-1),
        # Top
        (-1, 1,-1),(-1, 1, 1),( 1, 1, 1),( 1, 1,-1),
        # Bottom
        (-1,-1,-1),( 1,-1,-1),( 1,-1, 1),(-1,-1, 1),
        # Right
        ( 1,-1,-1),( 1, 1,-1),( 1, 1, 1),( 1,-1, 1),
        # Left
        (-1,-1,-1),(-1,-1, 1),(-1, 1, 1),(-1, 1,-1),
    ]
    return v

_CUBE_VERTS = _cube_vertices()

_CUBE_EDGES = [
    (0,1),(1,2),(2,3),(3,0),   # front
    (4,5),(5,6),(6,7),(7,4),   # back
    (0,4),(1,7),(2,6),(3,5),   # sides
]


def _sphere_lines(stacks=8, slices=12):
    """Return list of (start, end) pairs for a wireframe sphere."""
    lines = []
    pts = {}
    for i in range(stacks + 1):
        lat = math.pi * (-0.5 + i / stacks)
        for j in range(slices):
            lon = 2 * math.pi * j / slices
            pts[(i, j)] = (
                math.cos(lat) * math.cos(lon),
                math.sin(lat),
                math.cos(lat) * math.sin(lon),
            )
    for i in range(stacks):
        for j in range(slices):
            n = (j + 1) % slices
            lines.append((pts[(i,j)], pts[(i+1,j)]))
            lines.append((pts[(i,j)], pts[(i,n)]))
    return lines

_SPHERE_LINES = _sphere_lines()


# ──────────────────────────────────────────────
# Webcam texture
# ──────────────────────────────────────────────

class WebcamTexture:
    def __init__(self):
        self.tex_id = None

    def init(self):
        self.tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

    def upload(self, frame_rgb: np.ndarray):
        """Upload an RGB numpy array (H, W, 3) to the GPU texture."""
        if self.tex_id is None:
            self.init()
        h, w = frame_rgb.shape[:2]
        glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0,
                     GL_RGB, GL_UNSIGNED_BYTE,
                     frame_rgb.astype(np.uint8).tobytes())

    def draw_fullscreen(self, vp_w, vp_h):
        """Draw the texture as a fullscreen quad."""
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self.tex_id)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix(); glLoadIdentity()
        glOrtho(0, vp_w, 0, vp_h, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix(); glLoadIdentity()

        glColor4f(1, 1, 1, 1)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 1); glVertex2f(0,     0)
        glTexCoord2f(1, 1); glVertex2f(vp_w,  0)
        glTexCoord2f(1, 0); glVertex2f(vp_w,  vp_h)
        glTexCoord2f(0, 0); glVertex2f(0,     vp_h)
        glEnd()

        glMatrixMode(GL_PROJECTION); glPopMatrix()
        glMatrixMode(GL_MODELVIEW);  glPopMatrix()
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_DEPTH_TEST)


# ──────────────────────────────────────────────
# Main Renderer
# ──────────────────────────────────────────────

class HoloRenderer:
    """
    Drives the full OpenGL render pipeline.
    Call init() once, then draw_frame() every tick.
    """

    GRID_SIZE    = 10
    GRID_SPACING = 0.6
    FOV          = 60.0

    def __init__(self, width: int, height: int):
        self.W = width
        self.H = height
        self._t0 = time.time()
        self.cam_texture = WebcamTexture()
        self._font = None
        self.zoom = 1.0

    # ── public ────────────────────────────────

    def init(self):
        if not HAS_GL:
            print("[Renderer] PyOpenGL not available.")
            return

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glLineWidth(1.5)
        glClearColor(0.0, 0.0, 0.0, 1.0)

        self.cam_texture.init()

        # Init pygame font for HUD
        pygame.font.init()
        self._font = pygame.font.SysFont("Courier New", 16, bold=True)
        self._font_large = pygame.font.SysFont("Courier New", 22, bold=True)

    def upload_webcam(self, frame_rgb: np.ndarray):
        self.cam_texture.upload(frame_rgb)

    def set_zoom(self, zoom: float):
        self.zoom = max(0.5, min(2.4, zoom))

    def draw_frame(self, scene: Scene, hand_states: list, hud_data: dict):
        if not HAS_GL:
            return

        t = time.time() - self._t0

        # 1. Clear
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # 2. Webcam background
        self.cam_texture.draw_fullscreen(self.W, self.H)

        # 3. Setup 3-D projection
        self._setup_3d()

        # 4. Holographic grid
        self._draw_grid(t)

        # 5. 3-D objects
        for obj in scene.objects:
            self._draw_holo_object(obj, t)

        # 6. Cursor / hand indicators
        for hs in hand_states:
            self._draw_cursor(hs, t)

        # 7. HUD (2-D overlay)
        self._draw_hud_2d(hud_data, scene, hand_states)

        pygame.display.flip()

    # ── 3-D setup ─────────────────────────────

    def _setup_3d(self):
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(self.FOV / self.zoom, self.W / self.H, 0.1, 100.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(0, 0.2, 0.8,    # eye
                  0, 0.0, -1.0,   # centre
                  0, 1.0, 0.0)    # up

    # ── Grid ──────────────────────────────────

    def _draw_grid(self, t: float):
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)

        pulse = 0.4 + 0.15 * math.sin(t * 1.2)
        glColor4f(*GRID, pulse)
        glLineWidth(1.0)

        n = self.GRID_SIZE
        s = self.GRID_SPACING
        y = -1.5   # floor level

        glBegin(GL_LINES)
        for i in range(-n, n + 1):
            # Lines along Z
            glVertex3f(i * s, y, -n * s)
            glVertex3f(i * s, y,  n * s)
            # Lines along X
            glVertex3f(-n * s, y, i * s)
            glVertex3f( n * s, y, i * s)
        glEnd()

        glLineWidth(1.5)

    # ── Holographic object ────────────────────

    def _draw_holo_object(self, obj: HoloObject, t: float):
        r, g, b = obj.color
        pulse  = 0.7 + 0.3 * math.sin(t * 2.1 + obj.pulse_phase)
        alpha  = obj.alpha * pulse

        # Glow multiplier when selected / hovered
        if obj.selected:
            alpha = min(1.0, alpha * 1.8)
            edge_alpha = 1.0
        elif obj.hover:
            alpha = min(1.0, alpha * 1.4)
            edge_alpha = 0.85
        else:
            edge_alpha = 0.6 + 0.4 * pulse

        glPushMatrix()
        glTranslatef(*obj.position)
        glRotatef(obj.rotation[0], 1, 0, 0)
        glRotatef(obj.rotation[1], 0, 1, 0)
        glRotatef(obj.rotation[2], 0, 0, 1)
        sx, sy, sz = obj.scale
        glScalef(sx * 0.5, sy * 0.5, sz * 0.5)   # unit → half-size

        shape = obj.shape
        if shape == "cube":
            self._draw_holo_cube(r, g, b, alpha, edge_alpha)
        elif shape == "sphere":
            self._draw_holo_sphere(r, g, b, edge_alpha)
        elif shape == "cylinder":
            self._draw_holo_cylinder(r, g, b, edge_alpha)
        elif shape == "path":
            self._draw_holo_path(obj, r, g, b, edge_alpha)
        else:
            self._draw_holo_cube(r, g, b, alpha, edge_alpha)

        glPopMatrix()

    def _draw_holo_cube(self, r, g, b, face_alpha, edge_alpha):
        verts = _CUBE_VERTS

        # Semi-transparent faces
        glDisable(GL_CULL_FACE)
        glColor4f(r, g, b, face_alpha * 0.25)
        glBegin(GL_QUADS)
        for v in verts:
            glVertex3f(*v)
        glEnd()

        # Glowing edges
        glColor4f(r, g, b, edge_alpha)
        glLineWidth(2.0)
        edge_pairs = _CUBE_EDGES
        # Map face-quad indices to edge pairs
        raw = [(0,1),(1,2),(2,3),(3,0),
               (4,5),(5,6),(6,7),(7,4),
               (0,4),(3,5),(2,6),(1,7)]
        corners = [verts[i] for i in [0,1,2,3, 7,6,5,4]]
        edges = [(0,1),(1,2),(2,3),(3,0),
                 (4,5),(5,6),(6,7),(7,4),
                 (0,7),(1,6),(2,5),(3,4)]
        glBegin(GL_LINES)
        for a, b_ in edges:
            glVertex3f(*corners[a])
            glVertex3f(*corners[b_])
        glEnd()

    def _draw_holo_sphere(self, r, g, b, edge_alpha):
        glColor4f(r, g, b, edge_alpha * 0.7)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        for p0, p1 in _SPHERE_LINES:
            glVertex3f(*p0)
            glVertex3f(*p1)
        glEnd()

    def _draw_holo_cylinder(self, r, g, b, edge_alpha, segs=16):
        glColor4f(r, g, b, edge_alpha)
        glLineWidth(1.5)
        for cap_y in (-1.0, 1.0):
            glBegin(GL_LINE_LOOP)
            for i in range(segs):
                a = 2 * math.pi * i / segs
                glVertex3f(math.cos(a), cap_y, math.sin(a))
            glEnd()
        glBegin(GL_LINES)
        for i in range(segs // 2):
            a = 2 * math.pi * i / segs * 2
            glVertex3f(math.cos(a), -1.0, math.sin(a))
            glVertex3f(math.cos(a),  1.0, math.sin(a))
        glEnd()

    def _draw_holo_path(self, obj, r, g, b, edge_alpha):
        if len(obj.points) < 2:
            return
        glDisable(GL_CULL_FACE)
        glColor4f(r, g, b, min(0.95, edge_alpha))
        glLineWidth(2.5)
        glBegin(GL_LINE_STRIP)
        for px, py, pz in obj.points:
            glVertex3f(px, py, pz)
        glEnd()

        glPointSize(4.0)
        glBegin(GL_POINTS)
        for px, py, pz in obj.points:
            glVertex3f(px, py, pz)
        glEnd()

    # ── Hand cursor ───────────────────────────

    def _draw_cursor(self, hs, t: float):
        """Draw a glowing ring at the index fingertip in 3-D space."""
        x, y, z = hs.index_tip
        # Remap from MediaPipe [0..1, 0..1] to NDC-ish world coords
        wx = (0.5 - x) * 4.0
        wy = (0.5 - y) * 3.0
        wz = -2.5 + z * 2.0

        glPushMatrix()
        glTranslatef(wx, wy, wz)

        r, g, b = (0.0, 1.0, 0.8) if hs.gesture == "pinch" else (0.0, 0.7, 1.0)
        pulse = 0.7 + 0.3 * math.sin(t * 6.0)
        glColor4f(r, g, b, pulse)

        radius = 0.04 if hs.gesture == "pinch" else 0.065
        segs = 20
        glLineWidth(2.5)
        glBegin(GL_LINE_LOOP)
        for i in range(segs):
            a = 2 * math.pi * i / segs
            glVertex3f(math.cos(a) * radius, math.sin(a) * radius, 0)
        glEnd()

        if hs.gesture == "pinch":
            glPointSize(6.0)
            glBegin(GL_POINTS)
            glVertex3f(0, 0, 0)
            glEnd()

        glPopMatrix()

    # ── 2-D HUD ───────────────────────────────

    def _draw_hud_2d(self, hud: dict, scene: Scene, hand_states: list):
        """Blit pygame text surfaces as 2-D overlays."""
        glDisable(GL_DEPTH_TEST)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix(); glLoadIdentity()
        glOrtho(0, self.W, self.H, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix(); glLoadIdentity()

        self._hud_panel(hud, scene, hand_states)

        glMatrixMode(GL_PROJECTION); glPopMatrix()
        glMatrixMode(GL_MODELVIEW);  glPopMatrix()
        glEnable(GL_DEPTH_TEST)

    def _blit_text(self, surface, text, color, x, y):
        """Render a pygame text surface to OpenGL at (x, y)."""
        ts = self._font.render(text, True, color)
        td = pygame.image.tostring(ts, "RGBA", True)
        tw, th = ts.get_size()
        tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, tw, th, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, td)
        glEnable(GL_TEXTURE_2D)
        glColor4f(1, 1, 1, 1)
        fy = self.H - y - th
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex2f(x,      fy + th)
        glTexCoord2f(1, 0); glVertex2f(x + tw, fy + th)
        glTexCoord2f(1, 1); glVertex2f(x + tw, fy)
        glTexCoord2f(0, 1); glVertex2f(x,      fy)
        glEnd()
        glDisable(GL_TEXTURE_2D)
        glDeleteTextures([tex])

    def _hud_panel(self, hud: dict, scene: Scene, hand_states: list):
        y = 12
        pad = 2

        def line(text, col=(0, 240, 200)):
            nonlocal y
            self._blit_text(None, text, col, 14, y)
            y += 20

        line("┌─ VY_07 HOLOSPACE ─────────────", (0, 200, 255))
        line(f"│  FPS   {hud.get('fps', 0):>5.1f}", (200, 255, 255))
        line(f"│  OBJS  {len(scene.objects):>5}", (200, 255, 255))

        sel = scene.selected
        if sel:
            px, py, pz = sel.position
            rx, ry, rz = sel.rotation
            sx, sy, sz = sel.scale
            line(f"│  SEL   {sel.id}", (100, 255, 150))
            line(f"│  POS   {px:.2f} {py:.2f} {pz:.2f}", (180, 255, 200))
            line(f"│  ROT   {rx:.1f} {ry:.1f} {rz:.1f}", (180, 255, 200))
            line(f"│  SCL   {sx:.2f} {sy:.2f} {sz:.2f}", (180, 255, 200))

        for hs in hand_states:
            gx, gy, gz = hs.index_tip
            line(f"│  {hs.handedness[:1]}HND  {hs.gesture.upper():<12}", (255, 220, 100))
            line(f"│  CONF  {hs.confidence:.2f}", (200, 200, 200))

        line("└────────────────────────────────", (0, 200, 255))

        # Bottom hint bar
        hints = [
            "PINCH=GRAB",
            "OPEN=RELEASE",
            "FIST=DELETE",
            "PEACE=DRAW",
            "THUMB=CLONE",
            "S=SAVE  L=LOAD",
        ]
        hint_y = self.H - 28
        hint_x = 14
        for h in hints:
            ts = self._font.render(h, True, (0, 200, 200))
            td = pygame.image.tostring(ts, "RGBA", True)
            tw, th = ts.get_size()
            tex = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, tw, th, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, td)
            glEnable(GL_TEXTURE_2D)
            glColor4f(1, 1, 1, 0.85)
            fy = self.H - hint_y - th
            glBegin(GL_QUADS)
            glTexCoord2f(0, 0); glVertex2f(hint_x,      fy + th)
            glTexCoord2f(1, 0); glVertex2f(hint_x + tw, fy + th)
            glTexCoord2f(1, 1); glVertex2f(hint_x + tw, fy)
            glTexCoord2f(0, 1); glVertex2f(hint_x,      fy)
            glEnd()
            glDisable(GL_TEXTURE_2D)
            glDeleteTextures([tex])
            hint_x += tw + 18
