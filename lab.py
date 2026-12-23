# ─────────────────────────────────────────
#  lab.py  —  One simulation session: physics, gestures and drawing
#
#  Shared by both runtimes, so they behave identically:
#    main.py     laptop: OpenCV capture, MJPEG to the browser
#    ds_main.py  Jetson Nano: DeepStream pipeline, H.264 over WebRTC
#
#  Lab.step() is called once per video frame from the video thread. The web
#  server only talks to the Lab through command() and snapshot(), which are
#  thread-safe.
# ─────────────────────────────────────────

import queue
import threading
import time

import cv2
import numpy as np

from config import HEIGHT, TIME_SCALE_MAX, TIME_SCALE_MIN, TRACER_COLOR, TRAIL_FADE, WIDTH
from gesture_controller import GestureController
from gravity_system import PRESETS, GravitySystem, body_radius

PRESET_INFO = [
    ("solar", "Solar System", "A star and four planets on circular orbits."),
    ("binary", "Binary Star", "Two stars circling each other, with one distant planet."),
    ("figure8", "Figure-8", "Three equal masses chasing each other along one figure-8."),
    ("galaxy", "Galaxy Flyby", "A small galaxy disturbed by a passing star."),
    ("empty", "Empty Space", "Nothing yet: pinch to create bodies."),
]
ACTIONS = ("pause", "slower", "faster", "clear_trails")
FPS_SMOOTHING = 0.1


def _px(point):
    # Far-away bodies would overflow OpenCV's fixed-point drawing.
    x, y = np.clip(point, -2000, 2000)
    return int(x), int(y)


def _draw_radius(mass):
    return max(3, int(body_radius(mass)))   # keep tiny planets visible


class Lab:
    def __init__(self, backend_name, preset="solar"):
        self.backend_name = backend_name
        self.system = GravitySystem(preset)
        self.controller = GestureController(self.system)
        self.canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)   # trail layer
        self.preset = preset
        self._commands = queue.Queue()
        self._lock = threading.Lock()
        self._snapshot = {}
        self._last_time = None
        self._fps = 0.0

    # ── Called from the web server ────────
    def command(self, name, value=None):
        """Queue a command for the video thread. Returns False if unknown."""
        if name == "time_scale":
            try:
                value = float(value)
            except (TypeError, ValueError):
                return False
        elif name not in PRESETS and name not in ACTIONS:
            return False
        self._commands.put((name, value))
        return True

    def snapshot(self):
        with self._lock:
            return dict(self._snapshot)

    # ── Called from the video thread ──────
    def step(self, frame, hands, now=None):
        """Advance the simulation and draw it onto frame (BGR, in place)."""
        now = time.time() if now is None else now
        elapsed = 1.0 / 30 if self._last_time is None else max(now - self._last_time, 1e-6)
        self._last_time = now
        self._fps += FPS_SMOOTHING * (1.0 / elapsed - self._fps)

        while not self._commands.empty():
            self._run_command(*self._commands.get())

        self.controller.update(hands, elapsed)
        previous_pos = self.system.pos.copy()
        self.system.update(elapsed)

        self._draw_trails(previous_pos)
        cv2.addWeighted(frame, 0.3, self.canvas, 0.85, 0, dst=frame)
        self._draw_bodies(frame)
        self._update_snapshot(hands)

    def _run_command(self, name, value):
        system = self.system
        if name == "pause":
            system.paused = not system.paused
        elif name == "slower":
            system.set_time_scale(system.time_scale / 1.5)
        elif name == "faster":
            system.set_time_scale(system.time_scale * 1.5)
        elif name == "time_scale":
            system.set_time_scale(value)
        else:   # a preset or clear_trails: both start from clean trails
            self.canvas[:] = 0
            if name in PRESETS:
                system.load_preset(name)
                self.controller.reset()
                self.preset = name

    # ── Drawing ───────────────────────────
    def _draw_trails(self, previous_pos):
        """Fade the trail layer, then draw this frame's motion onto it."""
        system = self.system
        if system.paused:
            return
        cv2.subtract(self.canvas, (TRAIL_FADE,) * 3 + (0,), self.canvas)

        # If a body was added, removed or merged, old positions no longer line up.
        if len(previous_pos) == system.body_count:
            for old, new, color in zip(previous_pos, system.pos, system.colors):
                cv2.line(self.canvas, _px(old), _px(new), color, 1, cv2.LINE_AA)

        xy = np.floor(system.tracer_pos).astype(int)
        xy = xy[((xy >= 0) & (xy < (WIDTH, HEIGHT))).all(axis=1)]
        self.canvas[xy[:, 1], xy[:, 0]] = TRACER_COLOR

    def _draw_bodies(self, frame):
        system, controller = self.system, self.controller
        for pos, mass, color in zip(system.pos, system.mass, system.colors):
            cv2.circle(frame, _px(pos), _draw_radius(mass), color, -1, cv2.LINE_AA)

        white = (255, 255, 255)
        for body in controller.held.values():
            center, radius = _px(body.pos), _draw_radius(body.mass)
            cv2.circle(frame, center, radius, body.color, -1, cv2.LINE_AA)
            cv2.circle(frame, center, radius + 5, white, 1, cv2.LINE_AA)
            # Launch preview: where it would be in 0.25 s without gravity.
            cv2.arrowedLine(frame, center, _px(body.pos + body.vel * 0.25), white, 1, cv2.LINE_AA)
            cv2.putText(frame, "m={:.0f}".format(body.mass), (center[0] + radius + 8, center[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, white, 1, cv2.LINE_AA)

        for well in controller.wells:
            for radius in (12, 22, 34):
                cv2.circle(frame, _px(well), radius, (255, 120, 200), 1, cv2.LINE_AA)

    # ── Web state ─────────────────────────
    def _update_snapshot(self, hands):
        system = self.system
        kinetic, potential = system.energy()
        drift = system.energy_drift()
        snapshot = {
            "backend": self.backend_name,
            "fps": round(self._fps, 1),
            "preset": self.preset,
            "paused": system.paused,
            "time_scale": round(system.time_scale, 3),
            "time_scale_range": [TIME_SCALE_MIN, TIME_SCALE_MAX],
            "sim_time": round(system.sim_time, 2),
            "bodies": system.body_count,
            "tracers": len(system.tracer_pos),
            "merges": system.merges,
            "hands": sum(hand is not None for hand in hands.values()),
            "holding": len(self.controller.held),
            "wells": len(self.controller.wells),
            "kinetic": kinetic,
            "potential": potential,
            "energy": kinetic + potential,
            "driven": system.is_driven,
            "drift": drift,
        }
        with self._lock:
            self._snapshot = snapshot
