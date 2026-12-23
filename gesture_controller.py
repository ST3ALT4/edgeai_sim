# ─────────────────────────────────────────
#  gesture_controller.py  —  Hand data -> gravity system actions
#
#  Everything except the time gesture works with a single hand.
#
#    Pinch near a body   grab it, move it, release to throw
#    Pinch empty space   create a body that grows while held
#    Fist                gravity well at the palm
#    Two open palms      hand separation sets the time scale
# ─────────────────────────────────────────

import math

import numpy as np

from config import (
    GRAB_MARGIN,
    MASS_GROWTH_RATE,
    MAX_BODIES,
    MAX_THROW_SPEED,
    NEW_BODY_MASS,
    NEW_BODY_MASS_MAX,
    PINCH_RELEASE,
    RELEASE_GRACE_FRAMES,
    THROW_SMOOTHING,
    TIME_GESTURE_HOLD,
    TIME_HANDS_FAR,
    TIME_HANDS_NEAR,
    TIME_SCALE_MAX,
    TIME_SCALE_MIN,
    WELL_MASS,
)


class HeldBody:
    def __init__(self, mass, pos, color, growing):
        self.mass = mass
        self.pos = np.array(pos, dtype=float)
        self.vel = np.zeros(2)
        self.color = color
        self.growing = growing
        self.missed_frames = 0
        self.unseen_time = 0.0


def is_fist(hand):
    return not any(hand["fingers_up"])


def is_open_palm(hand):
    return all(hand["fingers_up"]) and not hand["is_pinched"]


class GestureController:
    def __init__(self, system):
        self.system = system
        self.held = {}     # hand name -> HeldBody
        self.wells = []    # palm positions of active gravity wells
        self.palms_open_for = 0.0   # seconds both palms have been open

    def reset(self):
        """Forget held bodies, e.g. when a new preset is loaded."""
        self.held = {}
        self.wells = []
        self.system.set_external_sources([])

    def update(self, hands, elapsed):
        self.wells = []
        for name in ("left", "right"):
            hand = hands[name]
            if name in self.held:
                self._update_held(name, hand, elapsed)
            elif hand is None:
                continue
            elif is_fist(hand):   # before pinch: a fist also closes thumb/index
                self.wells.append(np.array(hand["palm_px"], dtype=float))
            elif hand["is_pinched"]:
                self._start_hold(name, hand)

        self._update_time_scale(hands["left"], hands["right"], elapsed)
        self.system.set_external_sources(
            [(body.pos, body.mass) for body in self.held.values()]
            + [(well, WELL_MASS) for well in self.wells])

    # ── Pinch: grab / create / throw ─────
    def _start_hold(self, name, hand):
        point = np.array(hand["index_tip_px"], dtype=float)
        i = self.system.find_body(point, GRAB_MARGIN)
        if i is not None:
            mass, pos, _, color = self.system.remove_body(i)
            self.held[name] = HeldBody(mass, pos, color, growing=False)
        elif self.system.body_count + len(self.held) < MAX_BODIES:
            self.held[name] = HeldBody(
                NEW_BODY_MASS, point, self.system.next_color(), growing=True)

    def _update_held(self, name, hand, elapsed):
        body = self.held[name]
        body.unseen_time += elapsed
        if hand is None or hand["pinch_dist"] > PINCH_RELEASE:
            body.missed_frames += 1
            if body.missed_frames >= RELEASE_GRACE_FRAMES:
                self._throw(self.held.pop(name))
            return

        point = np.array(hand["index_tip_px"], dtype=float)
        raw_vel = (point - body.pos) / max(body.unseen_time, 1e-3)
        body.vel += THROW_SMOOTHING * (raw_vel - body.vel)
        body.pos = point
        body.missed_frames = 0
        body.unseen_time = 0.0
        if body.growing:
            body.mass = min(body.mass * math.exp(MASS_GROWTH_RATE * elapsed),
                            NEW_BODY_MASS_MAX)

    def _throw(self, body):
        speed = np.linalg.norm(body.vel)
        if speed > MAX_THROW_SPEED:
            body.vel *= MAX_THROW_SPEED / speed
        self.system.add_body(body.mass, body.pos, body.vel, body.color)

    # ── Two open palms: time scale ───────
    def _update_time_scale(self, left, right, elapsed):
        both_open = (not self.held and left is not None and right is not None
                     and is_open_palm(left) and is_open_palm(right))
        self.palms_open_for = self.palms_open_for + elapsed if both_open else 0.0
        # A short hold, so hands merely passing through the pose change nothing.
        if self.palms_open_for < TIME_GESTURE_HOLD:
            return
        separation = abs(right["palm_norm"][0] - left["palm_norm"][0])
        t = (separation - TIME_HANDS_NEAR) / (TIME_HANDS_FAR - TIME_HANDS_NEAR)
        t = min(max(t, 0.0), 1.0)
        self.system.set_time_scale(
            TIME_SCALE_MIN + t * (TIME_SCALE_MAX - TIME_SCALE_MIN))
