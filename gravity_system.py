# ─────────────────────────────────────────
#  gravity_system.py  —  N-body gravity engine
#
#  Bodies have mass and attract everything. Tracers are massless test
#  particles: they feel gravity but exert none.
# ─────────────────────────────────────────

import math

import numpy as np

from config import (
    BODY_COLORS,
    CULL_DISTANCE,
    DT,
    G,
    HEIGHT,
    MAX_BODIES,
    MAX_STEPS_PER_FRAME,
    RADIUS_SCALE,
    SOFTENING,
    STAR_COLOR,
    TIME_SCALE_MAX,
    TIME_SCALE_MIN,
    TRACER_COUNT,
    WIDTH,
)

CENTER = np.array([WIDTH / 2.0, HEIGHT / 2.0])


def body_radius(mass):
    return RADIUS_SCALE * np.cbrt(mass)


def acceleration(targets, sources, masses):
    """Softened Newtonian acceleration of each target due to all sources.

    a_i = G * sum_j m_j * r_ij / (|r_ij|^2 + eps^2)^(3/2)

    A body is allowed to appear in both arrays: its own r_ij is zero, so it
    exerts no force on itself.
    """
    if len(targets) == 0 or len(sources) == 0:
        return np.zeros((len(targets), 2))
    delta = sources[None, :, :] - targets[:, None, :]
    dist2 = (delta ** 2).sum(axis=2) + SOFTENING ** 2
    weight = G * masses[None, :] / (dist2 * np.sqrt(dist2))
    return (delta * weight[:, :, None]).sum(axis=1)


def circular_speed(central_mass, r):
    """Speed of a circular orbit at radius r in the softened potential."""
    return np.sqrt(G * central_mass * r ** 2 / (r ** 2 + SOFTENING ** 2) ** 1.5)


def resolve_collision(m1, p1, v1, m2, p2, v2):
    """Merge two touching bodies into one (a perfectly inelastic collision).

    Masses are floats; positions and velocities are numpy arrays [x, y].
    Returns (mass, position, velocity) of the merged body. Mass, momentum and
    the centre of mass are conserved; some kinetic energy is lost.
    """
    mass = m1 + m2
    return mass, (m1 * p1 + m2 * p2) / mass, (m1 * v1 + m2 * v2) / mass


class GravitySystem:
    def __init__(self, preset="solar"):
        self.time_scale = 1.0
        self.paused = False
        self.load_preset(preset)

    # ────────────────────────────────────
    #  State
    # ────────────────────────────────────
    def clear(self):
        self.pos = np.zeros((0, 2))
        self.vel = np.zeros((0, 2))
        self.mass = np.zeros(0)
        self.colors = []
        self.tracer_pos = np.zeros((0, 2))
        self.tracer_vel = np.zeros((0, 2))
        self.sim_time = 0.0
        self.merges = 0
        self._accumulator = 0.0
        self._next_color = 0
        # Hand-driven attractors; the gesture controller sets these every frame.
        self._external_pos = np.zeros((0, 2))
        self._external_mass = np.zeros(0)
        self._baseline = None

    @property
    def body_count(self):
        return len(self.mass)

    def next_color(self):
        color = BODY_COLORS[self._next_color % len(BODY_COLORS)]
        self._next_color += 1
        return color

    def add_body(self, mass, pos, vel, color=None):
        """Add a body. Callers must keep body_count within MAX_BODIES."""
        assert self.body_count < MAX_BODIES
        self.mass = np.append(self.mass, float(mass))
        self.pos = np.vstack([self.pos, np.asarray(pos, dtype=float)])
        self.vel = np.vstack([self.vel, np.asarray(vel, dtype=float)])
        self.colors.append(color or self.next_color())
        self._baseline = None

    def remove_body(self, i):
        """Remove body i and return it as (mass, pos, vel, color)."""
        body = (float(self.mass[i]), self.pos[i].copy(),
                self.vel[i].copy(), self.colors[i])
        self.mass = np.delete(self.mass, i)
        self.pos = np.delete(self.pos, i, axis=0)
        self.vel = np.delete(self.vel, i, axis=0)
        del self.colors[i]
        self._baseline = None
        return body

    def find_body(self, point, margin):
        """Index of the closest body whose edge is within margin, or None."""
        if self.body_count == 0:
            return None
        gap = np.linalg.norm(self.pos - point, axis=1) - body_radius(self.mass)
        i = int(np.argmin(gap))
        return i if gap[i] <= margin else None

    def set_external_sources(self, sources):
        """Set hand-driven attractors: a list of (position, mass)."""
        if sources or self.is_driven:
            self._baseline = None
        self._external_pos = np.array([p for p, _ in sources], dtype=float).reshape(-1, 2)
        self._external_mass = np.array([m for _, m in sources], dtype=float)

    @property
    def is_driven(self):
        """True while a hand is doing work on the system."""
        return len(self._external_mass) > 0

    def set_time_scale(self, scale):
        self.time_scale = min(max(scale, TIME_SCALE_MIN), TIME_SCALE_MAX)

    # ────────────────────────────────────
    #  Integration
    # ────────────────────────────────────
    def update(self, elapsed):
        """Advance by elapsed real seconds using fixed-size steps."""
        if self.paused:
            return
        self._accumulator += elapsed * self.time_scale
        steps = int(self._accumulator / DT)
        if steps > MAX_STEPS_PER_FRAME:
            steps = MAX_STEPS_PER_FRAME
            self._accumulator = 0.0
        else:
            self._accumulator -= steps * DT

        for _ in range(steps):
            self._step()
            self._handle_collisions()
        if steps:
            self._absorb_tracers()
            self._cull()

    def _accelerations(self):
        sources = np.vstack([self.pos, self._external_pos])
        masses = np.concatenate([self.mass, self._external_mass])
        targets = np.vstack([self.pos, self.tracer_pos])
        acc = acceleration(targets, sources, masses)
        n = self.body_count
        return acc[:n], acc[n:]

    def _step(self):
        """One drift-kick-drift Verlet step.

        Symplectic, so the energy error oscillates instead of accumulating,
        with a single force evaluation per step.
        """
        half = 0.5 * DT
        self.pos += self.vel * half
        self.tracer_pos += self.tracer_vel * half
        acc, tracer_acc = self._accelerations()
        self.vel += acc * DT
        self.tracer_vel += tracer_acc * DT
        self.pos += self.vel * half
        self.tracer_pos += self.tracer_vel * half
        self.sim_time += DT

    def _handle_collisions(self):
        if self.body_count < 2:
            return
        radius = body_radius(self.mass)
        delta = self.pos[:, None, :] - self.pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(axis=2))
        touching = np.triu(dist < radius[:, None] + radius[None, :], k=1)
        for i, j in np.argwhere(touching):
            merged = resolve_collision(
                float(self.mass[i]), self.pos[i].copy(), self.vel[i].copy(),
                float(self.mass[j]), self.pos[j].copy(), self.vel[j].copy())
            color = self.colors[i if self.mass[i] >= self.mass[j] else j]
            self.remove_body(j)   # j > i, so index i stays valid
            self.remove_body(i)
            self.add_body(merged[0], merged[1], merged[2], color)
            self.merges += 1
            return   # indices changed; other pairs are caught next step

    def _absorb_tracers(self):
        if len(self.tracer_pos) == 0 or self.body_count == 0:
            return
        delta = self.tracer_pos[:, None, :] - self.pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(axis=2))
        self._keep_tracers((dist > body_radius(self.mass)[None, :]).all(axis=1))

    def _cull(self):
        """Drop anything that has escaped far beyond the screen."""
        far = np.linalg.norm(self.pos - CENTER, axis=1) > CULL_DISTANCE
        for i in np.where(far)[0][::-1]:
            self.remove_body(i)
        self._keep_tracers(
            np.linalg.norm(self.tracer_pos - CENTER, axis=1) < CULL_DISTANCE)

    def _keep_tracers(self, keep):
        if not keep.all():
            self.tracer_pos = self.tracer_pos[keep]
            self.tracer_vel = self.tracer_vel[keep]

    # ────────────────────────────────────
    #  Diagnostics (tracers are massless, so they do not count)
    # ────────────────────────────────────
    def energy(self):
        """Return (kinetic, potential) energy of the massive bodies."""
        kinetic = 0.5 * float((self.mass * (self.vel ** 2).sum(axis=1)).sum())
        i, j = np.triu_indices(self.body_count, k=1)
        dist2 = ((self.pos[i] - self.pos[j]) ** 2).sum(axis=1) + SOFTENING ** 2
        potential = -G * float((self.mass[i] * self.mass[j] / np.sqrt(dist2)).sum())
        return kinetic, potential

    def momentum(self):
        return (self.mass[:, None] * self.vel).sum(axis=0)

    def energy_drift(self):
        """Relative energy error since the system was last disturbed.

        Returns None while a hand is driving the system, because energy is
        then genuinely not conserved.
        """
        if self.is_driven or self.body_count == 0:
            return None
        kinetic, potential = self.energy()
        total = kinetic + potential
        if self._baseline is None:
            self._baseline = total
        # Scale by KE + |PE| so a near-zero total does not inflate the error.
        return (total - self._baseline) / max(kinetic - potential, 1e-9)

    # ────────────────────────────────────
    #  Presets
    # ────────────────────────────────────
    def load_preset(self, name):
        """Replace the current state. Raises KeyError for unknown presets."""
        build = PRESETS[name]
        self.clear()
        build(self)
        if self.body_count:
            # Zero the net momentum so the system does not drift off screen.
            drift = self.momentum() / self.mass.sum()
            self.vel -= drift
            self.tracer_vel -= drift

    def _add_orbiting(self, mass, r, angle, central_mass):
        direction = np.array([math.cos(angle), math.sin(angle)])
        tangent = np.array([-direction[1], direction[0]])
        self.add_body(mass, CENTER + direction * r,
                      tangent * circular_speed(central_mass, r))

    def _build_solar(self):
        # Heavier planets perturb each other into collisions within seconds.
        star = 2000.0
        self.add_body(star, CENTER, (0, 0), STAR_COLOR)
        for mass, r, angle in [(0.5, 48, 0.0), (1, 76, 2.1), (3, 112, 4.0), (2, 155, 5.4)]:
            self._add_orbiting(mass, r, angle, star)

    def _build_binary(self):
        star, separation = 700.0, 90.0
        # Each star circles the midpoint, pulled by the other one.
        pull = G * star * separation / (separation ** 2 + SOFTENING ** 2) ** 1.5
        speed = math.sqrt(pull * separation / 2)
        offset = np.array([separation / 2, 0.0])
        self.add_body(star, CENTER + offset, (0, speed), STAR_COLOR)
        self.add_body(star, CENTER - offset, (0, -speed), (255, 200, 150))
        self._add_orbiting(2, 165, 1.0, 2 * star)

    def _build_figure8(self):
        # Chenciner & Montgomery (2000): three equal masses chasing each other
        # around one figure-8. Published for G = m = 1, rescaled to pixels.
        mass, scale = 1500.0, 150.0
        speed = math.sqrt(G * mass / scale)
        p = np.array([0.97000436, -0.24308753]) * scale
        v = np.array([-0.93240737, -0.86473146]) * speed
        self.add_body(mass, CENTER + p, -v / 2)
        self.add_body(mass, CENTER - p, -v / 2)
        self.add_body(mass, CENTER, v)

    def _build_galaxy(self):
        core, intruder = 2000.0, 500.0
        self.add_body(core, CENTER, (0, 0), STAR_COLOR)
        self.add_body(intruder, CENTER + np.array([260.0, -170.0]), (-55, 75),
                      (255, 170, 140))

        # sqrt() of a uniform variable spreads tracers evenly over the disc.
        r = np.sqrt(np.random.uniform(40.0 ** 2, 150.0 ** 2, TRACER_COUNT))
        angle = np.random.uniform(0, 2 * np.pi, TRACER_COUNT)
        direction = np.column_stack([np.cos(angle), np.sin(angle)])
        tangent = np.column_stack([-direction[:, 1], direction[:, 0]])
        self.tracer_pos = CENTER + direction * r[:, None]
        self.tracer_vel = tangent * circular_speed(core, r)[:, None]

    def _build_empty(self):
        pass


PRESETS = {
    "solar": GravitySystem._build_solar,
    "binary": GravitySystem._build_binary,
    "figure8": GravitySystem._build_figure8,
    "galaxy": GravitySystem._build_galaxy,
    "empty": GravitySystem._build_empty,
}
