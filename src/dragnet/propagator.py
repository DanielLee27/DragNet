"""Level 2: a small orbit integrator written in PyTorch.

What it does
------------
Solves the equation of motion of a satellite,

    r'' = a_two_body(r) + a_J2(r) + a_drag(r, v, t)

by turning it into a first-order system  y' = f(t, y)  with the state
y = (r, v) (6 numbers) and stepping it forward with classical Runge-Kutta 4.

Why PyTorch instead of numpy or scipy?
--------------------------------------
Every operation here is a torch operation, so torch records the whole
calculation: thousands of RK4 steps become one long chain of additions and
multiplications. Calling .backward() on any number computed from the final
trajectory then gives its derivative with respect to anything that went in,
including the weights of a neural network sitting inside the drag term. That
is what "differentiating through the ODE solver" means, and it is how
neural_drag.py trains a density correction from position data alone.

Units and frame
---------------
km, km/s, seconds. The frame is inertial (non-rotating), z along the Earth's
rotation axis. The atmosphere rotates with the Earth, which is why drag uses
the velocity RELATIVE to the air: v_rel = v - omega x r.

Everything is float64. Drag moves a satellite by metres over a few hours on
an orbit 7000 km in radius, so float32 (7 significant digits) would lose it.

What is deliberately missing
----------------------------
Gravity here is two-body + J2 only. The real field has thousands of further
terms whose accelerations (about 1e-5 to 1e-4 m/s^2) are 100 to 1000 times
LARGER than drag (about 1e-7 m/s^2 at 450 km). So this integrator cannot be
fitted to real precise orbits yet: the gravity it leaves out would swamp the
drag signal. It is correct for what it models (see tests/test_propagator.py)
and is used here for a "twin experiment" where the truth is simulated with
the same physics.
"""

from __future__ import annotations

from typing import Callable

import torch

DTYPE = torch.float64

MU_KM3_S2 = 398600.4418  # Earth's gravitational parameter (EGM96 / WGS-84)
EARTH_RADIUS_KM = 6378.137  # equatorial radius
J2 = 1.08262668e-3  # oblateness coefficient
EARTH_ROTATION_RAD_S = 7.292115e-5

# A density function takes (r_km, t_s) and returns density in kg/m^3.
DensityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# --------------------------------------------------------------------------
# Accelerations. r and v have shape (..., 3); the result has the same shape.
# --------------------------------------------------------------------------
def accel_two_body(r: torch.Tensor) -> torch.Tensor:
    """Point-mass gravity: a = -mu r / |r|^3."""
    distance = torch.linalg.norm(r, dim=-1, keepdim=True)
    return -MU_KM3_S2 * r / distance**3


def accel_j2(r: torch.Tensor) -> torch.Tensor:
    """Extra gravity from the Earth's equatorial bulge (the J2 term).

    It is the gradient of the J2 potential (see j2_potential below):
        a_x = -k x (1 - 5 z^2/r^2) / r^5
        a_y = -k y (1 - 5 z^2/r^2) / r^5
        a_z = -k z (3 - 5 z^2/r^2) / r^5,     k = (3/2) J2 mu R_earth^2.
    """
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    r2 = x**2 + y**2 + z**2
    k = 1.5 * J2 * MU_KM3_S2 * EARTH_RADIUS_KM**2
    common = -k / r2**2.5
    z_ratio = 5.0 * z**2 / r2
    return torch.stack(
        [common * x * (1.0 - z_ratio), common * y * (1.0 - z_ratio), common * z * (3.0 - z_ratio)],
        dim=-1,
    )


def accel_drag(r: torch.Tensor, v: torch.Tensor, density_kg_m3: torch.Tensor,
               ballistic_m2_kg: float | torch.Tensor) -> torch.Tensor:
    """Atmospheric drag: a = -1/2 * rho * (C_D A / m) * |v_rel| * v_rel.

    Units: rho [kg/m^3] times the ballistic coefficient [m^2/kg] is 1/m.
    Multiplying by 1000 makes it 1/km, so with v in km/s the result is km/s^2.
    """
    omega = torch.tensor([0.0, 0.0, EARTH_ROTATION_RAD_S], dtype=r.dtype)
    v_rel = v - torch.linalg.cross(omega.expand_as(r), r, dim=-1)  # air co-rotates with Earth
    speed = torch.linalg.norm(v_rel, dim=-1, keepdim=True)
    per_km = (density_kg_m3 * ballistic_m2_kg * 1000.0).unsqueeze(-1)
    return -0.5 * per_km * speed * v_rel


# --------------------------------------------------------------------------
# The ODE right-hand side and the RK4 solver
# --------------------------------------------------------------------------
def make_dynamics(use_j2: bool = True, density_fn: DensityFn | None = None,
                  ballistic_m2_kg: float | torch.Tensor = 0.0):
    """Build f(t, y) for the chosen force model. y = (r, v), shape (..., 6)."""

    def dynamics(t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        r, v = state[..., :3], state[..., 3:]
        acceleration = accel_two_body(r)
        if use_j2:
            acceleration = acceleration + accel_j2(r)
        if density_fn is not None:
            acceleration = acceleration + accel_drag(r, v, density_fn(r, t), ballistic_m2_kg)
        # y' = (r', v') = (v, a)
        return torch.cat([v, acceleration], dim=-1)

    return dynamics


def rk4_step(dynamics, t: torch.Tensor, state: torch.Tensor, dt: float) -> torch.Tensor:
    """One classical Runge-Kutta 4 step of size dt.

    Four slope evaluations (start, two at the midpoint, end) combined with
    weights 1, 2, 2, 1. The error of one step is proportional to dt^5.
    """
    k1 = dynamics(t, state)
    k2 = dynamics(t + 0.5 * dt, state + 0.5 * dt * k1)
    k3 = dynamics(t + 0.5 * dt, state + 0.5 * dt * k2)
    k4 = dynamics(t + dt, state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def propagate(dynamics, state0: torch.Tensor, dt: float, n_steps: int,
              t0: float = 0.0) -> torch.Tensor:
    """Integrate n_steps of size dt. Returns states of shape (n_steps + 1, ..., 6).

    Index 0 is the initial state. `state0` may be one state (6,) or a batch of
    states (n_arcs, 6); a batch is integrated in parallel.
    """
    t = torch.tensor(t0, dtype=state0.dtype)
    state = state0
    states = [state]
    for _ in range(n_steps):
        state = rk4_step(dynamics, t, state, dt)
        t = t + dt
        states.append(state)
    return torch.stack(states, dim=0)


# --------------------------------------------------------------------------
# Helpers used by the tests and by neural_drag.py
# --------------------------------------------------------------------------
def circular_orbit_state(altitude_km: float, inclination_deg: float) -> torch.Tensor:
    """State (r, v) of a circular orbit, starting on the x axis at the equator.

    The speed is the two-body circular speed sqrt(mu / a). With J2 switched on
    the orbit is then only nearly circular, which is fine for our purposes.
    """
    a = EARTH_RADIUS_KM + altitude_km
    speed = (MU_KM3_S2 / a) ** 0.5
    inclination = torch.deg2rad(torch.tensor(inclination_deg, dtype=DTYPE))
    zero = torch.tensor(0.0, dtype=DTYPE)
    return torch.stack([
        torch.tensor(a, dtype=DTYPE), zero, zero,
        zero, speed * torch.cos(inclination), speed * torch.sin(inclination),
    ])


def j2_potential(r: torch.Tensor) -> torch.Tensor:
    """J2 part of the potential energy per unit mass [km^2/s^2]."""
    distance = torch.linalg.norm(r, dim=-1)
    sin_lat = r[..., 2] / distance
    return MU_KM3_S2 * J2 * EARTH_RADIUS_KM**2 * (3.0 * sin_lat**2 - 1.0) / (2.0 * distance**3)


def specific_energy(state: torch.Tensor, include_j2: bool = True) -> torch.Tensor:
    """Kinetic + potential energy per unit mass. Constant when there is no drag."""
    r, v = state[..., :3], state[..., 3:]
    energy = 0.5 * (v**2).sum(dim=-1) - MU_KM3_S2 / torch.linalg.norm(r, dim=-1)
    if include_j2:
        energy = energy + j2_potential(r)
    return energy


def raan_rad(state: torch.Tensor) -> torch.Tensor:
    """Right ascension of the ascending node, from the angular momentum h = r x v.

    The node line is where the orbit plane cuts the equator; it points along
    z x h = (-h_y, h_x, 0), so its angle from the x axis is atan2(h_x, -h_y).
    """
    h = torch.linalg.cross(state[..., :3], state[..., 3:], dim=-1)
    return torch.atan2(h[..., 0], -h[..., 1])


def j2_nodal_rate_rad_s(altitude_km: float, inclination_deg: float) -> float:
    """Textbook average drift of the node for a circular orbit:
    dOmega/dt = -(3/2) J2 n (R_earth / a)^2 cos(i)."""
    import math

    a = EARTH_RADIUS_KM + altitude_km
    n = math.sqrt(MU_KM3_S2 / a**3)
    return -1.5 * J2 * n * (EARTH_RADIUS_KM / a) ** 2 * math.cos(math.radians(inclination_deg))
