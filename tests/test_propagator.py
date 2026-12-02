"""Tests of the Level-2 integrator: is the physics it models integrated correctly?"""

import math

import numpy as np
import torch

from dragnet import propagator as prop

DT_S = 10.0
ONE_DAY_STEPS = 8640  # 86400 s / 10 s


def test_two_body_circular_orbit_closes_after_one_period():
    """Without perturbations a circular orbit returns to its starting point."""
    state0 = prop.circular_orbit_state(500.0, 60.0)
    a = prop.EARTH_RADIUS_KM + 500.0
    period_s = 2.0 * math.pi * math.sqrt(a**3 / prop.MU_KM3_S2)
    n_steps = 600
    states = prop.propagate(prop.make_dynamics(use_j2=False), state0, period_s / n_steps, n_steps)
    miss_km = torch.linalg.norm(states[-1, :3] - state0[:3]).item()
    assert miss_km < 1e-4  # under 10 cm after 42,000 km of travel


def test_energy_is_conserved_without_drag():
    """Two-body + J2 is a conservative force: total energy must stay constant."""
    state0 = prop.circular_orbit_state(500.0, 60.0)
    states = prop.propagate(prop.make_dynamics(use_j2=True), state0, DT_S, ONE_DAY_STEPS)
    energy = prop.specific_energy(states, include_j2=True)
    relative_drift = ((energy - energy[0]).abs().max() / energy[0].abs()).item()
    assert relative_drift < 1e-9


def test_j2_nodal_precession_matches_analytic_rate():
    """The orbit plane must rotate at the textbook J2 rate (within 1 %)."""
    altitude_km, inclination_deg = 500.0, 60.0
    state0 = prop.circular_orbit_state(altitude_km, inclination_deg)
    states = prop.propagate(prop.make_dynamics(use_j2=True), state0, DT_S, ONE_DAY_STEPS)

    # The node wobbles once per orbit on top of a steady drift, so fit a
    # straight line through the whole day instead of using the end points.
    raan = np.unwrap(prop.raan_rad(states).numpy())
    time_s = np.arange(len(raan)) * DT_S
    measured_rate = np.polyfit(time_s, raan, 1)[0]

    expected_rate = prop.j2_nodal_rate_rad_s(altitude_km, inclination_deg)
    assert expected_rate < 0  # prograde orbit: node drifts westwards
    assert abs(measured_rate - expected_rate) / abs(expected_rate) < 0.01


def test_drag_removes_energy_and_opposes_relative_velocity():
    state0 = prop.circular_orbit_state(450.0, 87.4)

    def constant_density(r, t):
        return torch.full(r.shape[:-1], 1e-12, dtype=r.dtype)

    # Direction: opposite to the velocity relative to the co-rotating air.
    r, v = state0[:3], state0[3:]
    drag = prop.accel_drag(r, v, constant_density(r, None), 0.004)
    omega = torch.tensor([0.0, 0.0, prop.EARTH_ROTATION_RAD_S], dtype=prop.DTYPE)
    v_rel = v - torch.linalg.cross(omega, r)
    cosine = torch.dot(drag, v_rel) / (torch.linalg.norm(drag) * torch.linalg.norm(v_rel))
    assert abs(cosine.item() + 1.0) < 1e-12

    # Size: 1/2 * rho * B * v^2 with v ~ 7.4 km/s relative -> about 1e-7 m/s^2.
    drag_m_s2 = torch.linalg.norm(drag).item() * 1000.0
    assert 0.5e-7 < drag_m_s2 < 2e-7

    # Energy must fall steadily.
    dynamics = prop.make_dynamics(use_j2=True, density_fn=constant_density, ballistic_m2_kg=0.004)
    states = prop.propagate(dynamics, state0, 30.0, 400)
    energy = prop.specific_energy(states)
    assert energy[-1] < energy[0]
    assert (energy[1:] <= energy[:-1] + 1e-12).all()


def test_batch_gives_same_answer_as_single():
    """Integrating several arcs at once must equal integrating them one by one."""
    a = prop.circular_orbit_state(450.0, 87.4)
    b = prop.circular_orbit_state(510.0, 87.7)
    dynamics = prop.make_dynamics(use_j2=True)
    together = prop.propagate(dynamics, torch.stack([a, b]), 30.0, 50)
    alone = prop.propagate(dynamics, b, 30.0, 50)
    assert torch.allclose(together[:, 1], alone, rtol=0, atol=1e-9)


def test_gradient_flows_through_the_integrator():
    """d(final position)/d(density scale) must exist and have the right sign."""
    log_scale = torch.zeros((), dtype=prop.DTYPE, requires_grad=True)

    def density(r, t):
        return 1e-12 * torch.exp(log_scale) * torch.ones(r.shape[:-1], dtype=r.dtype)

    dynamics = prop.make_dynamics(use_j2=True, density_fn=density, ballistic_m2_kg=0.004)
    states = prop.propagate(dynamics, prop.circular_orbit_state(450.0, 87.4), 60.0, 95)
    final_energy = prop.specific_energy(states[-1])
    final_energy.backward()
    assert log_scale.grad is not None
    assert log_scale.grad.item() < 0  # more density -> less energy
