"""Tests of the learned density correction (twin experiment, simulated truth)."""

import torch

from dragnet import neural_drag as nd
from dragnet import propagator as prop


def test_untrained_network_is_no_correction():
    """Zero-initialised last layer: the factor exp(f_NN) starts at exactly 1."""
    model = nd.DensityCorrection()
    ap = torch.tensor([3.0, 50.0, 300.0], dtype=prop.DTYPE)
    f107 = torch.tensor([70.0, 150.0, 240.0], dtype=prop.DTYPE)
    assert torch.equal(torch.exp(model(ap, f107)), torch.ones(3, dtype=prop.DTYPE))


def test_baseline_density_halves_roughly_every_42_km():
    """exp(-h/H) with H = 60 km falls by e over 60 km."""
    low = torch.tensor([prop.EARTH_RADIUS_KM + 450.0, 0.0, 0.0], dtype=prop.DTYPE)
    high = torch.tensor([prop.EARTH_RADIUS_KM + 510.0, 0.0, 0.0], dtype=prop.DTYPE)
    ratio = (nd.exponential_density(low) / nd.exponential_density(high)).item()
    assert abs(ratio - torch.e) < 1e-9
    assert abs(nd.exponential_density(low).item() - nd.RHO_REF_KG_M3) < 1e-20


def test_drag_effect_is_visible_above_the_noise():
    """The signal being fitted: metres of displacement, far above 0.1 m noise."""
    state0, ap, f107, _ = nd.make_twin_data(n_arcs=4)
    with torch.no_grad():
        with_true = nd.simulate(nd.true_log_factor, state0, ap, f107)
        with_plain = nd.simulate(lambda ap, f107: torch.zeros_like(ap), state0, ap, f107)
    difference_m = torch.linalg.norm(with_true[-1] - with_plain[-1], dim=-1) * 1000.0
    assert difference_m.max().item() > 10 * nd.NOISE_M


def test_training_recovers_the_true_density_factor():
    """A short training run must move the learned factor close to the truth."""
    torch.manual_seed(0)
    state0, ap, f107, observed = nd.make_twin_data(n_arcs=12, n_steps=95)  # one orbit: fast
    model = nd.DensityCorrection()
    losses = nd.train(model, state0, ap, f107, observed, n_iterations=40, learning_rate=0.05, verbose=False)

    assert losses[-1] < 0.05 * losses[0]  # misfit fell by more than 20x

    with torch.no_grad():
        learned = torch.exp(model(ap, f107))
        true = torch.exp(nd.true_log_factor(ap, f107))
    untrained_error = ((1.0 - true).abs() / true).mean().item()
    trained_error = ((learned - true).abs() / true).mean().item()
    assert trained_error < 0.25 * untrained_error
