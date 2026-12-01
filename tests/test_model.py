"""Tests for the heteroscedastic MLP, its loss and its scalers."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from dragnet import schema, train
from dragnet.model import (
    NETWORK_INPUTS,
    DragTargetScaler,
    FeatureScaler,
    HeteroscedasticMLP,
    HorizonTargetScaler,
    gaussian_nll,
    sgp4_drag_level,
)


def fake_rows(n: int, seed: int = 0) -> pd.DataFrame:
    """Random rows with every feature column and an along-track error."""
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame(
        {
            "horizon_h": rng.choice(schema.HORIZONS_H, n),
            "mean_motion_rev_day": rng.uniform(15.2, 15.4, n),
            "eccentricity": rng.uniform(0.0, 0.002, n),
            "inclination_deg": rng.uniform(87.0, 89.0, n),
            "bstar": rng.uniform(1e-5, 2e-4, n),
            "altitude_km": rng.uniform(450.0, 500.0, n),
            "ap_mean": rng.uniform(0.0, 100.0, n),
            "ap_max": rng.uniform(0.0, 300.0, n),
            "kp_max": rng.uniform(0.0, 9.0, n),
            "f107_mean": rng.uniform(70.0, 250.0, n),
            "f107_81_mean": rng.uniform(70.0, 200.0, n),
            "storm": rng.integers(0, 2, n).astype(float),
            "pre_ap_mean": rng.uniform(0.0, 60.0, n),
            "pre_ap_max": rng.uniform(0.0, 200.0, n),
            "pre_f107_mean": rng.uniform(70.0, 250.0, n),
        }
    )
    rows["err_t_km"] = rng.standard_normal(n) * (1.0 + rows["horizon_h"] / 24.0)
    return rows


# --- network ---------------------------------------------------------------
def test_output_shapes():
    model = HeteroscedasticMLP(n_features=len(NETWORK_INPUTS))
    mean, log_var = model(torch.randn(7, len(NETWORK_INPUTS)))
    assert mean.shape == (7,)
    assert log_var.shape == (7,)


def test_variance_is_always_positive_and_finite():
    torch.manual_seed(0)
    model = HeteroscedasticMLP(n_features=len(NETWORK_INPUTS))
    wild_inputs = torch.randn(500, len(NETWORK_INPUTS)) * 1000.0  # absurdly large inputs
    _, log_var = model(wild_inputs)
    variance = torch.exp(log_var)
    assert torch.all(variance > 0)
    assert torch.all(torch.isfinite(variance))


# --- loss ----------------------------------------------------------------
def test_nll_matches_hand_computed_value():
    # One row: mean 1, variance 4 (sigma 2), target 3.
    #   0.5 * [ ln 4 + (3 - 1)^2 / 4 + ln(2 pi) ] = 0.5 * [1.386294 + 1 + 1.837877] = 2.112086
    loss = gaussian_nll(torch.tensor([1.0]), torch.tensor([math.log(4.0)]), torch.tensor([3.0]))
    assert loss.item() == pytest.approx(2.112086, abs=1e-5)


def test_nll_is_the_mean_over_rows_and_matches_torch():
    mean = torch.tensor([0.0, 1.0, -2.0])
    variance = torch.tensor([1.0, 4.0, 0.25])
    target = torch.tensor([0.5, 3.0, -2.0])
    ours = gaussian_nll(mean, torch.log(variance), target)
    # Row by row with the textbook formula.
    by_hand = [0.5 * (math.log(v) + (y - m) ** 2 / v + math.log(2 * math.pi))
               for m, v, y in zip(mean.tolist(), variance.tolist(), target.tolist())]
    assert ours.item() == pytest.approx(sum(by_hand) / 3, abs=1e-6)
    # And with torch's own Gaussian log-density.
    reference = -torch.distributions.Normal(mean, variance.sqrt()).log_prob(target).mean()
    assert ours.item() == pytest.approx(reference.item(), abs=1e-6)


def test_nll_is_smallest_at_the_true_variance():
    # For a fixed squared error of 4, the NLL as a function of variance is minimal at variance = 4.
    target, mean = torch.tensor([2.0]), torch.tensor([0.0])
    at_truth = gaussian_nll(mean, torch.tensor([math.log(4.0)]), target)
    assert at_truth < gaussian_nll(mean, torch.tensor([math.log(1.0)]), target)
    assert at_truth < gaussian_nll(mean, torch.tensor([math.log(16.0)]), target)


def test_tiny_overfit_loss_decreases_and_learns_the_noise_level():
    """Noise is 10x larger when x > 0; the network should learn both the mean and that."""
    torch.manual_seed(0)
    x = torch.linspace(-2, 2, 400).unsqueeze(1)
    noise_sigma = torch.where(x[:, 0] > 0, torch.tensor(1.0), torch.tensor(0.1))
    y = torch.sin(x[:, 0]) + noise_sigma * torch.randn(400)

    model = HeteroscedasticMLP(n_features=1, hidden=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(400):
        loss = gaussian_nll(*model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] - 0.5
    with torch.no_grad():
        _, log_var = model(x)
    sigma = torch.exp(0.5 * log_var)
    assert sigma[x[:, 0] > 0.5].mean() > 3 * sigma[x[:, 0] < -0.5].mean()


def test_train_model_is_deterministic_and_improves():
    rows = fake_rows(600)
    feature_scaler = FeatureScaler().fit(rows)
    target_scaler = DragTargetScaler().fit(rows)
    x, y = train.to_tensors(rows, feature_scaler, target_scaler)
    model_a, history_a = train.train_model(x, y, x, y, max_epochs=5, verbose=False)
    model_b, history_b = train.train_model(x, y, x, y, max_epochs=5, verbose=False)
    assert history_a == history_b  # same seed -> same numbers
    assert history_a[-1]["train_nll"] < history_a[0]["train_nll"]
    assert torch.equal(model_a(x)[0], model_b(x)[0])


# --- scalers -----------------------------------------------------------------
def test_feature_scaler_standardises_the_training_set():
    rows = fake_rows(2000)
    scaled = FeatureScaler().fit(rows).transform(rows)
    assert scaled.shape == (2000, len(NETWORK_INPUTS))
    assert scaled.dtype == np.float32
    assert np.allclose(scaled.mean(axis=0), 0.0, atol=1e-3)
    assert np.allclose(scaled.std(axis=0), 1.0, atol=1e-3)


def test_feature_scaler_uses_train_statistics_only():
    train_rows, other_rows = fake_rows(500, seed=1), fake_rows(500, seed=2)
    scaler = FeatureScaler().fit(train_rows)
    mean_before = scaler.mean.copy()
    scaler.transform(other_rows)  # transforming must not refit
    assert np.array_equal(scaler.mean, mean_before)


def test_network_does_not_read_the_orbit_shape_columns():
    for name in ["mean_motion_rev_day", "eccentricity", "inclination_deg", "altitude_km"]:
        assert name not in NETWORK_INPUTS
    assert set(NETWORK_INPUTS) <= set(schema.FEATURE_COLUMNS)


def test_feature_scaler_clips_to_the_training_range():
    rows = fake_rows(500)
    scaler = FeatureScaler().fit(rows)
    extreme = rows.iloc[:5].copy()
    extreme["kp_max"] = 99.0  # far beyond anything in training
    scaled = scaler.transform(extreme)
    column = NETWORK_INPUTS.index("kp_max")
    largest_seen = scaler.transform(rows)[:, column].max()
    assert np.allclose(scaled[:, column], largest_seen)


def test_feature_scaler_feeds_the_change_from_the_lookback_window():
    """Doubling both the forecast and the look-back F10.7 leaves the 'change' input alone."""
    rows = fake_rows(500)
    scaler = FeatureScaler().fit(rows)
    doubled = rows.copy()
    doubled["f107_mean"] *= 1.1
    doubled["pre_f107_mean"] *= 1.1
    column = scaler.columns.index("f107_mean")
    before = scaler._logs_and_changes(rows)[:, column]
    after = scaler._logs_and_changes(doubled)[:, column]
    assert np.allclose(before, after)


def test_feature_scaler_survives_saving_and_loading():
    rows = fake_rows(300)
    scaler = FeatureScaler().fit(rows)
    restored = FeatureScaler.from_dict(scaler.to_dict())
    assert np.array_equal(scaler.transform(rows), restored.transform(rows))


def test_horizon_target_scaler_gives_unit_rms_per_horizon():
    rows = fake_rows(4000)
    scaler = HorizonTargetScaler().fit(rows)
    rows["scaled"] = rows["err_t_km"] / scaler.scale_km(rows)
    for _, group in rows.groupby("horizon_h"):
        assert np.sqrt(np.mean(group["scaled"] ** 2)) == pytest.approx(1.0)


def test_drag_level_follows_bstar_and_altitude():
    rows = pd.DataFrame({"bstar": [1e-4, 2e-4, -1e-4, 1e-4], "altitude_km": [450.0, 450.0, 450.0, 500.0]})
    level = sgp4_drag_level(rows)
    assert level[0] == pytest.approx(1e-4)  # at the 450 km reference the shape factor is 1
    assert level[1] == pytest.approx(2 * level[0])  # proportional to B*
    assert level[2] == pytest.approx(level[0])  # sign of B* is ignored
    assert level[3] < level[0]  # higher orbit, thinner air, less drag


def test_drag_target_scaler_recovers_a_known_error_model():
    """Build errors as epoch noise + drag-proportional noise and check the fit finds both."""
    rng = np.random.default_rng(0)
    rows = fake_rows(40000)
    true_gain = {h: 1000.0 * h for h in schema.HORIZONS_H}
    drag_km = rows["horizon_h"].map(true_gain) * sgp4_drag_level(rows)
    rows["err_t_km"] = 0.7 * rng.standard_normal(len(rows)) + drag_km * rng.standard_normal(len(rows))
    scaler = DragTargetScaler().fit(rows)
    assert scaler.epoch_km == pytest.approx(0.7, rel=0.05)
    assert scaler.gain[168.0] == pytest.approx(true_gain[168.0], rel=0.05)
    assert scaler.gain[0.0] == 0.0
    scaled = rows["err_t_km"] / scaler.scale_km(rows)
    assert np.sqrt(np.mean(scaled**2)) == pytest.approx(1.0, rel=0.03)
    assert np.all(scaler.scale_km(rows) > 0)


def test_predict_km_undoes_the_target_scaling():
    rows = fake_rows(200)
    feature_scaler = FeatureScaler().fit(rows)
    target_scaler = DragTargetScaler().fit(rows)
    model = HeteroscedasticMLP(len(NETWORK_INPUTS))
    mean_km, sigma_km = train.predict_km(model, feature_scaler, target_scaler, rows)
    with torch.no_grad():
        mean, log_var = model(torch.from_numpy(feature_scaler.transform(rows)))
    scale = target_scaler.scale_km(rows)
    assert np.allclose(mean_km, mean.numpy() * scale)
    assert np.allclose(sigma_km, np.exp(0.5 * log_var.numpy()) * scale)
    assert np.all(sigma_km > 0)
