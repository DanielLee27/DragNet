"""Tests for the SYNTHETIC error dataset generator.

They need the cached CelesTrak space-weather file (data/raw/SW-All.csv).
"""

import numpy as np
import pandas as pd
import pytest

from dragnet import schema, spaceweather, synthetic


@pytest.fixture(scope="module")
def data():
    return synthetic.generate()


def test_columns_match_the_shared_schema_exactly(data):
    assert list(data.columns) == schema.ALL_COLUMNS


def test_every_row_is_labelled_synthetic(data):
    assert (data["data_kind"] == "synthetic").all()


def test_no_missing_values(data):
    assert not data.isna().any().any()


def test_generation_is_deterministic(data):
    again = synthetic.generate()
    pd.testing.assert_frame_equal(data, again)


def test_satellites_ids_and_horizons(data):
    assert set(data["satellite"]) == set(schema.SATELLITES)
    for key, sat in schema.SATELLITES.items():
        assert (data.loc[data["satellite"] == key, "norad_id"] == sat.norad_id).all()
    assert sorted(data["horizon_h"].unique()) == list(schema.HORIZONS_H)
    # Every epoch has all eight horizons.
    assert (data.groupby(["satellite", "t0"]).size() == len(schema.HORIZONS_H)).all()


def test_t_pred_is_t0_plus_horizon(data):
    expected = data["t0"] + pd.to_timedelta(data["horizon_h"], unit="h")
    assert (data["t_pred"] == expected).all()


def test_grace_fo_starts_after_its_launch_and_swarm_in_2014(data):
    first = data.groupby("satellite")["t0"].min()
    assert first["grace_fo_1"] >= pd.Timestamp("2018-05-22")  # launch day
    assert first["swarm_a"].year == 2014
    assert data["t0"].max() < synthetic.EPOCH_END


def test_about_one_to_two_epochs_per_day(data):
    for _, group in data[data["horizon_h"] == 0.0].groupby("satellite"):
        gaps_h = group["t0"].sort_values().diff().dropna().dt.total_seconds() / 3600.0
        assert gaps_h.min() >= 12.0
        assert gaps_h.max() <= 24.0


def test_window_features_agree_with_spaceweather_summarize_window(data):
    """The fast vectorised window summaries must equal the reference implementation."""
    sw = spaceweather.load_3hourly()
    sample = data.sample(60, random_state=0)
    for row in sample.itertuples():
        forecast = spaceweather.summarize_window(sw, row.t0, row.t_pred)
        for name in schema.SW_FEATURES:
            assert getattr(row, name) == pytest.approx(forecast[name]), name
        lookback_start = row.t0 - pd.Timedelta(hours=schema.PRE_WINDOW_H)
        lookback = spaceweather.summarize_window(sw, lookback_start, row.t0)
        assert row.pre_ap_mean == pytest.approx(lookback["ap_mean"])
        assert row.pre_ap_max == pytest.approx(lookback["ap_max"])
        assert row.pre_f107_mean == pytest.approx(lookback["f107_mean"])


def test_altitude_is_consistent_with_mean_motion(data):
    """Kepler's third law: a^3 n^2 = mu."""
    n_rad_s = data["mean_motion_rev_day"] * 2 * np.pi / 86400.0
    semi_major_km = (synthetic.MU_KM3_S2 / n_rad_s**2) ** (1 / 3)
    assert np.allclose(semi_major_km - synthetic.EARTH_RADIUS_KM, data["altitude_km"], atol=1e-6)


def test_error_magnitudes_are_plausible_for_leo_tles(data):
    clean = data[~data["maneuver_flag"]]
    at_epoch = clean.loc[clean["horizon_h"] == 0.0, "err_t_km"].abs()
    at_week = clean.loc[clean["horizon_h"] == 168.0, "err_t_km"].abs()
    assert 0.2 < at_epoch.median() < 2.0  # ~km level at epoch
    assert 1.0 < at_week.median() < 30.0  # km to tens of km at 7 days
    assert at_week.median() > 2 * at_epoch.median()  # grows with horizon
    # Along-track dominates the other two components at long horizons.
    week = clean[clean["horizon_h"] == 168.0]
    assert week["err_t_km"].abs().median() > 5 * week["err_r_km"].abs().median()
    assert week["err_t_km"].abs().median() > 3 * week["err_n_km"].abs().median()


def test_noise_is_heteroscedastic(data):
    """Spread grows with horizon and with geomagnetic activity."""
    clean = data[~data["maneuver_flag"]]
    spread = clean.groupby("horizon_h")["err_t_km"].std()
    assert spread[168.0] > spread[72.0] > spread[24.0]
    week = clean[clean["horizon_h"] == 168.0]
    assert week.loc[week["kp_max"] >= 7, "err_t_km"].std() > 2 * week.loc[week["kp_max"] < 5, "err_t_km"].std()


def test_may_2024_storm_makes_sgp4_fall_behind(data):
    """A TLE issued just before the G5 storm: true drag jumps, SGP4 lags (negative error)."""
    rows = data[(data["satellite"] == "swarm_a") & (data["horizon_h"] == 168.0) & ~data["maneuver_flag"]]
    before_storm = rows[(rows["t0"] >= "2024-05-08") & (rows["t0"] < "2024-05-10")]
    assert len(before_storm) >= 1
    assert (before_storm["kp_max"] >= 8.5).all()
    assert (before_storm["err_t_km"] < -15.0).all()


def test_maneuvers_are_rare_flagged_and_only_after_the_burn(data):
    share = data["maneuver_flag"].mean()
    assert 0.0 < share < 0.01
    assert not data.loc[data["horizon_h"] == 0.0, "maneuver_flag"].any()
    # Once flagged at some horizon, an epoch stays flagged at all later horizons.
    ordered = data.sort_values(["satellite", "t0", "horizon_h"])
    flags = ordered.groupby(["satellite", "t0"])["maneuver_flag"]
    assert (flags.apply(lambda f: f.astype(int).diff().fillna(0).min()) >= 0).all()


def test_drag_integrals_are_exact_for_constant_acceleration():
    accel = np.full(10, 2.0)  # km/h^2 on a 3 h grid
    first, second = synthetic.cumulative_integrals(accel)
    velocity, position = synthetic.integrals_at(np.array([0.0, 4.5, 10.0]), accel, first, second)
    assert np.allclose(velocity, [0.0, 9.0, 20.0])  # v = a t
    assert np.allclose(position, [0.0, 20.25, 100.0])  # s = a t^2 / 2


def test_data_card_says_synthetic(data):
    card = synthetic.data_card(data)
    assert "SYNTHETIC" in card.splitlines()[0]
    assert "Limitations" in card
