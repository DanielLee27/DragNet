"""Tests for coverage, the conformal sigma scale, the out-of-range flag,
and (at the end) the structure of the exported app data."""

import copy

import numpy as np
import pandas as pd
import pytest

from dragnet import calibrate, export_app_data, schema


# --- coverage --------------------------------------------------------------
def test_coverage_counts_by_hand():
    error = np.array([0.0, 0.9, -1.5, 2.5])
    mean = np.zeros(4)
    sigma = np.ones(4)
    assert calibrate.coverage(error, mean, sigma, 1.0) == 0.5  # 0.0 and 0.9
    assert calibrate.coverage(error, mean, sigma, 2.0) == 0.75  # plus -1.5


def test_coverage_of_a_perfect_gaussian_is_68_and_95_percent():
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.5, 5.0, 200_000)
    error = sigma * rng.standard_normal(200_000)
    assert calibrate.coverage(error, 0.0, sigma, 1.0) == pytest.approx(0.6827, abs=0.005)
    assert calibrate.coverage(error, 0.0, sigma, 2.0) == pytest.approx(0.9545, abs=0.005)


# --- conformal scale -----------------------------------------------------
def test_conformal_quantile_by_hand():
    # 9 scores, level 0.68: rank = ceil(10 * 0.68) = 7 -> the 7th smallest.
    scores = np.array([9, 1, 8, 2, 7, 3, 6, 4, 5], dtype=float)
    assert calibrate.conformal_quantile(scores, 0.68) == 7.0
    # A level so high the rank would exceed n falls back to the largest score.
    assert calibrate.conformal_quantile(scores, 0.999) == 9.0


def test_sigma_scale_fixes_an_overconfident_model_per_horizon():
    """Sigma too small by 2x at one horizon, too large by 2x at another."""
    rng = np.random.default_rng(1)
    n = 20_000
    horizons = np.repeat([24.0, 168.0], n)
    true_sigma = np.repeat([1.0, 10.0], n)
    error = true_sigma * rng.standard_normal(2 * n)
    claimed_sigma = np.concatenate([np.full(n, 0.5), np.full(n, 20.0)])
    mean = np.zeros(2 * n)

    assert calibrate.coverage(error[:n], 0.0, claimed_sigma[:n], 1.0) < 0.45  # over-confident before

    scale = calibrate.fit_sigma_scale(error, mean, claimed_sigma, horizons)
    assert scale[24.0] == pytest.approx(2.0, rel=0.03)
    assert scale[168.0] == pytest.approx(0.5, rel=0.03)

    fixed = calibrate.apply_sigma_scale(claimed_sigma, horizons, scale)
    for part in [slice(0, n), slice(n, 2 * n)]:
        assert calibrate.coverage(error[part], 0.0, fixed[part], 1.0) == pytest.approx(0.6827, abs=0.002)
        assert calibrate.coverage(error[part], 0.0, fixed[part], 2.0) == pytest.approx(0.9545, abs=0.01)


def test_scale_fitted_on_validation_transfers_to_fresh_data_from_the_same_source():
    rng = np.random.default_rng(2)
    horizons = np.full(5000, 72.0)
    val_error, new_error = 3.0 * rng.standard_normal(5000), 3.0 * rng.standard_normal(5000)
    claimed = np.ones(5000)
    scale = calibrate.fit_sigma_scale(val_error, 0.0 * val_error, claimed, horizons)
    fixed = calibrate.apply_sigma_scale(claimed, horizons, scale)
    assert calibrate.coverage(new_error, 0.0, fixed, 1.0) == pytest.approx(0.6827, abs=0.03)


# --- out-of-range flag -----------------------------------------------------
def sw_rows(**overrides) -> pd.DataFrame:
    base = {name: [10.0, 20.0, 30.0] for name in calibrate.RANGE_COLUMNS}
    base.update(overrides)
    return pd.DataFrame(base)


def test_range_columns_are_the_space_weather_inputs():
    assert "kp_max" in calibrate.RANGE_COLUMNS and "pre_f107_mean" in calibrate.RANGE_COLUMNS
    assert "storm" not in calibrate.RANGE_COLUMNS
    assert set(calibrate.RANGE_COLUMNS) <= set(schema.FEATURE_COLUMNS)


def test_out_of_range_flag():
    input_range = calibrate.fit_input_range(sw_rows())
    assert input_range["ap_max"] == [10.0, 30.0]
    # Training rows themselves are never flagged (the range includes its ends).
    assert not calibrate.out_of_range(sw_rows(), input_range).any()
    # One input too high in row 0, one too low in row 2; row 1 untouched.
    new = sw_rows(ap_max=[400.0, 20.0, 30.0], f107_mean=[10.0, 20.0, 5.0])
    assert list(calibrate.out_of_range(new, input_range)) == [True, False, True]
    counts = calibrate.out_of_range_columns(new, input_range)
    assert counts["ap_max"] == 1 and counts["f107_mean"] == 1 and counts["kp_max"] == 0


# --- coverage table --------------------------------------------------------
def test_coverage_table_has_one_line_per_regime_and_horizon():
    rng = np.random.default_rng(3)
    n = 4000
    predictions = pd.DataFrame(
        {
            "horizon_h": rng.choice([24.0, 168.0], n),
            "storm": rng.integers(0, 2, n).astype(float),
            "err_t_km": rng.standard_normal(n),
            "pred_dragnet": np.zeros(n),
            "sigma_raw": np.full(n, 0.5),
            "sigma": np.ones(n),
        }
    )
    table = calibrate.coverage_table(predictions, "val")
    assert len(table) == 3 * 2  # all / quiet / storm  x  two horizons
    everything = table[table["regime"] == "all"]
    assert everything["n"].sum() == n
    assert (table["cov_1sigma_raw"] < table["cov_1sigma"]).all()  # raw sigma was too small
    assert table["cov_1sigma"].between(0.62, 0.74).all()


# --- exported app data -----------------------------------------------------
def tiny_export() -> dict:
    """The smallest object that follows the app's schema."""
    case = {
        "id": "swarm_a_20240509T000000", "satellite": "swarm_a", "t0": "2024-05-09T00:00:00Z",
        "split": "test", "regime": "storm", "featured": True, "title": "example",
        "horizons_h": [0.0, 24.0], "sgp4_err_km": [0.5, -3.0],
        "pred": {"dragnet": {"mean": [0.1, -2.0], "sigma": [0.7, 1.5]},
                 "gbt": {"mean": [0.0, -1.0]}, "mean": {"mean": [0.2, 0.1]}},
        "sw": {"ap_mean": 50.0, "ap_max": 400.0, "kp_max": 9.0, "f107_mean": 200.0},
        "ood": True,
    }
    cases = []
    for i in range(3):
        one = copy.deepcopy(case)
        one["id"] = f"case_{i}"
        cases.append(one)
    return {
        "meta": {
            "generated_utc": "2026-12-01T00:00:00Z", "data_kind": "synthetic",
            "note": "SYNTHETIC DATA - simulated errors",
            "satellites": [{"key": "swarm_a", "name": "Swarm A", "norad_id": 39452, "role": "train"}],
            "horizons_h": [0.0, 24.0],
            "splits": {"train": ["a", "b"], "val": ["b", "c"], "test": ["c", "d"]},
            "models": [{"key": k, "label": k} for k in ["sgp4", "mean", "gbt", "dragnet"]],
            "storm_definition": "Kp >= 5",
        },
        "spaceweather": {"dates": ["2024-05-09"], "f107": [200.0], "f107_81": [180.0], "ap_avg": [50.0], "kp_max": [9.0]},
        "summary": [{"split": "test", "regime": "all", "model": "sgp4", "horizon_h": 24.0, "n": 3,
                     "median_abs_km": 1.0, "p90_abs_km": 2.0, "rmse_km": 1.5}],
        "coverage": [{"split": "test", "regime": "all", "horizon_h": 24.0, "n": 3,
                      "cov_1sigma_raw": 0.6, "cov_2sigma_raw": 0.9, "cov_1sigma": 0.68, "cov_2sigma": 0.95}],
        "cases": cases,
    }


def test_validate_export_accepts_a_correct_object():
    export_app_data.validate_export(tiny_export())


def test_validate_export_rejects_broken_objects():
    wrong_length = tiny_export()
    wrong_length["cases"][0]["sgp4_err_km"] = [0.5]
    with pytest.raises(AssertionError):
        export_app_data.validate_export(wrong_length)

    unlabelled = tiny_export()
    unlabelled["meta"]["note"] = "results"  # synthetic data without the SYNTHETIC label
    with pytest.raises(AssertionError):
        export_app_data.validate_export(unlabelled)

    with_nan = tiny_export()
    with_nan["summary"][0]["rmse_km"] = float("nan")  # NaN is not valid JSON
    with pytest.raises(ValueError):
        export_app_data.validate_export(with_nan)


def test_clean_number_turns_nan_and_infinity_into_null():
    assert export_app_data.clean_number(float("nan")) is None
    assert export_app_data.clean_number(float("inf")) is None
    assert export_app_data.clean_number(1.23456) == 1.235


def test_js_file_round_trip(tmp_path):
    path = tmp_path / "dragnet_data.js"
    export_app_data.write_js(tiny_export(), path)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("window.DRAGNET_DATA = {") and text.endswith("};\n")
    assert export_app_data.read_js(path) == tiny_export()


def test_real_export_file_is_valid_if_it_exists():
    if not export_app_data.OUTPUT_PATH.exists():
        pytest.skip("run python -m dragnet.export_app_data first")
    export = export_app_data.read_js()
    export_app_data.validate_export(export)
    assert export_app_data.OUTPUT_PATH.stat().st_size < export_app_data.MAX_FILE_BYTES
    titles = [case["title"] for case in export["cases"] if case["featured"]]
    assert any("May 2024" in title for title in titles)
