"""Is DragNet's uncertainty honest? Measure it, fix it, and flag the unknown.

Coverage
--------
If the predicted sigma is right, the true error should fall inside
mean +- 1 sigma about 68 % of the time and inside mean +- 2 sigma about 95 %
of the time. "Coverage" is the fraction that actually does. We report it per
horizon and for quiet vs storm rows.

Conformal-style adjustment (fitted on the VALIDATION block only)
----------------------------------------------------------------
For every validation row compute the score  z = |error - mean| / sigma.
If sigma were perfect, 68.27 % of the scores would be below 1. We find the
number s that 68.27 % of the validation scores are actually below, and from
then on use  s * sigma  as the 1-sigma. This is done separately per horizon,
because a network can easily be over-confident at one horizon and
under-confident at another. It is "split conformal prediction" with a
normalised score; its guarantee assumes the new data looks like the
validation data, which is NOT true across a solar cycle - so test coverage
is reported honestly rather than assumed.

Only the 1-sigma level is calibrated. The 2-sigma band is 2 * (s * sigma);
its coverage is whatever it turns out to be (heavy tails show up here).

Out-of-range flag (abstention signal)
-------------------------------------
A network asked about inputs unlike anything it trained on will still answer
confidently. So we store the min and max of every space-weather input over
the TRAINING set and flag any row where an input falls outside. A flagged
prediction means "treat with suspicion", e.g. a storm stronger than any in
the training years.

Run:  python -m dragnet.calibrate [--data path/to/errors.parquet]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from dragnet import MODELS_DIR, schema, splits, train

ONE_SIGMA_LEVEL = 0.6827  # P(|Z| < 1) for a Gaussian
TWO_SIGMA_LEVEL = 0.9545  # P(|Z| < 2)

# Space-weather inputs checked by the out-of-range flag ("storm" is a 0/1
# flag derived from kp_max, so it adds nothing).
RANGE_COLUMNS = [c for c in schema.SW_FEATURES + schema.PRE_SW_FEATURES if c != "storm"]

REGIMES = ["all", "quiet", "storm"]


def calibration_path(kind: str) -> Path:
    return MODELS_DIR / f"calibration_{kind}.json"


# -----------------------------------------------------------------------------
# Coverage
# -----------------------------------------------------------------------------
def coverage(error, mean, sigma, n_sigma: float) -> float:
    """Fraction of rows with |error - mean| <= n_sigma * sigma."""
    inside = np.abs(np.asarray(error) - np.asarray(mean)) <= n_sigma * np.asarray(sigma)
    return float(np.mean(inside))


def regime_mask(rows: pd.DataFrame, regime: str) -> np.ndarray:
    """Storm = Kp reached 5 or more inside the row's forecast window."""
    is_storm = rows["storm"].to_numpy(float) >= 0.5
    if regime == "all":
        return np.ones(len(rows), dtype=bool)
    if regime == "storm":
        return is_storm
    if regime == "quiet":
        return ~is_storm
    raise ValueError(regime)


def coverage_table(predictions: pd.DataFrame, split: str) -> pd.DataFrame:
    """Coverage per regime and horizon, before ("raw") and after calibration.

    `predictions` needs columns: horizon_h, storm, err_t_km, pred_dragnet,
    sigma_raw, sigma (calibrated).
    """
    lines = []
    for regime in REGIMES:
        subset = predictions[regime_mask(predictions, regime)]
        for horizon_h, group in subset.groupby("horizon_h"):
            error, mean = group[schema.PRIMARY_TARGET], group["pred_dragnet"]
            lines.append(
                {
                    "split": split,
                    "regime": regime,
                    "horizon_h": float(horizon_h),
                    "n": len(group),
                    "cov_1sigma_raw": coverage(error, mean, group["sigma_raw"], 1.0),
                    "cov_2sigma_raw": coverage(error, mean, group["sigma_raw"], 2.0),
                    "cov_1sigma": coverage(error, mean, group["sigma"], 1.0),
                    "cov_2sigma": coverage(error, mean, group["sigma"], 2.0),
                }
            )
    return pd.DataFrame(lines)


# -----------------------------------------------------------------------------
# Conformal-style sigma scale
# -----------------------------------------------------------------------------
def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The split-conformal quantile: the ceil((n + 1) * level)-th smallest score.

    The "+ 1" is the small-sample correction that gives conformal prediction
    its coverage guarantee; for large n it is just the ordinary quantile.
    """
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = math.ceil((len(ordered) + 1) * level)
    rank = min(max(rank, 1), len(ordered))
    return float(ordered[rank - 1])


def fit_sigma_scale(error, mean, sigma, horizons_h) -> dict[float, float]:
    """One multiplier per horizon so that 68.27 % of validation rows fall inside 1 sigma."""
    scores = np.abs(np.asarray(error) - np.asarray(mean)) / np.asarray(sigma)
    horizons_h = np.asarray(horizons_h, dtype=float)
    return {
        float(h): conformal_quantile(scores[horizons_h == h], ONE_SIGMA_LEVEL)
        for h in np.unique(horizons_h)
    }


def apply_sigma_scale(sigma, horizons_h, scale: dict[float, float]) -> np.ndarray:
    """Calibrated sigma = (multiplier for the row's horizon) * raw sigma."""
    factors = np.array([scale[float(h)] for h in np.asarray(horizons_h)])
    return np.asarray(sigma, dtype=float) * factors


# -----------------------------------------------------------------------------
# Out-of-range flag
# -----------------------------------------------------------------------------
def fit_input_range(train_rows: pd.DataFrame, columns: list[str] = RANGE_COLUMNS) -> dict[str, list[float]]:
    """Smallest and largest training value of each space-weather input."""
    return {name: [float(train_rows[name].min()), float(train_rows[name].max())] for name in columns}


def out_of_range(rows: pd.DataFrame, input_range: dict[str, list[float]]) -> np.ndarray:
    """True where ANY checked input lies outside what training covered."""
    flagged = np.zeros(len(rows), dtype=bool)
    for name, (low, high) in input_range.items():
        values = rows[name].to_numpy(float)
        flagged |= (values < low) | (values > high)
    return flagged


def out_of_range_columns(rows: pd.DataFrame, input_range: dict[str, list[float]]) -> pd.Series:
    """How many rows each input is responsible for flagging (for the report)."""
    counts = {}
    for name, (low, high) in input_range.items():
        values = rows[name].to_numpy(float)
        counts[name] = int(((values < low) | (values > high)).sum())
    return pd.Series(counts)


# -----------------------------------------------------------------------------
# Save / load / run
# -----------------------------------------------------------------------------
def save_calibration(kind: str, sigma_scale: dict, input_range: dict, n_val: int) -> None:
    saved = {
        "data_kind": kind,
        "fitted_on": "validation block (sigma_scale), training block (input_range)",
        "n_validation_rows": n_val,
        "sigma_scale_by_horizon": {str(h): s for h, s in sigma_scale.items()},
        "input_range": input_range,
    }
    calibration_path(kind).write_text(json.dumps(saved, indent=2), encoding="utf-8")


def load_calibration(kind: str) -> tuple[dict[float, float], dict[str, list[float]]]:
    saved = json.loads(calibration_path(kind).read_text(encoding="utf-8"))
    sigma_scale = {float(h): float(s) for h, s in saved["sigma_scale_by_horizon"].items()}
    return sigma_scale, saved["input_range"]


def add_dragnet_columns(rows: pd.DataFrame, model_bundle, sigma_scale=None, input_range=None) -> pd.DataFrame:
    """Copy of `rows` with pred_dragnet, sigma_raw and (if given) sigma, ood."""
    out = rows.copy()
    out["pred_dragnet"], out["sigma_raw"] = train.predict_km(*model_bundle, rows)
    if sigma_scale is not None:
        out["sigma"] = apply_sigma_scale(out["sigma_raw"], out["horizon_h"], sigma_scale)
    if input_range is not None:
        out["ood"] = out_of_range(out, input_range)
    return out


def main(data_path: Path = train.DEFAULT_DATA_PATH) -> None:
    data, kind = train.load_dataset(data_path)
    parts = splits.make_splits(data)
    model_bundle = train.load_model(kind)

    val = add_dragnet_columns(parts["val"], model_bundle)
    sigma_scale = fit_sigma_scale(val[schema.PRIMARY_TARGET], val["pred_dragnet"], val["sigma_raw"], val["horizon_h"])
    input_range = fit_input_range(parts["train"])
    save_calibration(kind, sigma_scale, input_range, len(val))

    print(f"[{kind.upper()} DATA] calibration fitted on the validation block ({len(val):,} rows)")
    print("\nSigma multiplier per horizon (1.0 = the network's sigma was already right):")
    for horizon_h, factor in sigma_scale.items():
        print(f"  {horizon_h:5g} h : {factor:.3f}")

    val["sigma"] = apply_sigma_scale(val["sigma_raw"], val["horizon_h"], sigma_scale)
    table = coverage_table(val, "val")
    print("\nValidation coverage (target 0.683 / 0.954). The calibrated 1-sigma column for")
    print('regime "all" is ~0.683 BY CONSTRUCTION here; the real check is the test block.')
    print(table.round(3).to_string(index=False))

    print("\nTraining range of the space-weather inputs (outside = out-of-range flag):")
    for name, (low, high) in input_range.items():
        print(f"  {name:13s} {low:8.1f} .. {high:8.1f}")
    print(f"\nSaved {calibration_path(kind)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=train.DEFAULT_DATA_PATH)
    main(parser.parse_args().data)
