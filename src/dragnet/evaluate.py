"""Final evaluation: tables and figures for validation, test and the held-out satellite.

Nothing is fitted on the test block here. Everything that has parameters was
fitted earlier:
    mean baseline      <- training block
    gradient boosting  <- training block (number of trees chosen on validation)
    DragNet            <- training block (early stopping on validation)
    sigma calibration  <- validation block
    out-of-range flag  <- training block
This script only applies them and counts.

For every model the "remaining error" is
    remaining = true SGP4 error - predicted SGP4 error      (km, along-track)
and plain SGP4 is the model that predicts 0. We report the median, the 90th
percentile and the RMSE of |remaining| per horizon, split into quiet and
storm rows (storm = Kp reached 5 or more inside the forecast window), with
sample counts, because a storm number without its n is not worth much.

Outputs (the <kind> prefix is the dataset's data_kind, "synthetic" or "real"):
    figures/<kind>_signature.png    error vs horizon + coverage (test block)
    figures/<kind>_motivation.png   3-day error vs Ap and F10.7 (training block)
    data/processed/predictions_<kind>.parquet   every evaluated row + predictions
    data/processed/metrics_<kind>.csv           the summary table

Run:  python -m dragnet.evaluate [--data path/to/errors.parquet]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dragnet import FIGURES_DIR, PROCESSED_DIR, baselines, calibrate, schema, splits, train

EVAL_SPLITS = ["val", "test", "heldout"]
MODEL_KEYS = ["sgp4", "mean", "gbt", "dragnet"]
MODEL_LABELS = {
    "sgp4": "SGP4 alone",
    "mean": "Mean correction",
    "gbt": "Gradient-boosted trees",
    "dragnet": "SGP4 + DragNet",
}
SPLIT_LABELS = {
    "val": "VALIDATION block (2022)",
    "test": "TEST block (2023-2024), training satellites",
    "heldout": "HELD-OUT SATELLITE (Swarm B), test period 2023-2024",
}

# Colours: one per entity, kept the same in every panel.
COLOR_SGP4 = "#257de0"
COLOR_DRAGNET = "#f47230"
COLOR_QUIET = "#00b894"
COLOR_STORM = "#6a4ce2"
COLOR_TEXT = "#333333"


def data_label(kind: str) -> str:
    """The banner that goes on every figure and table."""
    if kind == "synthetic":
        return "SYNTHETIC DATA (simulated errors - not real satellite measurements)"
    return f"{kind.upper()} DATA"


# -----------------------------------------------------------------------------
# Predictions for every evaluated row
# -----------------------------------------------------------------------------
def build_predictions(data: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Rows of val / test / heldout with every model's predicted error."""
    parts = splits.make_splits(data)
    mean_model = baselines.MeanPerHorizon().fit(parts["train"])
    gbt_model = baselines.GradientBoostedTrees().fit(parts["train"], parts["val"])
    print(f"Gradient-boosted trees: {gbt_model.n_trees} trees (chosen on validation)")
    model_bundle = train.load_model(kind)
    sigma_scale, input_range = calibrate.load_calibration(kind)

    frames = []
    for name in EVAL_SPLITS:
        rows = calibrate.add_dragnet_columns(parts[name], model_bundle, sigma_scale, input_range)
        rows["pred_sgp4"] = baselines.predict_sgp4_only(rows)
        rows["pred_mean"] = mean_model.predict(rows)
        rows["pred_gbt"] = gbt_model.predict(rows)
        rows["split"] = name
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


# -----------------------------------------------------------------------------
# Tables
# -----------------------------------------------------------------------------
def error_metrics(remaining_km: np.ndarray) -> dict:
    size = np.abs(remaining_km)
    return {
        "median_abs_km": float(np.median(size)),
        "p90_abs_km": float(np.quantile(size, 0.9)),
        "rmse_km": float(np.sqrt(np.mean(size**2))),
    }


def summary_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Long table: one line per split, regime, model and horizon."""
    lines = []
    for split in EVAL_SPLITS:
        in_split = predictions[predictions["split"] == split]
        for regime in calibrate.REGIMES:
            subset = in_split[calibrate.regime_mask(in_split, regime)]
            for horizon_h, group in subset.groupby("horizon_h"):
                truth = group[schema.PRIMARY_TARGET].to_numpy(float)
                for model in MODEL_KEYS:
                    remaining = truth - group[f"pred_{model}"].to_numpy(float)
                    lines.append(
                        {"split": split, "regime": regime, "model": model,
                         "horizon_h": float(horizon_h), "n": len(group), **error_metrics(remaining)}
                    )
    return pd.DataFrame(lines)


def wide_table(summary: pd.DataFrame, split: str, regime: str) -> pd.DataFrame:
    """Printable table: one line per horizon, columns = models x (median, p90, RMSE)."""
    subset = summary[(summary["split"] == split) & (summary["regime"] == regime)]
    table = subset[subset["model"] == "sgp4"].set_index("horizon_h")[["n"]]
    for metric, short in [("median_abs_km", "med"), ("p90_abs_km", "p90"), ("rmse_km", "rmse")]:
        for model in MODEL_KEYS:
            values = subset[subset["model"] == model].set_index("horizon_h")[metric]
            table[f"{short}_{model}"] = values
    return table


def strong_storm_counts(predictions: pd.DataFrame) -> pd.DataFrame:
    """Rows and epochs whose forecast window reached Kp >= 7, per split."""
    lines = []
    for split in EVAL_SPLITS:
        rows = predictions[predictions["split"] == split]
        strong = rows[rows["kp_max"] >= 7.0]
        lines.append(
            {
                "split": split,
                "rows": len(rows),
                "rows_kp>=5": int((rows["kp_max"] >= 5.0).sum()),
                "rows_kp>=7": len(strong),
                "epochs_kp>=7": int(strong.groupby("satellite")["t0"].nunique().sum()),
                "storm_days_kp>=7": int(strong["t_pred"].dt.floor("D").nunique()),
            }
        )
    return pd.DataFrame(lines)


def print_tables(summary: pd.DataFrame, coverage: pd.DataFrame, predictions: pd.DataFrame, kind: str) -> None:
    banner = data_label(kind)
    pd.set_option("display.width", 250)
    for split in EVAL_SPLITS:
        for regime in ["quiet", "storm", "all"]:
            print(f"\n=== {banner}\n=== {SPLIT_LABELS[split]} | regime: {regime} | |along-track error| in km")
            print(wide_table(summary, split, regime).round(2).to_string())

    print(f"\n=== {banner}\n=== DragNet interval coverage (target 0.683 / 0.954); raw = before calibration")
    print(coverage.round(3).to_string(index=False))

    print(f"\n=== {banner}\n=== Strong-storm sample counts (few independent events: treat as case studies)")
    print(strong_storm_counts(predictions).to_string(index=False))

    print(f"\n=== {banner}\n=== Out-of-range flag: share of rows with a space-weather input outside the training range")
    for split in EVAL_SPLITS:
        rows = predictions[predictions["split"] == split]
        print(f"  {split:8s} {rows['ood'].mean():6.1%} of {len(rows):,} rows")
    _, input_range = calibrate.load_calibration(kind)
    test_rows = predictions[predictions["split"] == "test"]
    print("  test rows flagged, by input:")
    print(calibrate.out_of_range_columns(test_rows, input_range).to_string())

    print(f"\n=== {banner}\n=== TEST block split by the out-of-range flag: does the flag mark where models fail?")
    print(range_breakdown(test_rows).round(2).to_string(index=False))


def range_breakdown(rows: pd.DataFrame) -> pd.DataFrame:
    """RMSE and median |error| per horizon, for in-range and flagged rows separately."""
    lines = []
    for flagged, label in [(False, "in range"), (True, "out of range")]:
        subset = rows[rows["ood"] == flagged]
        for horizon_h, group in subset.groupby("horizon_h"):
            truth = group[schema.PRIMARY_TARGET].to_numpy(float)
            line = {"inputs": label, "horizon_h": float(horizon_h), "n": len(group)}
            for model in ["sgp4", "gbt", "dragnet"]:
                metrics = error_metrics(truth - group[f"pred_{model}"].to_numpy(float))
                line[f"med_{model}"] = metrics["median_abs_km"]
                line[f"rmse_{model}"] = metrics["rmse_km"]
            line["cov_1sigma"] = calibrate.coverage(truth, group["pred_dragnet"], group["sigma"], 1.0)
            line["cov_2sigma"] = calibrate.coverage(truth, group["pred_dragnet"], group["sigma"], 2.0)
            lines.append(line)
    return pd.DataFrame(lines)


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------
def style_axis(axis) -> None:
    axis.grid(True, color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)


def plot_error_panel(axis, summary: pd.DataFrame, split: str, regime: str) -> None:
    """Median (solid) and 90th percentile (dashed) of |error| vs horizon."""
    for model, color in [("sgp4", COLOR_SGP4), ("dragnet", COLOR_DRAGNET)]:
        rows = summary[(summary["split"] == split) & (summary["regime"] == regime) & (summary["model"] == model)]
        days = rows["horizon_h"] / 24.0
        axis.plot(days, rows["median_abs_km"], "-o", color=color, linewidth=2, markersize=5,
                  label=f"{MODEL_LABELS[model]}: median")
        axis.plot(days, rows["p90_abs_km"], "--s", color=color, linewidth=2, markersize=5,
                  label=f"{MODEL_LABELS[model]}: 90th percentile")
    counts = summary[(summary["split"] == split) & (summary["regime"] == regime) & (summary["model"] == "sgp4")]["n"]
    axis.set_yscale("log")
    axis.set_xlabel("prediction horizon (days)")
    axis.set_title(f"{regime.capitalize()} windows  (n = {counts.min():,}-{counts.max():,} rows per horizon)",
                   fontsize=10, color=COLOR_TEXT)
    style_axis(axis)


def plot_coverage_panel(axis, coverage: pd.DataFrame, split: str) -> None:
    """Calibrated 1-sigma and 2-sigma coverage vs horizon, quiet and storm."""
    for level, target in [("cov_1sigma", calibrate.ONE_SIGMA_LEVEL), ("cov_2sigma", calibrate.TWO_SIGMA_LEVEL)]:
        axis.axhline(target, color="#999999", linewidth=1, linestyle=":")
        for regime, color in [("quiet", COLOR_QUIET), ("storm", COLOR_STORM)]:
            rows = coverage[(coverage["split"] == split) & (coverage["regime"] == regime)]
            marker = "-o" if level == "cov_1sigma" else "--s"
            sigma_name = "1 sigma" if level == "cov_1sigma" else "2 sigma"
            axis.plot(rows["horizon_h"] / 24.0, rows[level], marker, color=color, linewidth=2, markersize=5,
                      label=f"{regime}: {sigma_name}")
    axis.set_ylim(0.3, 1.02)
    axis.set_xlabel("prediction horizon (days)")
    axis.set_ylabel("fraction of truths inside the band")
    axis.set_title("DragNet uncertainty coverage (dotted: ideal 68 % / 95 %)", fontsize=10, color=COLOR_TEXT)
    axis.legend(fontsize=8, loc="lower left", frameon=False)
    style_axis(axis)


def signature_figure(summary: pd.DataFrame, coverage: pd.DataFrame, predictions: pd.DataFrame, kind: str) -> Path:
    """The project's signature figure, on the TEST block."""
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    plot_error_panel(axes[0], summary, "test", "quiet")
    plot_error_panel(axes[1], summary, "test", "storm")
    axes[1].set_facecolor("#f6f3fc")  # shaded: the storm panel
    low = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
    high = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for axis in axes[:2]:
        axis.set_ylim(low, high)  # same scale, so quiet and storm can be compared
    axes[0].set_ylabel("|along-track error| (km, log scale)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    plot_coverage_panel(axes[2], coverage, "test")

    test_rows = predictions[predictions["split"] == "test"]
    n_strong = int((test_rows["kp_max"] >= 7.0).sum())
    figure.suptitle(
        f"{data_label(kind)}\n"
        f"Along-track error vs horizon, test block 2023-2024 (never used for fitting). "
        f"Storm = Kp >= 5 in the forecast window; {n_strong:,} of the storm rows reach Kp >= 7.",
        fontsize=11, color=COLOR_TEXT,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    path = FIGURES_DIR / f"{kind}_signature.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def binned_median(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median of y in bins of x (bins with fewer than 20 points are skipped)."""
    centres, medians = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (x >= low) & (x < high)
        if inside.sum() >= 20:
            centres.append(np.median(x[inside]))
            medians.append(np.median(y[inside]))
    return np.array(centres), np.array(medians)


def motivation_figure(data: pd.DataFrame, kind: str) -> Path:
    """3-day along-track error vs mean Ap and vs F10.7 - TRAINING block only.

    This is the "is there any signal at all?" plot. It uses the training
    block so that looking at it never involves the test period.
    """
    rows = splits.make_splits(data)["train"]
    rows = rows[rows["horizon_h"] == 72.0]
    error = rows[schema.PRIMARY_TARGET].to_numpy(float)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    panels = [
        ("ap_mean", "mean Ap over the 3-day forecast window (log scale)", np.geomspace(1, 250, 14), True),
        ("f107_mean", "mean F10.7 over the 3-day forecast window (sfu)", np.linspace(65, 260, 14), False),
    ]
    for axis, (column, label, edges, log_x) in zip(axes, panels):
        x = rows[column].to_numpy(float)
        axis.scatter(x, error, s=5, color=COLOR_SGP4, alpha=0.15, linewidths=0, label="one TLE epoch")
        centres, medians = binned_median(x, error, edges)
        axis.plot(centres, medians, "-o", color=COLOR_DRAGNET, linewidth=2, markersize=5, label="binned median")
        spread_x, spread = binned_median(x, np.abs(error), edges)
        axis.plot(spread_x, spread, "--s", color=COLOR_TEXT, linewidth=1.5, markersize=4, label="binned median of |error|")
        axis.axhline(0.0, color="#999999", linewidth=1)
        if log_x:
            axis.set_xscale("log")
        axis.set_xlabel(label)
        style_axis(axis)
    axes[0].set_ylabel("SGP4 along-track error at 3 days (km)\n(SGP4 - truth; negative = SGP4 behind)")
    axes[0].legend(fontsize=8, loc="lower left", frameon=False)
    figure.suptitle(
        f"{data_label(kind)}\n3-day along-track error vs space weather, training block 2014-2021 "
        f"({len(rows):,} epochs)",
        fontsize=11, color=COLOR_TEXT,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    path = FIGURES_DIR / f"{kind}_motivation.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


# -----------------------------------------------------------------------------
def predictions_path(kind: str) -> Path:
    return PROCESSED_DIR / f"predictions_{kind}.parquet"


def coverage_for_all_splits(predictions: pd.DataFrame) -> pd.DataFrame:
    tables = [calibrate.coverage_table(predictions[predictions["split"] == s], s) for s in EVAL_SPLITS]
    return pd.concat(tables, ignore_index=True)


def main(data_path: Path = train.DEFAULT_DATA_PATH) -> None:
    data, kind = train.load_dataset(data_path)
    print(f"[{kind.upper()} DATA] evaluating on {data_path}")
    predictions = build_predictions(data, kind)
    summary = summary_table(predictions)
    coverage = coverage_for_all_splits(predictions)

    print_tables(summary, coverage, predictions, kind)

    predictions.to_parquet(predictions_path(kind), index=False)
    summary.to_csv(PROCESSED_DIR / f"metrics_{kind}.csv", index=False)
    print(f"\nSaved {predictions_path(kind)}")
    print(f"Saved {PROCESSED_DIR / f'metrics_{kind}.csv'}")
    print(f"Saved {signature_figure(summary, coverage, predictions, kind)}")
    print(f"Saved {motivation_figure(data, kind)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=train.DEFAULT_DATA_PATH)
    main(parser.parse_args().data)
