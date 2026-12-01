"""Export results for the demo app as one JavaScript file.

Writes app/data/dragnet_data.js containing exactly
    window.DRAGNET_DATA = { ... };
so the app can load it with a plain <script> tag (no server needed). The
object after the "=" is valid JSON: no NaN or Infinity (those become null).

It reads what evaluate.py saved (data/processed/predictions_<kind>.parquet),
so run evaluate first. Nothing is fitted here.

Contents: meta (including data_kind, so the app can label synthetic data as
synthetic), daily space weather around the test period, the summary and
coverage tables, and a set of individual forecast "cases" (one TLE epoch
each, with the true SGP4 error and every model's prediction at all horizons).

Run:  python -m dragnet.export_app_data [--data path/to/errors.parquet]
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dragnet import APP_DATA_DIR, evaluate, schema, spaceweather, splits, train

OUTPUT_PATH = APP_DATA_DIR / "dragnet_data.js"
JS_PREFIX = "window.DRAGNET_DATA = "
JS_SUFFIX = ";\n"

CASES_PER_SATELLITE = 300  # evenly spread in time; strong-storm epochs are added on top
SW_MARGIN_DAYS = 30
MAX_FILE_BYTES = 3_000_000
STORM_DEFINITION = (
    "storm = Kp reached 5 or more (NOAA G1+) inside the forecast window [t0, t0 + horizon]; "
    "for a case, inside its full 7-day window. quiet = everything else."
)


def iso(time) -> str:
    """Timestamp -> '2024-05-10T12:00:00Z' (all times in this project are UTC)."""
    return pd.Timestamp(time).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_number(value, digits: int = 3):
    """Round, and turn NaN / Infinity into None (JSON null)."""
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def clean_list(values, digits: int = 3) -> list:
    return [clean_number(v, digits) for v in values]


# -----------------------------------------------------------------------------
# Sections of the export
# -----------------------------------------------------------------------------
def build_meta(kind: str) -> dict:
    if kind == "synthetic":
        note = (
            "SYNTHETIC DATA. The space weather (F10.7, Ap, Kp) is the real observed record, "
            "but every orbit error here is SIMULATED by dragnet/synthetic.py to test the "
            "pipeline. Nothing shown is a measurement of a real satellite or a real-world result."
        )
    else:
        note = f"Data kind: {kind}."
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_kind": kind,
        "note": note,
        "satellites": [
            {"key": sat.key, "name": sat.name, "norad_id": sat.norad_id, "role": sat.role}
            for sat in schema.SATELLITES.values()
        ],
        "horizons_h": [float(h) for h in schema.HORIZONS_H],
        # [start, end): the end timestamp itself is NOT part of the block.
        "splits": {name: [iso(start), iso(end)] for name, (start, end) in splits.SPLIT_PERIODS.items()},
        "models": [{"key": key, "label": evaluate.MODEL_LABELS[key]} for key in evaluate.MODEL_KEYS],
        "storm_definition": STORM_DEFINITION,
    }


def build_spaceweather() -> dict:
    """Daily observed space weather: the test period plus a margin either side."""
    start, end = splits.SPLIT_PERIODS["test"]
    margin = pd.Timedelta(days=SW_MARGIN_DAYS)
    daily = spaceweather.load_daily().loc[start - margin : end + margin]
    return {
        "dates": [day.strftime("%Y-%m-%d") for day in daily.index],
        "f107": clean_list(daily["f107"], 1),
        "f107_81": clean_list(daily["f107_81"], 1),
        "ap_avg": clean_list(daily["ap_avg"], 1),
        "kp_max": clean_list(daily["kp_max"], 2),
    }


def build_summary(predictions: pd.DataFrame) -> list[dict]:
    table = evaluate.summary_table(predictions)
    return [
        {
            "split": row.split, "regime": row.regime, "model": row.model,
            "horizon_h": float(row.horizon_h), "n": int(row.n),
            "median_abs_km": clean_number(row.median_abs_km),
            "p90_abs_km": clean_number(row.p90_abs_km),
            "rmse_km": clean_number(row.rmse_km),
        }
        for row in table.itertuples()
    ]


def build_coverage(predictions: pd.DataFrame) -> list[dict]:
    table = evaluate.coverage_for_all_splits(predictions)
    return [
        {
            "split": row.split, "regime": row.regime, "horizon_h": float(row.horizon_h), "n": int(row.n),
            "cov_1sigma_raw": clean_number(row.cov_1sigma_raw, 4),
            "cov_2sigma_raw": clean_number(row.cov_2sigma_raw, 4),
            "cov_1sigma": clean_number(row.cov_1sigma, 4),
            "cov_2sigma": clean_number(row.cov_2sigma, 4),
        }
        for row in table.itertuples()
    ]


# -----------------------------------------------------------------------------
# Cases
# -----------------------------------------------------------------------------
def complete_epochs(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep only epochs that still have all horizons (purging removes some)."""
    n_horizons = rows.groupby("t0")["horizon_h"].transform("count")
    return rows[n_horizons == len(schema.HORIZONS_H)].sort_values(["t0", "horizon_h"])


def choose_epochs(rows: pd.DataFrame) -> list[pd.Timestamp]:
    """Evenly spread epochs, plus every epoch whose 7-day window reached Kp >= 7."""
    week = rows[rows["horizon_h"] == max(schema.HORIZONS_H)]
    epochs = list(week["t0"])
    picks = np.linspace(0, len(epochs) - 1, min(CASES_PER_SATELLITE, len(epochs))).round().astype(int)
    chosen = {epochs[i] for i in picks}
    chosen |= set(week.loc[week["kp_max"] >= spaceweather.STRONG_STORM_KP, "t0"])
    return sorted(chosen)


def build_case(epoch_rows: pd.DataFrame, split: str) -> dict:
    """One case = the rows (one per horizon) of one satellite and one TLE epoch."""
    week = epoch_rows.iloc[-1]  # the 7-day row: its window covers the whole case
    satellite = str(week["satellite"])
    return {
        "id": f"{satellite}_{pd.Timestamp(week['t0']):%Y%m%dT%H%M%S}",
        "satellite": satellite,
        "t0": iso(week["t0"]),
        "split": split,
        "regime": "storm" if week["kp_max"] >= spaceweather.STORM_KP else "quiet",
        "featured": False,
        "title": None,
        "horizons_h": [float(h) for h in epoch_rows["horizon_h"]],
        "sgp4_err_km": clean_list(epoch_rows[schema.PRIMARY_TARGET]),
        "pred": {
            "dragnet": {"mean": clean_list(epoch_rows["pred_dragnet"]), "sigma": clean_list(epoch_rows["sigma"])},
            "gbt": {"mean": clean_list(epoch_rows["pred_gbt"])},
            "mean": {"mean": clean_list(epoch_rows["pred_mean"])},
        },
        "sw": {
            "ap_mean": clean_number(week["ap_mean"], 1),
            "ap_max": clean_number(week["ap_max"], 1),
            "kp_max": clean_number(week["kp_max"], 2),
            "f107_mean": clean_number(week["f107_mean"], 1),
        },
        # True if a space-weather input was outside the training range at any horizon.
        "ood": bool(epoch_rows["ood"].any()),
    }


def build_cases(predictions: pd.DataFrame) -> list[dict]:
    cases = []
    for split in ["test", "heldout"]:
        in_split = predictions[predictions["split"] == split]
        for _, sat_rows in in_split.groupby("satellite", sort=True):
            sat_rows = complete_epochs(sat_rows)
            chosen = set(choose_epochs(sat_rows))
            for t0, epoch_rows in sat_rows.groupby("t0"):
                if t0 in chosen:
                    cases.append(build_case(epoch_rows, split))
    return cases


def nearest_case(cases: list[dict], satellite: str, when: str, side: str) -> dict:
    """The case of `satellite` closest to `when`: the last one before it or the first after."""
    target = iso(when)
    own = [case for case in cases if case["satellite"] == satellite]
    if side == "before":
        return max((case for case in own if case["t0"] <= target), key=lambda case: case["t0"])
    return min((case for case in own if case["t0"] >= target), key=lambda case: case["t0"])


def mark_featured(cases: list[dict], kind: str) -> None:
    """Pick the handful of cases the app shows first, and give them titles."""
    suffix = " (real storm, SIMULATED orbit errors)" if kind == "synthetic" else ""
    quiet_suffix = " (SIMULATED orbit errors)" if kind == "synthetic" else ""
    heldout = splits.satellites_with_role("heldout")[0]

    # ISO strings sort like times, so string comparison is enough.
    quiet_pool = [c for c in cases if c["satellite"] == "swarm_a" and c["regime"] == "quiet"]
    quietest = min(quiet_pool, key=lambda case: case["sw"]["ap_max"])

    picks = [
        (nearest_case(cases, "swarm_a", "2024-05-09 12:00", "before"),
         "May 2024 G5 storm (Kp 9) inside the forecast window" + suffix),
        (nearest_case(cases, heldout, "2024-05-09 12:00", "before"),
         f"May 2024 G5 storm, held-out satellite {schema.SATELLITES[heldout].name}" + suffix),
        (nearest_case(cases, "swarm_a", "2024-05-12 06:00", "after"),
         "After the May 2024 storm: the TLE was fitted while the storm raged" + suffix),
        (nearest_case(cases, "swarm_a", "2024-10-09 00:00", "before"),
         "October 2024 storm (Kp 9-) after a week of very high solar flux" + suffix),
        (quietest, "A quiet week: little for DragNet to correct" + quiet_suffix),
    ]
    for case, title in picks:
        case["featured"] = True
        case["title"] = title


# -----------------------------------------------------------------------------
# Validation and writing
# -----------------------------------------------------------------------------
def validate_export(export: dict) -> None:
    """Cheap structural checks; raises AssertionError with a message if broken."""
    assert set(export) == {"meta", "spaceweather", "summary", "coverage", "cases"}
    meta = export["meta"]
    assert meta["data_kind"] in ("synthetic", "real")
    if meta["data_kind"] == "synthetic":
        assert "SYNTHETIC" in meta["note"], "synthetic data must be labelled in the note"
    n_horizons = len(meta["horizons_h"])
    assert [m["key"] for m in meta["models"]] == ["sgp4", "mean", "gbt", "dragnet"]
    assert set(meta["splits"]) == {"train", "val", "test"}

    sw = export["spaceweather"]
    assert set(sw) == {"dates", "f107", "f107_81", "ap_avg", "kp_max"}
    assert len({len(values) for values in sw.values()}) == 1, "space-weather arrays differ in length"

    for row in export["summary"]:
        assert row["split"] in ("val", "test", "heldout") and row["regime"] in ("all", "quiet", "storm")
        assert row["model"] in ("sgp4", "mean", "gbt", "dragnet")
    for row in export["coverage"]:
        assert 0.0 <= row["cov_1sigma"] <= row["cov_2sigma"] <= 1.0

    satellite_keys = {sat["key"] for sat in meta["satellites"]}
    ids = [case["id"] for case in export["cases"]]
    assert len(ids) == len(set(ids)), "case ids are not unique"
    for case in export["cases"]:
        assert case["satellite"] in satellite_keys
        assert case["split"] in ("test", "heldout") and case["regime"] in ("quiet", "storm")
        arrays = [case["horizons_h"], case["sgp4_err_km"], case["pred"]["dragnet"]["mean"],
                  case["pred"]["dragnet"]["sigma"], case["pred"]["gbt"]["mean"], case["pred"]["mean"]["mean"]]
        assert all(len(values) == n_horizons for values in arrays), case["id"]
        assert all(sigma is None or sigma > 0 for sigma in case["pred"]["dragnet"]["sigma"])
        assert set(case["sw"]) == {"ap_mean", "ap_max", "kp_max", "f107_mean"}
        assert isinstance(case["ood"], bool) and isinstance(case["featured"], bool)
        assert (case["title"] is not None) == case["featured"]
    n_featured = sum(case["featured"] for case in export["cases"])
    assert 3 <= n_featured <= 6, f"{n_featured} featured cases"

    # allow_nan=False makes json refuse NaN / Infinity, which are not valid JSON.
    json.dumps(export, allow_nan=False)


def write_js(export: dict, path: Path = OUTPUT_PATH) -> int:
    text = JS_PREFIX + json.dumps(export, allow_nan=False, separators=(",", ":")) + JS_SUFFIX
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return len(text.encode("utf-8"))


def read_js(path: Path = OUTPUT_PATH) -> dict:
    """Read the file back the way a browser would see the object."""
    text = Path(path).read_text(encoding="utf-8")
    assert text.startswith(JS_PREFIX) and text.endswith(JS_SUFFIX)
    return json.loads(text[len(JS_PREFIX) : -len(JS_SUFFIX)])


def build_export(predictions: pd.DataFrame, kind: str) -> dict:
    cases = build_cases(predictions)
    mark_featured(cases, kind)
    return {
        "meta": build_meta(kind),
        "spaceweather": build_spaceweather(),
        "summary": build_summary(predictions),
        "coverage": build_coverage(predictions),
        "cases": cases,
    }


def main(data_path: Path = train.DEFAULT_DATA_PATH) -> None:
    _, kind = train.load_dataset(data_path)
    predictions = pd.read_parquet(evaluate.predictions_path(kind))
    export = build_export(predictions, kind)
    validate_export(export)
    n_bytes = write_js(export)
    validate_export(read_js())  # check what actually landed on disk
    assert n_bytes < MAX_FILE_BYTES, f"export is {n_bytes:,} bytes"

    cases = export["cases"]
    print(f"[{kind.upper()} DATA] wrote {OUTPUT_PATH} ({n_bytes / 1e6:.2f} MB)")
    print(f"  cases: {len(cases)} "
          f"({sum(c['regime'] == 'storm' for c in cases)} storm, "
          f"{sum(c['sw']['kp_max'] >= 7 for c in cases)} with Kp >= 7 in the 7-day window, "
          f"{sum(c['ood'] for c in cases)} out-of-range)")
    for case in cases:
        if case["featured"]:
            print(f"  featured: {case['id']}  {case['title']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=train.DEFAULT_DATA_PATH)
    main(parser.parse_args().data)
