"""Build the real error dataset (project brief section 4.1).

One row per (satellite, TLE epoch t0, horizon h):

    1. Propagate the TLE with SGP4 to t_pred = t0 + h           (TEME frame)
    2. Interpolate the precise orbit at t_pred                  (ITRS frame)
    3. Bring both into one inertial frame, GCRS, at the same UTC instant
    4. error = SGP4 position - true position, split into radial / along-track
       / cross-track (RTN) components at the TRUE position
    5. Attach the TLE's numbers and the space weather:
         forecast window  [t0, t0 + h]             -> ap_mean, ap_max, kp_max, ...
         look-back window [t0 - PRE_WINDOW_H, t0]  -> pre_ap_mean, pre_ap_max, ...
    6. Flag rows that may contain a thruster firing (maneuver).

The output has exactly the columns of dragnet.schema.ALL_COLUMNS, so the
models cannot tell it apart from the synthetic stand-in except through the
data_kind column ("real" here).

Inputs are whatever is cached on disk: TLEs in data/raw/tle/ and SP3 files in
data/raw/sp3/<satellite>/. This module downloads nothing. Use tle.py and
precise_orbits.py to fill the cache first. A (TLE, horizon) pair is skipped
when the precise orbit does not cover t_pred; no row is ever made up.

Why GCRS as the common frame? The RTN directions are defined by the orbit
plane, which is fixed in inertial space, so the velocity used to build RTN
must be inertial. Converting everything to GCRS makes that automatic.

Run:  python -m dragnet.build_dataset
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dragnet import PROCESSED_DIR, frames, spaceweather, tle
from dragnet import precise_orbits as po
from dragnet.schema import ALL_COLUMNS, HORIZONS_H, PRE_WINDOW_H, SATELLITES, Satellite

OUTPUT_PATH = PROCESSED_DIR / "errors_real.parquet"

# Precise-orbit files are thinned to this spacing when loaded. 10 s is the
# native spacing of the Swarm precise orbit; the 1 s products are overkill.
ORBIT_SAMPLE_S = 10

# ---- Maneuver detection thresholds (see find_maneuver_intervals) ----------
# Mean motion fell by more than this between two consecutive TLEs [rev/day].
# Drag can only RAISE mean motion, so a real drop means the orbit was raised
# by thrusters. 5e-5 rev/day is about 15 m of semi-major axis, well above the
# ~1e-6 rev/day scatter of TLE fits.
MANEUVER_DROP_REV_DAY = 5e-5
# Mean motion rose faster than this [rev/day per day]. Swarm A at 410 km in
# 2026 decays at ~1.4e-4; storms can multiply that by ~10. 1e-2 is far beyond
# drag, so it indicates an orbit-lowering burn.
MANEUVER_RISE_REV_DAY_PER_DAY = 1e-2


# --------------------------------------------------------------------------
# Core physics step: SGP4 minus truth, in RTN
# --------------------------------------------------------------------------
def sgp4_minus_truth_rtn(record: tle.TLE, orbit: po.PreciseOrbit, times_utc) -> np.ndarray:
    """RTN components [km] of (SGP4 position - true position) at the given times.

    Returns an array of shape (n, 3): columns radial, along-track, cross-track.
    Rows are NaN where the precise orbit has no data (outside its span or in
    a gap) or SGP4 failed.

    Sign: a positive along-track value means SGP4 is AHEAD of the real
    satellite. (Real drag stronger than the TLE assumed -> the satellite drops
    lower, orbits faster and gets ahead of SGP4 -> negative values.)
    """
    times = frames.to_datetime64_utc(times_utc)
    rtn = np.full((len(times), 3), np.nan)

    # Truth: interpolate in the Earth-fixed frame the file is given in.
    true_r_itrs, true_v_itrs = po.interpolate(orbit, times)
    # SGP4: TEME frame.
    sgp4_r_teme, sgp4_v_teme = tle.propagate(record, times)

    ok = ~np.isnan(true_r_itrs).any(axis=1) & ~np.isnan(sgp4_r_teme).any(axis=1)
    if not ok.any():
        return rtn

    # Both into GCRS (inertial) at the same instants.
    true_r, true_v = frames.itrs_to_gcrs(true_r_itrs[ok], true_v_itrs[ok], times[ok])
    sgp4_r, _ = frames.teme_to_gcrs(sgp4_r_teme[ok], sgp4_v_teme[ok], times[ok])

    rtn[ok] = frames.project_rtn(true_r, true_v, sgp4_r - true_r)
    return rtn


# --------------------------------------------------------------------------
# Maneuver flag
# --------------------------------------------------------------------------
def find_maneuver_intervals(epochs, mean_motion_rev_day) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Time intervals (between consecutive TLEs) that likely contain a burn.

    Rule, using only the TLE series itself:
      * drag makes mean motion creep upwards, slowly and smoothly;
      * if mean motion DROPS by more than MANEUVER_DROP_REV_DAY from one TLE
        to the next, the orbit was raised -> maneuver;
      * if it RISES faster than MANEUVER_RISE_REV_DAY_PER_DAY -> maneuver.

    Limitations (documented, not hidden): needs at least two TLEs; cannot see
    a burn that only changes inclination; thresholds were chosen from physics,
    not yet tuned on a real TLE history (none was available without a
    Space-Track account).
    """
    epochs = pd.DatetimeIndex(epochs)
    n = np.asarray(mean_motion_rev_day, dtype=float)
    intervals = []
    for i in range(len(epochs) - 1):
        change = n[i + 1] - n[i]
        days = (epochs[i + 1] - epochs[i]) / pd.Timedelta(days=1)
        dropped = change < -MANEUVER_DROP_REV_DAY
        rose_too_fast = days > 0 and change / days > MANEUVER_RISE_REV_DAY_PER_DAY
        if dropped or rose_too_fast:
            intervals.append((epochs[i], epochs[i + 1]))
    return intervals


def overlaps_any(start, end, intervals) -> bool:
    """True if [start, end] overlaps at least one of the intervals."""
    return any(start <= interval_end and end >= interval_start
               for interval_start, interval_end in intervals)


# --------------------------------------------------------------------------
# Space weather for a window, only if the window is fully observed
# --------------------------------------------------------------------------
SW_KEYS = ["ap_mean", "ap_max", "kp_max", "f107_mean", "f107_81_mean", "storm"]


def summarize_complete_window(sw: pd.DataFrame, start, end) -> dict[str, float]:
    """spaceweather.summarize_window, but NaN unless every 3-hour interval of
    the window is present in the table.

    Why: summarize_window averages whatever intervals it finds. If the window
    reaches past the last observed day (a very recent TLE), it would quietly
    return the average of only the first part. A half-covered window is not
    the feature we promised, so we return NaN instead.
    """
    start = pd.Timestamp(start)
    end = max(pd.Timestamp(end), start)
    summary = spaceweather.summarize_window(sw, start, end)

    # Number of 3-hour intervals the window touches (same rule as
    # summarize_window: an interval starting exactly at `end` does not count).
    first = start.floor("3h")
    last = max(first, (end - pd.Timedelta(1, "ns")).floor("3h"))
    expected = int((last - first) / pd.Timedelta(hours=3)) + 1

    if summary["n_intervals"] < expected:
        return {key: float("nan") for key in SW_KEYS}
    return {key: summary[key] for key in SW_KEYS}


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------
def rows_for_tle(satellite: Satellite, record: tle.TLE, orbit: po.PreciseOrbit,
                 sw: pd.DataFrame, maneuver_intervals: list) -> list[dict]:
    """All dataset rows (one per horizon) for a single TLE."""
    t0 = record.epoch
    t_pred = [t0 + pd.Timedelta(hours=h) for h in HORIZONS_H]
    rtn = sgp4_minus_truth_rtn(record, orbit, t_pred)

    # The look-back window is the same for every horizon of this TLE.
    pre_start = t0 - pd.Timedelta(hours=PRE_WINDOW_H)
    pre = summarize_complete_window(sw, pre_start, t0)

    rows = []
    for horizon_h, t, error in zip(HORIZONS_H, t_pred, rtn):
        if np.isnan(error).any():
            continue  # no truth at this time: skip, never invent
        forecast = summarize_complete_window(sw, t0, t)
        rows.append({
            # identification
            "satellite": satellite.key,
            "norad_id": satellite.norad_id,
            "t0": t0,
            "horizon_h": float(horizon_h),
            "t_pred": t,
            # TLE features
            "mean_motion_rev_day": record.mean_motion_rev_day,
            "eccentricity": record.eccentricity,
            "inclination_deg": record.inclination_deg,
            "bstar": record.bstar,
            "altitude_km": record.altitude_km,
            # space weather over [t0, t_pred]
            "ap_mean": forecast["ap_mean"],
            "ap_max": forecast["ap_max"],
            "kp_max": forecast["kp_max"],
            "f107_mean": forecast["f107_mean"],
            "f107_81_mean": forecast["f107_81_mean"],
            "storm": forecast["storm"],
            # space weather over [t0 - PRE_WINDOW_H, t0]
            "pre_ap_mean": pre["ap_mean"],
            "pre_ap_max": pre["ap_max"],
            "pre_f107_mean": pre["f107_mean"],
            # targets: SGP4 - truth [km]
            "err_r_km": error[0],
            "err_t_km": error[1],
            "err_n_km": error[2],
            # A burn anywhere from the start of the look-back window (the
            # tracking data the TLE was fitted to) up to t_pred spoils the row.
            "maneuver_flag": overlaps_any(pre_start, t, maneuver_intervals),
            "data_kind": "real",
        })
    return rows


def build_satellite(satellite: Satellite, records: list[tle.TLE], orbit: po.PreciseOrbit,
                    sw: pd.DataFrame) -> pd.DataFrame:
    """Dataset rows for one satellite, given its TLEs and precise orbit."""
    maneuver_intervals = find_maneuver_intervals(
        [r.epoch for r in records], [r.mean_motion_rev_day for r in records]
    )
    rows = []
    for record in records:
        rows += rows_for_tle(satellite, record, orbit, sw, maneuver_intervals)
    return pd.DataFrame(rows, columns=ALL_COLUMNS)


def build_dataset(satellite_keys: list[str] | None = None) -> pd.DataFrame:
    """Build the dataset from everything cached on disk."""
    sw = spaceweather.load_3hourly()
    longest = pd.Timedelta(hours=max(HORIZONS_H))
    tables = []

    for key in satellite_keys or list(SATELLITES):
        satellite = SATELLITES[key]
        records = tle.load_cached_tles(satellite.norad_id)
        if not records:
            print(f"{key}: no cached TLEs, skipped")
            continue

        # Only read orbit files that can matter for these TLEs.
        first_needed = records[0].epoch
        last_needed = records[-1].epoch + longest
        files = po.cached_orbit_files(key, first_needed, last_needed)
        if not files:
            print(f"{key}: {len(records)} TLE(s) but no cached precise orbit in "
                  f"{first_needed:%Y-%m-%d} .. {last_needed:%Y-%m-%d}, skipped")
            continue

        orbit = po.load_orbit(files, sample_every_s=ORBIT_SAMPLE_S)
        table = build_satellite(satellite, records, orbit, sw)
        print(f"{key}: {len(records)} TLE(s), {len(files)} orbit file(s) -> {len(table)} row(s)")
        tables.append(table)

    if not tables:
        return pd.DataFrame(columns=ALL_COLUMNS)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    dataset = build_dataset()
    assert list(dataset.columns) == ALL_COLUMNS

    if dataset.empty:
        print("\nNo rows could be built: no TLE epoch falls inside the cached precise orbits.")
        return

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nWrote {len(dataset)} rows to {OUTPUT_PATH}")
    print(f"rows without forecast-window space weather (window newer than the SW file): "
          f"{int(dataset['ap_mean'].isna().sum())}")
    print(f"rows flagged as maneuver: {int(dataset['maneuver_flag'].sum())}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(dataset[["satellite", "t0", "horizon_h", "err_r_km", "err_t_km", "err_n_km",
                       "ap_mean", "kp_max", "f107_mean", "pre_ap_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
