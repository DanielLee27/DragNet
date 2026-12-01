"""SYNTHETIC stand-in for the SGP4-vs-precise-orbit error dataset.

Why this file exists
--------------------
The real error dataset (SGP4 propagated from historical TLEs, compared with
precise GPS orbits) needs TLE history from Space-Track, which is not available
yet. So that the whole modelling pipeline can be built and tested now, this
module SIMULATES the along-track error with a small physical model and writes
a file with exactly the same columns (schema.ALL_COLUMNS). Swapping in the
real file later is a one-argument change (--data).

Everything produced here is labelled data_kind = "synthetic". Results computed
from it say how well the pipeline recovers a signal WE PUT IN. They are not
evidence about real satellites.

What is real and what is made up
--------------------------------
Real:   the space-weather record (F10.7, Ap, Kp from CelesTrak), the satellite
        names and NORAD ids.
Made up: everything else - altitudes, ballistic coefficients, the density
        model, the TLE fit, all errors.

The generating model (all steps are functions below)
----------------------------------------------------
1. Density.  log-density at the satellite is a sum of
     solar term      (81-day F10.7 level + yesterday's daily departure from it)
   + storm term      (Ap smoothed with a 6 h lag; stronger at higher altitude)
   + altitude term   (exponential atmosphere with a scale height)
   + unobserved term (a slowly varying random process that is NOT in the
                      features, larger during storms -> irreducible error).
2. Drag.  For a near-circular orbit the along-track position gains
       s'' = (3/2) * rho * B * v^2          (B = C_D A / m)
   which is 3x the drag deceleration, and FORWARD: drag lowers the orbit, a
   lower orbit is faster (the "drag paradox").
3. The TLE.  A TLE's drag term B* is fitted to tracking data from the days
   before its epoch t0. We model that as: SGP4 assumes the drag acceleration
   stays at its average over the look-back window [t0 - 72 h, t0].
4. The error.  Truth uses the real, time-varying acceleration; SGP4 uses the
   constant fitted one. Integrating the difference twice in time:
       err_t(h) = e0 + r*h + (1-beta) * a_fit * h^2 / 2
                  - double_integral_{t0}^{t0+h} a_true
   so a storm inside the forecast window makes SGP4 fall BEHIND (negative
   error) and a storm inside the look-back window makes it run AHEAD.
   e0 and r are the TLE's own epoch position / rate errors.
5. Radial error follows from orbit mechanics (a higher orbit drifts back),
   cross-track error is small noise, and a few epochs get a fake maneuver.

Run:  python -m dragnet.synthetic
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dragnet import PROCESSED_DIR, schema, spaceweather

DATA_KIND = "synthetic"
OUTPUT_PATH = PROCESSED_DIR / "errors_synthetic.parquet"
DATA_CARD_PATH = PROCESSED_DIR / "DATA_CARD_synthetic.md"

SEED = 20261201

# The simulation runs on the 3-hourly space-weather grid.
GRID_STEP_H = 3.0
GRID_STEP_S = 3 * 3600
GRID_START = pd.Timestamp("2013-10-01")  # before the first epoch, to spin up the lags
EPOCH_END = pd.Timestamp("2025-01-01")  # epochs are generated for t0 < this

# --- Earth constants ---------------------------------------------------------
MU_KM3_S2 = 398600.4418  # gravitational parameter
EARTH_RADIUS_KM = 6378.137

# --- Made-up satellite properties -------------------------------------------
# First epoch, ballistic coefficient B = C_D A / m (m^2/kg), inclination (deg),
# and a stylised altitude history as (decimal year, km) nodes joined by lines.
# The altitudes follow the task brief (Swarm A/C lower pair, Swarm B higher,
# GRACE-FO from its May 2018 launch); they are NOT the real orbit histories.
SAT_PARAMS = {
    "swarm_a": {
        "start": "2014-01-01", "ballistic": 0.0040, "inclination": 87.35,
        "altitude_nodes": [(2014.0, 480.0), (2016.0, 474.0), (2021.0, 468.0), (2025.0, 458.0)],
    },
    "swarm_c": {
        "start": "2014-01-01", "ballistic": 0.0042, "inclination": 87.35,
        "altitude_nodes": [(2014.0, 481.0), (2016.0, 475.0), (2021.0, 469.0), (2025.0, 459.0)],
    },
    "swarm_b": {
        "start": "2014-01-01", "ballistic": 0.0037, "inclination": 87.75,
        "altitude_nodes": [(2014.0, 516.0), (2021.0, 511.0), (2025.0, 506.0)],
    },
    "grace_fo_1": {
        "start": "2018-06-01", "ballistic": 0.0050, "inclination": 89.0,
        "altitude_nodes": [(2018.4, 492.0), (2022.0, 490.0), (2025.0, 484.0)],
    },
}

# --- Density model parameters ------------------------------------------------
RHO_REF = 1.0e-13  # kg/m^3 at 450 km when F10.7 = 70 and Ap = 0 (solar minimum)
REF_ALT_KM = 450.0
SOLAR_LEVEL_GAIN = 1.9  # change of ln(rho) per 100 sfu of the 81-day F10.7
SOLAR_DAILY_GAIN = 1.0  # change of ln(rho) per 100 sfu of (daily - 81-day) F10.7
SOLAR_DAILY_CLIP = 80.0  # sfu; stops flare-contaminated daily values dominating
SOLAR_LAG_STEPS = 8  # density responds to F10.7 about one day later (8 x 3 h)
STORM_GAIN = 0.30  # ln(rho) rises by STORM_GAIN * ln(1 + ap/8)
STORM_LAG_H = 6.0  # e-folding time of the thermosphere's response to Ap
STORM_ALT_SLOPE = 1.0 / 300.0  # storms matter relatively more higher up
SCALE_HEIGHT_BASE_KM = 50.0  # density scale height at F10.7(81) = 70 ...
SCALE_HEIGHT_SLOPE = 0.12  # ... growing by this many km per sfu (hot = puffed up)

# --- Unobserved density variation (what no feature can explain) ---------------
UNOBS_SIGMA = 0.10  # quiet-time std of the unobserved ln(rho) term
UNOBS_STORM_BOOST = 0.5  # sigma is multiplied by 1 + boost * ln(1 + ap/8)
UNOBS_CORR_H = 48.0  # correlation time of the unobserved term
UNOBS_SHARED = 0.8  # weight of the part shared by all satellites (same sky)
UNOBS_OWN = 0.6  # weight of the per-satellite part (0.8^2 + 0.6^2 = 1)

# --- TLE fit and error parameters ----------------------------------------------
FIT_NOISE = 0.07  # relative (log) noise on the fitted drag level
SGP4_DRAG_DEFICIT = 0.04  # beta: SGP4 systematically under-predicts drag by 4 %
EPOCH_BIAS_KM = 0.2  # mean along-track error at epoch
EPOCH_SIGMA_KM = 0.7  # spread of along-track error at epoch (~1 km level)
RATE_SIGMA_KM_PER_DAY = 0.3  # spread of the TLE's along-track rate error
WHITE_SIGMA_KM = 0.05  # small independent noise on every row
RADIAL_SIGMA_KM = 0.12
CROSS_SIGMA_KM = 0.25
MANEUVER_PROBABILITY = 0.008  # fraction of epochs with a fake maneuver
MANEUVER_DRIFT_KM_PER_DAY = 20.0  # spread of the along-track drift it causes

# B* bookkeeping. Real SGP4 relates B* and the ballistic coefficient through
# B = 12.741621 * B* and uses one fixed density profile that does not know
# about space weather; a fitted B* therefore soaks up (true density / static
# density). We mimic that so B* carries information about the look-back
# density, as it does in reality. The static profile has the shape SGP4 uses
# above ~156 km: density proportional to (altitude - 78 km)^-4.
BSTAR_FACTOR = 12.741621
STATIC_RHO_REF = 4.0e-12  # kg/m^3 at 450 km in the stand-in static atmosphere
SGP4_S_KM = 78.0  # the "s" parameter of SGP4's density profile
BSTAR_NOISE = 0.05

# m/s^2 -> km/h^2
MS2_TO_KMH2 = 3600.0**2 / 1000.0


# -----------------------------------------------------------------------------
# Step 0: the space-weather grid
# -----------------------------------------------------------------------------
def load_grid() -> pd.DataFrame:
    """Observed 3-hourly space weather from GRID_START on, checked for gaps."""
    sw = spaceweather.load_3hourly().loc[GRID_START:]
    steps = np.diff(sw.index.to_numpy("datetime64[s]")).astype(int)
    assert (steps == GRID_STEP_S).all(), "space-weather grid has gaps"
    assert not sw.isna().any().any(), "space-weather grid has missing values"
    return sw


def decimal_year(times: pd.DatetimeIndex) -> np.ndarray:
    """2014-07-02 -> about 2014.5. Only used to look up the altitude history."""
    return times.year + (times.day_of_year - 1) / 365.25


# -----------------------------------------------------------------------------
# Step 1: density
# -----------------------------------------------------------------------------
def smoothed_ap(ap: np.ndarray) -> np.ndarray:
    """Ap with a first-order lag (the thermosphere takes hours to heat and cool).

    Discrete form of  d(ap_s)/dt = (ap - ap_s) / STORM_LAG_H.
    """
    weight = 1.0 - np.exp(-GRID_STEP_H / STORM_LAG_H)
    out = np.empty_like(ap, dtype=float)
    level = ap[0]
    for i, value in enumerate(ap):
        level = level + weight * (value - level)
        out[i] = level
    return out


def red_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance random process with correlation time UNOBS_CORR_H.

    An AR(1) / Ornstein-Uhlenbeck process: each value remembers a fraction
    `keep` of the previous one. It stands in for density changes that the
    space-weather indices do not capture.
    """
    keep = np.exp(-GRID_STEP_H / UNOBS_CORR_H)
    kicks = rng.standard_normal(n) * np.sqrt(1.0 - keep**2)
    out = np.empty(n)
    value = rng.standard_normal()
    for i in range(n):
        value = keep * value + kicks[i]
        out[i] = value
    return out


def log_density(sw: pd.DataFrame, altitude_km: np.ndarray, unobserved: np.ndarray) -> np.ndarray:
    """ln(rho / (kg/m^3)) at the satellite, on the 3-hourly grid."""
    f107 = sw["f107"].to_numpy(float)
    f81 = sw["f107_81"].to_numpy(float)

    # Yesterday's F10.7 (shift by one day; the first day reuses its own value).
    f107_lagged = np.concatenate([f107[:SOLAR_LAG_STEPS], f107[:-SOLAR_LAG_STEPS]])
    daily_departure = np.clip(f107_lagged - f81, -SOLAR_DAILY_CLIP, SOLAR_DAILY_CLIP)
    solar = SOLAR_LEVEL_GAIN * (f81 - 70.0) / 100.0 + SOLAR_DAILY_GAIN * daily_departure / 100.0

    storm_strength = np.log1p(smoothed_ap(sw["ap"].to_numpy(float)) / 8.0)
    storm = STORM_GAIN * storm_strength * (1.0 + STORM_ALT_SLOPE * (altitude_km - REF_ALT_KM))

    scale_height = SCALE_HEIGHT_BASE_KM + SCALE_HEIGHT_SLOPE * (f81 - 70.0)
    altitude = -(altitude_km - REF_ALT_KM) / scale_height

    unobserved_sigma = UNOBS_SIGMA * (1.0 + UNOBS_STORM_BOOST * storm_strength)
    return np.log(RHO_REF) + solar + storm + altitude + unobserved_sigma * unobserved


# -----------------------------------------------------------------------------
# Step 2: drag -> along-track acceleration, and its time integrals
# -----------------------------------------------------------------------------
def speed_squared_m2_s2(altitude_km: np.ndarray) -> np.ndarray:
    """Circular-orbit speed squared, v^2 = mu / a."""
    return MU_KM3_S2 / (EARTH_RADIUS_KM + altitude_km) * 1.0e6


def along_track_accel_kmh2(rho: np.ndarray, ballistic: float, altitude_km: np.ndarray) -> np.ndarray:
    """s'' = (3/2) rho B v^2, in km/h^2 (see module docstring, step 2)."""
    return 1.5 * rho * ballistic * speed_squared_m2_s2(altitude_km) * MS2_TO_KMH2


def cumulative_integrals(accel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and second time-integral of the acceleration at the grid nodes.

    The acceleration is treated as constant inside each 3 h cell, so inside
    cell k:  I1(t) = I1[k] + a[k] dt,   I2(t) = I2[k] + I1[k] dt + a[k] dt^2/2.
    I1 is a velocity-like quantity (km/h), I2 a position-like one (km).
    """
    dt = GRID_STEP_H
    i1 = np.concatenate([[0.0], np.cumsum(accel * dt)])
    i2 = np.concatenate([[0.0], np.cumsum(i1[:-1] * dt + 0.5 * accel * dt**2)])
    return i1, i2


def integrals_at(t_hours: np.ndarray, accel: np.ndarray, i1: np.ndarray, i2: np.ndarray):
    """Evaluate I1 and I2 exactly at arbitrary times (hours since GRID_START)."""
    cell = np.floor(t_hours / GRID_STEP_H).astype(int)
    dt = t_hours - cell * GRID_STEP_H
    first = i1[cell] + accel[cell] * dt
    second = i2[cell] + i1[cell] * dt + 0.5 * accel[cell] * dt**2
    return first, second


# -----------------------------------------------------------------------------
# Space-weather features over windows (same rules as spaceweather.summarize_window)
# -----------------------------------------------------------------------------
def window_cells(start_s: np.ndarray, end_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last 3 h cell that overlap the window [start, end).

    Times are whole seconds since GRID_START. A zero-length window still
    returns the one cell that contains `start`, as summarize_window does.
    """
    first = start_s // GRID_STEP_S
    last = np.maximum(first, (end_s - 1) // GRID_STEP_S)
    return first, last


def window_mean(values: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Mean of values[first..last] for many windows at once, via a running sum."""
    running = np.concatenate([[0.0], np.cumsum(values)])
    return (running[last + 1] - running[first]) / (last - first + 1)


def window_max(values: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Max of values[first..last] for many windows at once.

    Windows of the same horizon have one of two lengths, so we loop over the
    few distinct lengths and take a sliding maximum for each.
    """
    out = np.empty(len(first))
    length = last - first + 1
    for n_cells in np.unique(length):
        sliding = np.lib.stride_tricks.sliding_window_view(values, int(n_cells)).max(axis=1)
        rows = length == n_cells
        out[rows] = sliding[first[rows]]
    return out


def summarize_windows(sw: pd.DataFrame, start_s: np.ndarray, end_s: np.ndarray, prefix: str = "") -> dict:
    """Vectorised version of spaceweather.summarize_window (tested to agree)."""
    first, last = window_cells(start_s, end_s)
    kp_max = window_max(sw["kp"].to_numpy(float), first, last)
    return {
        prefix + "ap_mean": window_mean(sw["ap"].to_numpy(float), first, last),
        prefix + "ap_max": window_max(sw["ap"].to_numpy(float), first, last),
        prefix + "kp_max": kp_max,
        prefix + "f107_mean": window_mean(sw["f107"].to_numpy(float), first, last),
        prefix + "f107_81_mean": window_mean(sw["f107_81"].to_numpy(float), first, last),
        prefix + "storm": (kp_max >= spaceweather.STORM_KP).astype(float),
    }


# -----------------------------------------------------------------------------
# Steps 3-5: one satellite
# -----------------------------------------------------------------------------
def make_epochs_s(start: pd.Timestamp, end: pd.Timestamp, rng: np.random.Generator) -> np.ndarray:
    """TLE epoch times as whole seconds since GRID_START: gaps of 12-24 h."""
    n_max = int((end - start).total_seconds() / (12 * 3600)) + 1
    gaps_s = rng.integers(12 * 3600, 24 * 3600, size=n_max)
    first_s = int((start - GRID_START).total_seconds())
    epochs = first_s + np.cumsum(gaps_s)
    return epochs[epochs < int((end - GRID_START).total_seconds())]


def simulate_satellite(
    key: str,
    sw: pd.DataFrame,
    shared_noise: np.ndarray,
    seed: int,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp = EPOCH_END,
) -> pd.DataFrame:
    """All rows (epochs x horizons) for one satellite."""
    params = SAT_PARAMS[key]
    sat = schema.SATELLITES[key]
    # A separate random stream per satellite: adding or removing a satellite
    # does not change the others.
    rng = np.random.default_rng([seed, sat.norad_id])

    # --- continuous-time part, on the 3 h grid ---
    year_nodes, altitude_nodes = zip(*params["altitude_nodes"])
    altitude_grid = np.interp(decimal_year(sw.index), year_nodes, altitude_nodes)
    unobserved = UNOBS_SHARED * shared_noise + UNOBS_OWN * red_noise(len(sw), rng)
    rho = np.exp(log_density(sw, altitude_grid, unobserved))
    accel = along_track_accel_kmh2(rho, params["ballistic"], altitude_grid)
    i1, i2 = cumulative_integrals(accel)

    # --- per-epoch quantities ---
    sat_start = max(pd.Timestamp(params["start"]), start) if start is not None else pd.Timestamp(params["start"])
    t0_s = make_epochs_s(sat_start, end, rng)
    n_epochs = len(t0_s)
    t0_h = t0_s / 3600.0

    # What the TLE fit "saw": the mean acceleration over the look-back window.
    i1_at_t0, i2_at_t0 = integrals_at(t0_h, accel, i1, i2)
    i1_before, _ = integrals_at(t0_h - schema.PRE_WINDOW_H, accel, i1, i2)
    accel_seen = (i1_at_t0 - i1_before) / schema.PRE_WINDOW_H
    accel_fit = accel_seen * np.exp(FIT_NOISE * rng.standard_normal(n_epochs))

    altitude = np.interp(t0_h / GRID_STEP_H, np.arange(len(sw)), altitude_grid)
    semi_major_km = EARTH_RADIUS_KM + altitude
    mean_motion_rad_s = np.sqrt(MU_KM3_S2 / semi_major_km**3)
    mean_motion_rad_h = mean_motion_rad_s * 3600.0

    # B*: the fitted drag level expressed the way SGP4 stores it.
    rho_fit = accel_fit / (1.5 * params["ballistic"] * speed_squared_m2_s2(altitude) * MS2_TO_KMH2)
    rho_static = STATIC_RHO_REF * ((REF_ALT_KM - SGP4_S_KM) / (altitude - SGP4_S_KM)) ** 4
    bstar = params["ballistic"] / BSTAR_FACTOR * rho_fit / rho_static
    bstar = bstar * np.exp(BSTAR_NOISE * rng.standard_normal(n_epochs))

    # The TLE's own errors at epoch (position offset and rate), per epoch.
    epoch_offset = EPOCH_BIAS_KM + EPOCH_SIGMA_KM * rng.standard_normal(n_epochs)
    epoch_rate = RATE_SIGMA_KM_PER_DAY / 24.0 * rng.standard_normal(n_epochs)  # km/h
    radial_offset = RADIAL_SIGMA_KM * rng.standard_normal(n_epochs)

    # Fake maneuvers: at a random time after epoch the truth starts drifting.
    has_maneuver = rng.random(n_epochs) < MANEUVER_PROBABILITY
    maneuver_time_h = rng.uniform(0.0, max(schema.HORIZONS_H), n_epochs)
    maneuver_drift = MANEUVER_DRIFT_KM_PER_DAY / 24.0 * rng.standard_normal(n_epochs)  # km/h

    eccentricity = np.abs(0.0008 + 0.0003 * rng.standard_normal(n_epochs))
    inclination = params["inclination"] + 0.002 * rng.standard_normal(n_epochs)
    pre = summarize_windows(sw, t0_s - int(schema.PRE_WINDOW_H * 3600), t0_s, prefix="pre_")

    # --- one block of rows per horizon ---
    blocks = []
    for horizon_h in schema.HORIZONS_H:
        i1_end, i2_end = integrals_at(t0_h + horizon_h, accel, i1, i2)
        # Along-track distance drag really added over [t0, t0+h] ...
        true_drag_km = i2_end - i2_at_t0 - i1_at_t0 * horizon_h
        # ... and what SGP4 predicted with its constant fitted acceleration.
        sgp4_drag_km = (1.0 - SGP4_DRAG_DEFICIT) * 0.5 * accel_fit * horizon_h**2
        err_t = epoch_offset + epoch_rate * horizon_h + sgp4_drag_km - true_drag_km
        # d(err_t)/dh, needed for the radial error below (km/h).
        err_t_rate = epoch_rate + (1.0 - SGP4_DRAG_DEFICIT) * accel_fit * horizon_h - (i1_end - i1_at_t0)

        after_maneuver = has_maneuver & (horizon_h > maneuver_time_h)
        err_t = err_t + np.where(after_maneuver, maneuver_drift * (horizon_h - maneuver_time_h), 0.0)
        err_t = err_t + WHITE_SIGMA_KM * rng.standard_normal(n_epochs)

        # Orbit mechanics: an orbit that is higher by da drifts BACK along-track
        # at (3/2) n da, so a drift rate implies a radial offset of -(2/(3n)) rate.
        err_r = -2.0 / (3.0 * mean_motion_rad_h) * err_t_rate + radial_offset
        err_r = err_r + WHITE_SIGMA_KM * rng.standard_normal(n_epochs)
        err_n = CROSS_SIGMA_KM * np.sqrt(1.0 + horizon_h / 168.0) * rng.standard_normal(n_epochs)

        window = summarize_windows(sw, t0_s, t0_s + int(horizon_h * 3600))
        block = {
            "t0_s": t0_s,
            "horizon_h": np.full(n_epochs, horizon_h),
            "mean_motion_rev_day": mean_motion_rad_s * 86400.0 / (2.0 * np.pi),
            "eccentricity": eccentricity,
            "inclination_deg": inclination,
            "bstar": bstar,
            "altitude_km": altitude,
            "ap_mean": window["ap_mean"],
            "ap_max": window["ap_max"],
            "kp_max": window["kp_max"],
            "f107_mean": window["f107_mean"],
            "f107_81_mean": window["f107_81_mean"],
            "storm": window["storm"],
            "pre_ap_mean": pre["pre_ap_mean"],
            "pre_ap_max": pre["pre_ap_max"],
            "pre_f107_mean": pre["pre_f107_mean"],
            "err_r_km": err_r,
            "err_t_km": err_t,
            "err_n_km": err_n,
            "maneuver_flag": after_maneuver,
        }
        blocks.append(pd.DataFrame(block))

    rows = pd.concat(blocks, ignore_index=True)
    rows["satellite"] = key
    rows["norad_id"] = sat.norad_id
    rows["t0"] = GRID_START + pd.to_timedelta(rows["t0_s"], unit="s")
    rows["t_pred"] = rows["t0"] + pd.to_timedelta(rows["horizon_h"], unit="h")
    rows["data_kind"] = DATA_KIND
    rows = rows.sort_values(["t0", "horizon_h"]).reset_index(drop=True)
    return rows[schema.ALL_COLUMNS]


def generate(
    seed: int = SEED,
    satellites: list[str] | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp = EPOCH_END,
) -> pd.DataFrame:
    """Build the whole synthetic error dataset. Same seed -> identical output."""
    sw = load_grid()
    # The part of the unobserved density variation that all satellites share.
    shared_noise = red_noise(len(sw), np.random.default_rng(seed))
    keys = satellites if satellites is not None else list(schema.SATELLITES)
    parts = [simulate_satellite(key, sw, shared_noise, seed, start, end) for key in keys]
    data = pd.concat(parts, ignore_index=True)
    assert list(data.columns) == schema.ALL_COLUMNS
    assert not data[schema.FEATURE_COLUMNS + schema.TARGET_COLUMNS].isna().any().any()
    return data


# -----------------------------------------------------------------------------
# Data card
# -----------------------------------------------------------------------------
def data_card(data: pd.DataFrame) -> str:
    """A markdown description of the file: rows, coverage, storm counts, caveats."""
    seven_day = data[data["horizon_h"] == max(schema.HORIZONS_H)]
    lines = [
        "# DATA CARD - SYNTHETIC error dataset (NOT real measurements)",
        "",
        "**This file is simulated.** It has the same columns as the real",
        "SGP4-vs-precise-orbit error dataset will have, and is used only to build",
        "and test the modelling pipeline. Every row has `data_kind = \"synthetic\"`.",
        "No number derived from it says anything about real satellites.",
        "",
        f"- File: `data/processed/{OUTPUT_PATH.name}`",
        f"- Generator: `python -m dragnet.synthetic` (seed {SEED}, deterministic)",
        f"- Rows: {len(data):,} (one per satellite x TLE epoch x horizon)",
        f"- Epochs: {len(seven_day):,}; horizons (h): {list(schema.HORIZONS_H)}",
        f"- Rows flagged as maneuver: {int(data['maneuver_flag'].sum()):,}",
        "- Real ingredient: the observed CelesTrak space-weather record (F10.7, Ap, Kp).",
        "- Simulated: altitudes, ballistic coefficients, density, the TLE fit, all errors.",
        "",
        "## Coverage per satellite",
        "",
        "| satellite | role | first t0 | last t0 | epochs | rows | altitude range (km) |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, group in data.groupby("satellite", sort=False):
        lines.append(
            f"| {key} | {schema.SATELLITES[key].role} | {group['t0'].min():%Y-%m-%d} | "
            f"{group['t0'].max():%Y-%m-%d} | {group['t0'].nunique():,} | {len(group):,} | "
            f"{group['altitude_km'].min():.0f}-{group['altitude_km'].max():.0f} |"
        )

    lines += [
        "",
        "## Storm counts",
        "",
        "Counted on 7-day forecast windows (one per epoch), all satellites. The",
        "storms themselves are real (observed Kp); the errors they cause here are simulated.",
        "",
        "| year(s) of t0 | epochs | window Kp max >= 5 | window Kp max >= 7 |",
        "|---|---|---|---|",
    ]
    year = seven_day["t0"].dt.year
    for label, first, last in [("2014-2021", 2014, 2021), ("2022", 2022, 2022), ("2023-2024", 2023, 2024)]:
        block = seven_day[(year >= first) & (year <= last)]
        lines.append(
            f"| {label} | {len(block):,} | {int((block['kp_max'] >= 5).sum()):,} | "
            f"{int((block['kp_max'] >= 7).sum()):,} |"
        )
    daily = spaceweather.load_daily().loc["2014-01-01":"2024-12-31"]
    lines += [
        "",
        f"Distinct calendar days 2014-2024 with Kp >= 5: {int((daily['kp_max'] >= 5).sum())}; "
        f"with Kp >= 7: {int((daily['kp_max'] >= 7).sum())}. Many epochs share each storm,",
        "so the epoch counts above overstate the number of independent storm events.",
        "",
        "## Along-track error size (absolute value, km, non-maneuver rows)",
        "",
        "| horizon (h) | median | 90th percentile | max |",
        "|---|---|---|---|",
    ]
    clean = data[~data["maneuver_flag"]]
    for horizon_h, group in clean.groupby("horizon_h"):
        size = group["err_t_km"].abs()
        lines.append(f"| {horizon_h:g} | {size.median():.2f} | {size.quantile(0.9):.2f} | {size.max():.1f} |")

    lines += [
        "",
        "## Generating equations",
        "",
        "On the 3-hourly space-weather grid, for each satellite (altitude `z`, ballistic",
        "coefficient `B = C_D A / m`):",
        "",
        "```",
        "ln rho(t) = ln(1e-13 kg/m^3)",
        f"          + {SOLAR_LEVEL_GAIN} * (F81 - 70)/100                      solar level",
        f"          + {SOLAR_DAILY_GAIN} * clip(F107[t - 1 day] - F81, +-{SOLAR_DAILY_CLIP:g})/100   daily solar",
        f"          + {STORM_GAIN} * ln(1 + ap_s/8) * (1 + (z - 450)/300)     storm heating",
        f"          - (z - 450) / ({SCALE_HEIGHT_BASE_KM:g} + {SCALE_HEIGHT_SLOPE} (F81 - 70))             altitude",
        f"          + {UNOBS_SIGMA} * (1 + {UNOBS_STORM_BOOST} ln(1 + ap_s/8)) * u(t)          unobserved",
        f"ap_s : Ap with a first-order lag of {STORM_LAG_H:g} h",
        f"u(t) : unit-variance red noise, correlation time {UNOBS_CORR_H:g} h,",
        f"       {UNOBS_SHARED} shared by all satellites + {UNOBS_OWN} per satellite (NOT in the features)",
        "",
        "a(t)   = (3/2) rho B v^2                 along-track acceleration from drag",
        f"a_fit  = mean of a over [t0 - {schema.PRE_WINDOW_H:g} h, t0] * exp(N(0, {FIT_NOISE}))   what the TLE fit saw",
        "err_t(h) = e0 + r h + (1 - beta) a_fit h^2/2 - double integral of a over [t0, t0+h]",
        f"           e0 ~ N({EPOCH_BIAS_KM}, {EPOCH_SIGMA_KM}) km, r ~ N(0, {RATE_SIGMA_KM_PER_DAY}) km/day, "
        f"beta = {SGP4_DRAG_DEFICIT}, + N(0, {WHITE_SIGMA_KM}) km white noise",
        f"err_r(h) = -(2 / (3 n)) d(err_t)/dh + N(0, {RADIAL_SIGMA_KM}) km per epoch + white noise",
        f"err_n(h) = N(0, {CROSS_SIGMA_KM}) * sqrt(1 + h/168) km",
        f"bstar    = (B / 12.741621) * rho_fit / rho_static(z) * exp(N(0, {BSTAR_NOISE})),",
        "           rho_static(z) = 4e-12 * ((450 - 78) / (z - 78))^4   (SGP4-shaped static profile)",
        f"maneuver : {MANEUVER_PROBABILITY:.1%} of epochs; at a random time in the 7 days the truth starts",
        f"           drifting along-track at N(0, {MANEUVER_DRIFT_KM_PER_DAY:g}) km/day; later rows get maneuver_flag = True",
        "```",
        "",
        "Sign convention: error = SGP4 - truth. A storm in the forecast window makes",
        "the true satellite run ahead of SGP4, so err_t is negative.",
        "",
        "## Limitations (read before quoting any number)",
        "",
        "- The learning problem is only as hard as we made it. The features contain",
        "  most of what drives the simulated error, by construction. Real errors also",
        "  depend on things absent here (local solar time, latitude, attitude, the real",
        "  TLE fitting process, tracking gaps), so real skill will very likely be lower.",
        "- The density model is a few lines, not NRLMSISE-00 or JB2008.",
        "- Altitude histories and ballistic coefficients are stylised, not the real ones.",
        "- The TLE fit is modelled as a plain average over 72 h. Real B* values are",
        "  noisier, can be negative, and the fit span varies.",
        "- Radial and cross-track errors have no once-per-orbit oscillation.",
        "- Maneuvers are flagged perfectly here. In the real pipeline they must be",
        "  detected, and the TLEs issued after a maneuver are also affected.",
        "- The four satellites share the same sky, so their errors are correlated;",
        "  the number of independent samples is much smaller than the row count.",
        "",
    ]
    return "\n".join(lines)


def main(output_path: Path = OUTPUT_PATH, card_path: Path = DATA_CARD_PATH) -> pd.DataFrame:
    data = generate()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(output_path, index=False)
    card = data_card(data)
    card_path.write_text(card, encoding="utf-8")
    print(f"[SYNTHETIC DATA] wrote {len(data):,} rows to {output_path}")
    print(f"[SYNTHETIC DATA] wrote data card to {card_path}\n")
    print(card)
    return data


if __name__ == "__main__":
    main()
