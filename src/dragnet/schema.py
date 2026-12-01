"""The shared contract: satellites, horizons, and the error-dataset columns.

Everything downstream (baselines, the network, calibration, the app) reads the
"error dataset": one row per (satellite, TLE epoch t0, horizon). The real
pipeline (build_dataset.py) and the synthetic stand-in (synthetic.py) both
produce exactly these columns, so models never need to know which one made
the file.

Sign convention (used everywhere):
    error = SGP4 position - true position, projected onto RTN at the TRUE position
    corrected prediction = SGP4 position - predicted error
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Satellite:
    key: str  # short id used in file names and the dataset
    name: str  # display name
    norad_id: int  # NORAD catalog number
    role: str  # "train" or "heldout" (held-out satellite generalization test)


# NORAD IDs verified against CelesTrak's GP catalog on 2026-12-01
# (https://celestrak.org/NORAD/elements/gp.php?CATNR=<id>&FORMAT=TLE).
# Note the trap: Swarm B is 39451 and Swarm A is 39452 (not alphabetical).
SATELLITES: dict[str, Satellite] = {
    "swarm_a": Satellite("swarm_a", "Swarm A", 39452, "train"),
    "swarm_c": Satellite("swarm_c", "Swarm C", 39453, "train"),
    "grace_fo_1": Satellite("grace_fo_1", "GRACE-FO 1", 43476, "train"),
    "swarm_b": Satellite("swarm_b", "Swarm B", 39451, "heldout"),
}

# Prediction horizons in hours: 0, 6 h, 12 h, 1 d, 2 d, 3 d, 5 d, 7 d.
HORIZONS_H: tuple[float, ...] = (0.0, 6.0, 12.0, 24.0, 48.0, 72.0, 120.0, 168.0)

# Length of the look-back window before the TLE epoch. A TLE's drag term B* is
# fitted to tracking data from the days before its epoch, so the conditions in
# this window describe the atmosphere the TLE "already knows about".
PRE_WINDOW_H: float = 72.0

ID_COLUMNS = ["satellite", "norad_id", "t0", "horizon_h", "t_pred"]

TLE_FEATURES = [
    "mean_motion_rev_day",  # revolutions per day
    "eccentricity",
    "inclination_deg",
    "bstar",  # SGP4 drag term, units 1/earth-radii
    "altitude_km",  # mean altitude derived from mean motion
]

# Space weather summarized over the forecast window [t0, t0 + horizon].
SW_FEATURES = ["ap_mean", "ap_max", "kp_max", "f107_mean", "f107_81_mean", "storm"]

# Space weather summarized over the look-back window [t0 - PRE_WINDOW_H, t0].
PRE_SW_FEATURES = ["pre_ap_mean", "pre_ap_max", "pre_f107_mean"]

# Model inputs. horizon_h is a feature too: errors grow with it.
FEATURE_COLUMNS = ["horizon_h"] + TLE_FEATURES + SW_FEATURES + PRE_SW_FEATURES

# Targets: SGP4 - truth in km, radial / along-track / cross-track.
TARGET_COLUMNS = ["err_r_km", "err_t_km", "err_n_km"]
PRIMARY_TARGET = "err_t_km"  # along-track: the one drag dominates

# Bookkeeping: maneuver_flag marks rows to exclude (thruster firings, not drag);
# data_kind is "synthetic" or "real" so no figure is ever mislabeled.
FLAG_COLUMNS = ["maneuver_flag", "data_kind"]

ALL_COLUMNS = ID_COLUMNS + TLE_FEATURES + SW_FEATURES + PRE_SW_FEATURES + TARGET_COLUMNS + FLAG_COLUMNS
