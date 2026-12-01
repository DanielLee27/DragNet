"""DragNet level 1: a small network that predicts the SGP4 along-track error
AND how uncertain that prediction is.

Three pieces live here:

FeatureScaler
    Turns the feature columns into numbers a network trains well on. It reads
    NETWORK_INPUTS (schema.FEATURE_COLUMNS minus the orbit-shape columns; the
    comment at NETWORK_INPUTS says why) and works in four steps:
    1. Logs. Geomagnetic and drag inputs are heavy-tailed (Ap is usually 5,
       sometimes 400), so they are log-transformed.
    2. Changes instead of levels. What makes a TLE go wrong is the atmosphere
       in the forecast window being DIFFERENT from what the fit saw in the
       look-back window. So each forecast-window quantity is replaced by its
       change from the look-back window (a difference of logs = the log of a
       ratio). The look-back levels themselves stay as inputs.
    3. Clip to the training range. A network asked about inputs beyond
       anything it trained on answers with an arbitrary extrapolation. We
       hold every input at the edge of its training range instead (and
       calibrate.py raises an out-of-range flag for such rows). Clipping is
       done AFTER step 2 on purpose: clipping two levels separately would
       corrupt their ratio, even flip its sign.
    4. Standardise: shift and divide so each column has mean 0 and standard
       deviation 1 ON THE TRAINING SET. Validation and test rows use those
       same training numbers; using their own statistics would be a (small)
       look at the test set.

Target scalers (HorizonTargetScaler, DragTargetScaler)
    The along-track error is ~1 km at epoch and tens of km at 7 days, and
    several times larger at solar maximum than at solar minimum. Left alone,
    the loss would only care about long horizons and active years. So each
    row's target is divided by a "typical error size" for that row, fitted
    on the training set; the network learns a number of order 1 everywhere
    and predictions are multiplied back to km afterwards. Two versions:
    by horizon only (simplest), and by horizon and drag level (the one used;
    DragTargetScaler explains the physics).

HeteroscedasticMLP + gaussian_nll
    "Heteroscedastic" = the noise level differs from row to row. The network
    has two outputs: the mean mu and the log of the variance, log(sigma^2).
    Training minimises the Gaussian negative log-likelihood
        NLL = 0.5 * [ log(sigma^2) + (y - mu)^2 / sigma^2 + log(2 pi) ].
    The second term rewards a large sigma where the error is large; the first
    term punishes a large sigma everywhere. The balance point is the honest
    sigma. Predicting log(sigma^2) instead of sigma^2 keeps the variance
    positive without any constraint (exp of anything is > 0).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from dragnet import schema

# Which of schema.FEATURE_COLUMNS the network actually reads.
#
# The four orbit-shape columns are left out on purpose. With only three
# training satellites, (mean motion, altitude, inclination, eccentricity)
# take three clusters of values: they are a name tag for the satellite, and
# altitude also drifts steadily with calendar time as the orbits decay. A
# network given a name tag and a clock memorises per-satellite, per-period
# quirks and then mis-fires on a new satellite or a later year (measured: see
# the DECISIONS log). Altitude still enters the model, but only through
# physics: sgp4_drag_level() below uses it to scale the target.
ORBIT_SHAPE_COLUMNS = ["mean_motion_rev_day", "eccentricity", "inclination_deg", "altitude_km"]
NETWORK_INPUTS = [name for name in schema.FEATURE_COLUMNS if name not in ORBIT_SHAPE_COLUMNS]

# How each feature is transformed before standardising.
#   log1p : log(1 + x), for inputs >= 0 that span orders of magnitude
#   log   : log(x), for strictly positive inputs
#   symlog: sign(x) * log(1 + |x| / 1e-5), like a log but defined for negative
#           x too (real fitted B* values are occasionally negative)
#   none  : left as is
FEATURE_TRANSFORMS = {
    "horizon_h": "log1p",
    "bstar": "symlog",
    "ap_mean": "log1p",
    "ap_max": "log1p",
    "kp_max": "none",  # Kp is already a logarithmic scale
    "f107_mean": "log",
    "f107_81_mean": "log",
    "storm": "none",
    "pre_ap_mean": "log1p",
    "pre_ap_max": "log1p",
    "pre_f107_mean": "log",
}
# Step 2: forecast-window feature -> the look-back feature it is compared with.
# After the logs, (forecast - look-back) is the log of the ratio of the two.
CHANGE_FROM = {
    "ap_mean": "pre_ap_mean",
    "ap_max": "pre_ap_max",
    "f107_mean": "pre_f107_mean",
    "f107_81_mean": "pre_f107_mean",
}
SYMLOG_SCALE = 1.0e-5

# log-variance is clamped to this range (in scaled units) so one bad batch
# cannot send exp(log_var) to 0 or infinity early in training.
LOG_VAR_MIN, LOG_VAR_MAX = -10.0, 10.0


def transform_column(values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "log1p":
        return np.log1p(values)
    if kind == "log":
        return np.log(values)
    if kind == "symlog":
        return np.sign(values) * np.log1p(np.abs(values) / SYMLOG_SCALE)
    if kind == "none":
        return values
    raise ValueError(f"unknown transform {kind!r}")


class FeatureScaler:
    """Feature columns -> network inputs (see the module docstring, steps 1-4)."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = list(columns) if columns is not None else list(NETWORK_INPUTS)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.low: np.ndarray | None = None  # smallest training value of each input
        self.high: np.ndarray | None = None  # largest training value of each input

    def _logs_and_changes(self, data: pd.DataFrame) -> np.ndarray:
        """Steps 1 and 2: one column per feature, in the order of self.columns."""
        logged = {
            name: transform_column(data[name].to_numpy(float), FEATURE_TRANSFORMS[name])
            for name in self.columns
        }
        columns = []
        for name in self.columns:
            if name in CHANGE_FROM:
                columns.append(logged[name] - logged[CHANGE_FROM[name]])
            else:
                columns.append(logged[name])
        return np.column_stack(columns)

    def fit(self, train: pd.DataFrame) -> "FeatureScaler":
        values = self._logs_and_changes(train)
        self.low = values.min(axis=0)
        self.high = values.max(axis=0)
        self.mean = values.mean(axis=0)
        std = values.std(axis=0)
        # A column that never varies in training would divide by zero.
        self.std = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        assert self.mean is not None, "call fit() on the training set first"
        values = np.clip(self._logs_and_changes(data), self.low, self.high)  # step 3
        return ((values - self.mean) / self.std).astype(np.float32)  # step 4

    def to_dict(self) -> dict:
        return {
            "columns": self.columns,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "low": self.low.tolist(),
            "high": self.high.tolist(),
        }

    @classmethod
    def from_dict(cls, saved: dict) -> "FeatureScaler":
        scaler = cls(saved["columns"])
        scaler.mean = np.array(saved["mean"])
        scaler.std = np.array(saved["std"])
        scaler.low = np.array(saved["low"])
        scaler.high = np.array(saved["high"])
        return scaler


class HorizonTargetScaler:
    """Simplest choice: divide by the train-set RMS error at the row's horizon.

    RMS about zero (not the standard deviation about the mean) so that a
    scaled prediction of 0 still means "no correction = plain SGP4".

    Kept for comparison. Its weakness: the error size also depends strongly
    on the drag level, which rises several-fold from solar minimum to solar
    maximum. A scale that only knows the horizon is far too small at solar
    maximum, and the network would have to extrapolate that growth itself.
    """

    name = "horizon"

    def __init__(self):
        self.rms_km: dict[float, float] = {}

    def fit(self, train: pd.DataFrame, target: str = schema.PRIMARY_TARGET) -> "HorizonTargetScaler":
        for horizon_h, group in train.groupby("horizon_h"):
            self.rms_km[float(horizon_h)] = float(np.sqrt(np.mean(group[target].to_numpy(float) ** 2)))
        return self

    def scale_km(self, rows: pd.DataFrame) -> np.ndarray:
        """The km scale of each row."""
        return np.array([self.rms_km[float(h)] for h in rows["horizon_h"]])

    def to_dict(self) -> dict:
        return {"name": self.name, "rms_km": {str(h): s for h, s in self.rms_km.items()}}

    @classmethod
    def from_dict(cls, saved: dict) -> "HorizonTargetScaler":
        scaler = cls()
        scaler.rms_km = {float(h): float(s) for h, s in saved["rms_km"].items()}
        return scaler


def sgp4_drag_level(rows: pd.DataFrame) -> np.ndarray:
    """How much drag SGP4 itself expects for this TLE (arbitrary units).

    Inside SGP4 the drag acceleration is B* times a fixed density profile
    that falls off with height as (altitude - 78 km)^-4 (for orbits above
    about 156 km) and knows nothing about space weather. So
        drag level = |B*| * ((450 - 78) / (altitude - 78))^4
    is proportional to the along-track drag acceleration SGP4 is using; the
    450 km only fixes the units. |B*| because fitted B* is occasionally
    negative in real TLEs.
    """
    altitude_km = rows["altitude_km"].to_numpy(float)
    density_shape = ((450.0 - 78.0) / (altitude_km - 78.0)) ** 4
    return np.abs(rows["bstar"].to_numpy(float)) * density_shape


class DragTargetScaler:
    """Divide by a typical error size that depends on horizon AND drag level.

    Physical idea: the along-track error has two independent parts,
        an epoch part  - the TLE's own position error, about the same size
                         whatever the atmosphere is doing, and
        a drag part    - a mis-predicted drag, which can only be as large as
                         the drag itself. sgp4_drag_level() above measures
                         the drag SGP4 is assuming.
    Independent errors add in squares, so we model the typical size as
        scale(h, drag)^2 = epoch_km^2 + (gain[h] * drag_level)^2 .
    epoch_km is the train-set RMS error at horizon 0. gain[h] is one number
    per horizon chosen so the formula matches the train-set mean squared
    error at that horizon ("method of moments"):
        gain[h]^2 = sum(err^2 - epoch_km^2) / sum(drag_level^2)  over train rows at h.

    Why bother: at solar maximum the drag is several times larger than at
    solar minimum and so are the errors; a satellite 40 km higher has about
    half the drag. With this scale the network's job is the same order-1
    question for every year and satellite ("is the error larger or smaller
    than usual for this much drag?") instead of having to learn - and
    extrapolate - how the error grows with solar activity.
    """

    name = "drag"

    def __init__(self):
        self.epoch_km: float = 0.0
        self.gain: dict[float, float] = {}

    def fit(self, train: pd.DataFrame, target: str = schema.PRIMARY_TARGET) -> "DragTargetScaler":
        at_epoch = train[train["horizon_h"] == train["horizon_h"].min()]
        self.epoch_km = float(np.sqrt(np.mean(at_epoch[target].to_numpy(float) ** 2)))
        for horizon_h, group in train.groupby("horizon_h"):
            error_sq = group[target].to_numpy(float) ** 2
            drag_sq = sgp4_drag_level(group) ** 2
            gain_sq = np.sum(error_sq - self.epoch_km**2) / np.sum(drag_sq)
            # At the shortest horizons the drag part is too small to measure
            # and the estimate can come out slightly negative: use 0.
            self.gain[float(horizon_h)] = float(np.sqrt(max(gain_sq, 0.0)))
        return self

    def scale_km(self, rows: pd.DataFrame) -> np.ndarray:
        """The km scale of each row."""
        gain = np.array([self.gain[float(h)] for h in rows["horizon_h"]])
        drag_km = gain * sgp4_drag_level(rows)
        return np.sqrt(self.epoch_km**2 + drag_km**2)

    def to_dict(self) -> dict:
        return {"name": self.name, "epoch_km": self.epoch_km, "gain": {str(h): g for h, g in self.gain.items()}}

    @classmethod
    def from_dict(cls, saved: dict) -> "DragTargetScaler":
        scaler = cls()
        scaler.epoch_km = float(saved["epoch_km"])
        scaler.gain = {float(h): float(g) for h, g in saved["gain"].items()}
        return scaler


TARGET_SCALERS = {"horizon": HorizonTargetScaler, "drag": DragTargetScaler}


def target_scaler_from_dict(saved: dict):
    """Rebuild whichever target scaler was saved with the model."""
    return TARGET_SCALERS[saved["name"]].from_dict(saved)


class HeteroscedasticMLP(nn.Module):
    """Fully connected network: features -> (mean, log-variance)."""

    def __init__(self, n_features: int, hidden: int = 64, n_hidden_layers: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        width_in = n_features
        for _ in range(n_hidden_layers):
            layers.append(nn.Linear(width_in, hidden))
            layers.append(nn.SiLU())  # smooth ReLU-like activation
            width_in = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, 2)  # column 0: mean, column 1: log-variance

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.head(self.body(features))
        mean = out[:, 0]
        log_var = torch.clamp(out[:, 1], LOG_VAR_MIN, LOG_VAR_MAX)
        return mean, log_var


def gaussian_nll(mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Gaussian negative log-likelihood over the batch (see module docstring)."""
    squared_error = (target - mean) ** 2
    per_row = 0.5 * (log_var + squared_error / torch.exp(log_var) + math.log(2.0 * math.pi))
    return per_row.mean()
