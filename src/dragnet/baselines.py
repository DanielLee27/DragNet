"""The three baselines DragNet must be compared against (project brief 4.3).

Every model here answers the same question as DragNet: "what will the SGP4
along-track error (SGP4 - truth, km) be for this row?" The corrected
prediction is then  SGP4 - predicted error, so the error that remains is
    remaining = true error - predicted error.

1. Plain SGP4: predict 0. Nothing is corrected. Always reported.
2. Mean correction: predict the average training error at that horizon. Uses
   no space weather at all - it only removes a constant bias. If DragNet
   cannot beat this, the space-weather inputs are not helping.
3. Gradient-boosted trees (GBT) on exactly the same inputs as DragNet. On
   tabular data like this, boosted trees are usually as good as or better
   than a neural network and need almost no tuning. A tree only asks "is x
   above a threshold?", so logs and standardising make no difference to it,
   and outside the training range its prediction simply stays flat. It is
   the honest "do we even need a network?" test. It does not give an
   uncertainty, which is what DragNet adds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from dragnet import schema
from dragnet.model import DragTargetScaler, FeatureScaler

GBT_MAX_TREES = 600
GBT_SETTINGS = {
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    # sklearn's built-in early stopping holds out RANDOM training rows, which
    # is exactly the kind of split this project forbids. We switch it off and
    # choose the number of trees on the time-separated validation block below.
    "early_stopping": False,
    "random_state": 0,
}


def predict_sgp4_only(rows: pd.DataFrame) -> np.ndarray:
    """Baseline 1: no correction."""
    return np.zeros(len(rows))


class MeanPerHorizon:
    """Baseline 2: the mean training error at each horizon."""

    def __init__(self):
        self.mean_km: dict[float, float] = {}

    def fit(self, train: pd.DataFrame) -> "MeanPerHorizon":
        means = train.groupby("horizon_h")[schema.PRIMARY_TARGET].mean()
        self.mean_km = {float(h): float(m) for h, m in means.items()}
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return np.array([self.mean_km[float(h)] for h in rows["horizon_h"]])


class GradientBoostedTrees:
    """Baseline 3: HistGradientBoosting on the same inputs as DragNet.

    To make the comparison fair it gets exactly what DragNet gets: the same
    network inputs (model.FeatureScaler - the "change from look-back" inputs
    help trees too, because a tree cannot build a ratio of two columns by
    itself) and the same scaled target (model.DragTargetScaler).
    """

    def __init__(self):
        self.feature_scaler = FeatureScaler()
        self.target_scaler = DragTargetScaler()
        self.model: HistGradientBoostingRegressor | None = None
        self.n_trees: int | None = None

    def _fit_trees(self, train: pd.DataFrame, n_trees: int) -> HistGradientBoostingRegressor:
        model = HistGradientBoostingRegressor(max_iter=n_trees, **GBT_SETTINGS)
        target = train[schema.PRIMARY_TARGET].to_numpy(float) / self.target_scaler.scale_km(train)
        return model.fit(self.feature_scaler.transform(train), target)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "GradientBoostedTrees":
        self.feature_scaler.fit(train)
        self.target_scaler.fit(train)
        model = self._fit_trees(train, GBT_MAX_TREES)

        # staged_predict gives the prediction after 1, 2, 3, ... trees. Pick
        # the count with the smallest validation squared error, then keep
        # only that many trees.
        val_x = self.feature_scaler.transform(val)
        val_y = val[schema.PRIMARY_TARGET].to_numpy(float) / self.target_scaler.scale_km(val)
        val_mse = [np.mean((val_y - staged) ** 2) for staged in model.staged_predict(val_x)]
        self.n_trees = int(np.argmin(val_mse)) + 1
        self.model = self._fit_trees(train, self.n_trees)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        scaled = self.model.predict(self.feature_scaler.transform(rows))
        return scaled * self.target_scaler.scale_km(rows)
