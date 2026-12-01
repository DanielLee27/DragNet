"""Time-based train / validation / test split, plus the held-out satellite.

Why not a random split?
-----------------------
Consecutive TLE epochs are hours apart and their 7-day forecast windows
overlap, and all satellites fly through the same atmosphere at the same time.
If rows were split at random, a test row would nearly always have a training
row with almost the same space weather and almost the same error. The model
could then score well by memorising, and the test number would be a lie.

What we do instead
------------------
1. Split by the TLE epoch t0 into calendar blocks:
       train 2014-2021, validation 2022, test 2023-2024.
2. Purge: a row is kept only if EVERYTHING it touches lies inside its block,
   i.e. both its look-back window [t0 - 72 h, t0] (the pre_* features) and its
   forecast window [t0, t0 + horizon] (the other space-weather features and
   the target). Rows that straddle a boundary are dropped. So no stretch of
   space weather is ever shared between two blocks.
3. Held-out satellite (role "heldout", Swarm B): never in train or validation.
   It is evaluated on the test period only. Evaluating it on the training
   years would leak, because the other satellites saw that same sky then.
4. Rows flagged as maneuvers are removed everywhere (thruster firings are not
   drag, so they are not something this model should learn or be scored on).
"""

from __future__ import annotations

import pandas as pd

from dragnet import schema

# [start, end) of each block, by calendar time.
SPLIT_PERIODS: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {
    "train": (pd.Timestamp("2014-01-01"), pd.Timestamp("2022-01-01")),
    "val": (pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01")),
    "test": (pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")),
}

PRE_WINDOW = pd.Timedelta(hours=schema.PRE_WINDOW_H)


def satellites_with_role(role: str) -> list[str]:
    """Keys of the satellites whose role is "train" or "heldout"."""
    return [key for key, sat in schema.SATELLITES.items() if sat.role == role]


def inside_period(data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """True for rows whose look-back AND forecast windows lie inside [start, end).

    The forecast window is [t0, t_pred), so t_pred == end is still inside.
    """
    lookback_inside = (data["t0"] - PRE_WINDOW) >= start
    forecast_inside = data["t_pred"] <= end
    return lookback_inside & forecast_inside


def make_splits(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return {"train", "val", "test", "heldout"} -> rows of the error dataset.

    train / val / test hold only the role-"train" satellites. "heldout" holds
    the held-out satellite during the test period.
    """
    clean = data[~data["maneuver_flag"].astype(bool)]
    is_train_sat = clean["satellite"].isin(satellites_with_role("train"))
    is_heldout_sat = clean["satellite"].isin(satellites_with_role("heldout"))

    splits = {}
    for name, (start, end) in SPLIT_PERIODS.items():
        splits[name] = clean[is_train_sat & inside_period(clean, start, end)].copy()

    test_start, test_end = SPLIT_PERIODS["test"]
    splits["heldout"] = clean[is_heldout_sat & inside_period(clean, test_start, test_end)].copy()
    return splits


def describe_splits(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One line per split: rows, epochs, date range, storm counts."""
    lines = []
    for name, rows in splits.items():
        lines.append(
            {
                "split": name,
                "rows": len(rows),
                "epochs": rows.groupby("satellite")["t0"].nunique().sum(),
                "first_t0": rows["t0"].min(),
                "last_t_pred": rows["t_pred"].max(),
                "rows_kp>=5": int((rows["kp_max"] >= 5).sum()),
                "rows_kp>=7": int((rows["kp_max"] >= 7).sum()),
                "satellites": ",".join(sorted(rows["satellite"].unique())),
            }
        )
    return pd.DataFrame(lines)


if __name__ == "__main__":
    from dragnet.synthetic import OUTPUT_PATH

    table = describe_splits(make_splits(pd.read_parquet(OUTPUT_PATH)))
    print(table.to_string(index=False))
