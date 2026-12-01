"""The split must not leak: these tests are the proof.

They run on a freshly generated SYNTHETIC dataset (2 s) so they exercise the
real column types, and on a tiny hand-made table for the boundary rules.
"""

import pandas as pd
import pytest

from dragnet import schema, splits, synthetic


@pytest.fixture(scope="module")
def parts():
    return splits.make_splits(synthetic.generate())


def tiny_row(satellite, t0, horizon_h, maneuver=False):
    t0 = pd.Timestamp(t0)
    return {
        "satellite": satellite,
        "t0": t0,
        "horizon_h": horizon_h,
        "t_pred": t0 + pd.Timedelta(hours=horizon_h),
        "maneuver_flag": maneuver,
        "kp_max": 1.0,
    }


def test_all_splits_are_non_empty(parts):
    for name in ["train", "val", "test", "heldout"]:
        assert len(parts[name]) > 1000, name


def test_no_test_period_data_in_train_or_val(parts):
    test_start = splits.SPLIT_PERIODS["test"][0]
    val_start = splits.SPLIT_PERIODS["val"][0]
    # Nothing a training row touches (features or target) reaches validation,
    # and nothing a validation row touches reaches the test period.
    assert parts["train"]["t_pred"].max() <= val_start
    assert parts["val"]["t_pred"].max() <= test_start
    assert parts["train"]["t0"].max() < val_start
    assert parts["val"]["t0"].max() < test_start


def test_no_window_overlap_across_boundaries(parts):
    """Each row's full footprint [t0 - 72 h, t_pred] lies inside its own block."""
    lookback = pd.Timedelta(hours=schema.PRE_WINDOW_H)
    for name in ["train", "val", "test"]:
        start, end = splits.SPLIT_PERIODS[name]
        assert (parts[name]["t0"] - lookback).min() >= start, name
        assert parts[name]["t_pred"].max() <= end, name
    # The blocks themselves do not overlap, so neither can the footprints.
    assert splits.SPLIT_PERIODS["train"][1] <= splits.SPLIT_PERIODS["val"][0]
    assert splits.SPLIT_PERIODS["val"][1] <= splits.SPLIT_PERIODS["test"][0]


def test_heldout_satellite_absent_from_train_and_val(parts):
    heldout = set(splits.satellites_with_role("heldout"))
    assert heldout == {"swarm_b"}
    for name in ["train", "val", "test"]:
        assert heldout.isdisjoint(parts[name]["satellite"].unique()), name
    assert set(parts["heldout"]["satellite"].unique()) == heldout


def test_heldout_satellite_is_only_evaluated_in_the_test_period(parts):
    start, end = splits.SPLIT_PERIODS["test"]
    assert (parts["heldout"]["t0"] - pd.Timedelta(hours=schema.PRE_WINDOW_H)).min() >= start
    assert parts["heldout"]["t_pred"].max() <= end


def test_no_row_is_in_two_splits(parts):
    keys = [
        set(zip(rows["satellite"], rows["t0"], rows["horizon_h"]))
        for rows in parts.values()
    ]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert keys[i].isdisjoint(keys[j])


def test_maneuver_rows_are_excluded(parts):
    for rows in parts.values():
        assert not rows["maneuver_flag"].any()


def test_boundary_rules_on_a_hand_made_table():
    table = pd.DataFrame(
        [
            tiny_row("swarm_a", "2021-12-20", 168),  # ends 27 Dec: train
            tiny_row("swarm_a", "2021-12-28", 24),  # ends 29 Dec: train
            tiny_row("swarm_a", "2021-12-28", 168),  # crosses into 2022: dropped
            tiny_row("swarm_a", "2022-01-02", 24),  # look-back reaches 2021: dropped
            tiny_row("swarm_a", "2022-01-05", 24),  # val
            tiny_row("swarm_a", "2022-12-30", 72),  # crosses into 2023: dropped
            tiny_row("swarm_a", "2023-06-01", 24, maneuver=True),  # maneuver: dropped
            tiny_row("swarm_a", "2024-05-09", 168),  # test
            tiny_row("swarm_b", "2016-03-01", 24),  # held-out sat in train years: dropped
            tiny_row("swarm_b", "2024-05-09", 168),  # heldout
        ]
    )
    result = splits.make_splits(table)
    assert list(result["train"]["t0"].dt.strftime("%Y-%m-%d")) == ["2021-12-20", "2021-12-28"]
    assert list(result["train"]["horizon_h"]) == [168, 24]
    assert list(result["val"]["t0"].dt.strftime("%Y-%m-%d")) == ["2022-01-05"]
    assert list(result["test"]["t0"].dt.strftime("%Y-%m-%d")) == ["2024-05-09"]
    assert list(result["heldout"]["satellite"]) == ["swarm_b"]
    assert sum(len(rows) for rows in result.values()) == 5
