"""Tests for dragnet.spaceweather.

Most tests use a tiny hand-written CSV in the layout of CelesTrak's
SW-All.csv, so they need neither the real file nor the internet. The last
group reads the real cached file (data/raw/SW-All.csv) and is skipped if it
has not been downloaded yet.
"""

import numpy as np
import pandas as pd
import pytest

from dragnet import spaceweather as sw

KP_COLUMNS = [f"KP{i}" for i in range(1, 9)]
AP_COLUMNS = [f"AP{i}" for i in range(1, 9)]


def make_csv(tmp_path):
    """Three observed days and one predicted day, in the real column layout.

    Day 1 (2024-01-01): quiet, every Kp = 10 (i.e. Kp 1.0), every Ap = 4.
    Day 2 (2024-01-02): Kp climbs 10, 20, ... 80; Ap = 10, 20, ... 80.
    Day 3 (2024-01-03): quiet again, but one interval at Kp = 50 (Kp 5.0).
    Day 4 (2024-01-04): a PREDICTED row: no Kp/Ap, F10.7 flagged "PRD".
    """
    rows = []
    kp_by_day = [[10] * 8, [10, 20, 30, 40, 50, 60, 70, 80], [10, 10, 10, 50, 10, 10, 10, 10]]
    ap_by_day = [[4] * 8, [10, 20, 30, 40, 50, 60, 70, 80], [4, 4, 4, 48, 4, 4, 4, 4]]
    f107_by_day = [100.0, 150.0, 200.0]
    for day, (kp, ap, f107) in enumerate(zip(kp_by_day, ap_by_day, f107_by_day), start=1):
        row = {"DATE": f"2024-01-0{day}", "KP_SUM": sum(kp), "AP_AVG": round(np.mean(ap)),
               "F10.7_OBS": f107, "F10.7_OBS_CENTER81": 140.0, "F10.7_DATA_TYPE": "OBS"}
        row.update(dict(zip(KP_COLUMNS, kp)))
        row.update(dict(zip(AP_COLUMNS, ap)))
        rows.append(row)
    rows.append({"DATE": "2024-01-04", "F10.7_OBS": 123.0, "F10.7_OBS_CENTER81": 140.0,
                 "F10.7_DATA_TYPE": "PRD"})  # Kp/Ap columns stay empty

    path = tmp_path / "SW-test.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def test_kp_is_divided_by_ten(tmp_path):
    """The file stores Kp x 10 (80 means Kp 8.0). We want the 0-9 scale."""
    daily = sw.load_daily(make_csv(tmp_path))
    assert daily.loc["2024-01-02", "kp_max"] == pytest.approx(8.0)
    assert daily.loc["2024-01-02", "kp_sum"] == pytest.approx(36.0)  # 1+2+...+8
    assert daily["kp_max"].max() <= 9.0

    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    assert three_hourly["kp"].max() == pytest.approx(8.0)


def test_ap_is_not_rescaled(tmp_path):
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    assert three_hourly.loc["2024-01-02 21:00", "ap"] == pytest.approx(80.0)


def test_predicted_rows_are_excluded(tmp_path):
    """The real file runs years into the future with predictions (PRD/PRM).
    Using them would leak guesses into the data as if they were measurements."""
    path = make_csv(tmp_path)
    daily = sw.load_daily(path)
    three_hourly = sw.load_3hourly(path)

    assert len(daily) == 3
    assert daily.index.max() == pd.Timestamp("2024-01-03")
    assert len(three_hourly) == 3 * 8
    assert three_hourly.index.max() == pd.Timestamp("2024-01-03 21:00")
    assert not three_hourly.isna().any().any()


def test_3hourly_rows_are_labelled_by_interval_start(tmp_path):
    """KP1 covers 00:00-03:00, KP2 03:00-06:00, ... KP8 21:00-24:00 UTC."""
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    day2 = three_hourly.loc["2024-01-02"]

    assert list(day2.index.hour) == [0, 3, 6, 9, 12, 15, 18, 21]
    assert list(day2["kp"]) == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    # The daily F10.7 value is repeated in all eight intervals of its day.
    assert (day2["f107"] == 150.0).all()
    assert three_hourly.index.is_monotonic_increasing


# --------------------------------------------------------------------------
# Window summaries
# --------------------------------------------------------------------------
def test_window_statistics(tmp_path):
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    # Whole of day 2: eight intervals.
    summary = sw.summarize_window(three_hourly, "2024-01-02 00:00", "2024-01-03 00:00")
    assert summary["n_intervals"] == 8
    assert summary["ap_mean"] == pytest.approx(45.0)  # mean of 10..80
    assert summary["ap_max"] == pytest.approx(80.0)
    assert summary["kp_max"] == pytest.approx(8.0)
    assert summary["f107_mean"] == pytest.approx(150.0)
    assert summary["f107_81_mean"] == pytest.approx(140.0)
    assert summary["storm"] == 1.0


def test_window_end_is_exclusive(tmp_path):
    """[00:00, 03:00) is exactly one interval; the one starting at 03:00 is out."""
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    one = sw.summarize_window(three_hourly, "2024-01-02 00:00", "2024-01-02 03:00")
    assert one["n_intervals"] == 1
    assert one["kp_max"] == pytest.approx(1.0)

    # One second longer and the next interval is touched.
    two = sw.summarize_window(three_hourly, "2024-01-02 00:00", "2024-01-02 03:00:01")
    assert two["n_intervals"] == 2
    assert two["kp_max"] == pytest.approx(2.0)


def test_window_start_inside_an_interval_includes_that_interval(tmp_path):
    """A window starting at 04:30 overlaps the 03:00-06:00 interval."""
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    summary = sw.summarize_window(three_hourly, "2024-01-02 04:30", "2024-01-02 07:00")
    assert summary["n_intervals"] == 2  # 03:00-06:00 and 06:00-09:00
    assert summary["ap_mean"] == pytest.approx(25.0)  # mean of 20 and 30


def test_zero_length_window_gives_conditions_at_that_instant(tmp_path):
    """Horizon 0 in the dataset: start == end must still return one interval."""
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    summary = sw.summarize_window(three_hourly, "2024-01-02 10:00", "2024-01-02 10:00")
    assert summary["n_intervals"] == 1
    assert summary["kp_max"] == pytest.approx(4.0)  # the 09:00-12:00 interval


def test_window_spanning_midnight_mixes_two_days_of_f107(tmp_path):
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    # Last interval of day 1 (F10.7 = 100) + first of day 2 (F10.7 = 150).
    summary = sw.summarize_window(three_hourly, "2024-01-01 21:00", "2024-01-02 03:00")
    assert summary["n_intervals"] == 2
    assert summary["f107_mean"] == pytest.approx(125.0)


def test_storm_flag_threshold_is_kp_5(tmp_path):
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    quiet = sw.summarize_window(three_hourly, "2024-01-01 00:00", "2024-01-02 00:00")
    exactly_5 = sw.summarize_window(three_hourly, "2024-01-03 00:00", "2024-01-04 00:00")
    assert quiet["storm"] == 0.0
    assert exactly_5["kp_max"] == pytest.approx(5.0)
    assert exactly_5["storm"] == 1.0  # Kp >= 5 counts (NOAA G1)


def test_window_outside_the_data_is_nan(tmp_path):
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    summary = sw.summarize_window(three_hourly, "2030-01-01", "2030-01-02")
    assert summary["n_intervals"] == 0
    assert np.isnan(summary["ap_mean"]) and np.isnan(summary["storm"])


def test_partly_covered_window_reports_fewer_intervals(tmp_path):
    """Documents current behaviour: a window that runs past the end of the
    observed data is summarised over the part that exists, without NaN. The
    only sign is n_intervals (here 8 of the 16 asked for). build_dataset.py
    checks n_intervals for this reason."""
    three_hourly = sw.load_3hourly(make_csv(tmp_path))
    summary = sw.summarize_window(three_hourly, "2024-01-03 00:00", "2024-01-05 00:00")
    assert summary["n_intervals"] == 8
    assert not np.isnan(summary["ap_mean"])


def test_download_uses_the_cache_and_not_the_network(tmp_path, monkeypatch):
    path = make_csv(tmp_path)

    def no_network(*args, **kwargs):
        raise AssertionError("must not download when the file exists")

    monkeypatch.setattr(sw.requests, "get", no_network)
    assert sw.download_spaceweather(path) == path


# --------------------------------------------------------------------------
# The real file
# --------------------------------------------------------------------------
needs_real_file = pytest.mark.skipif(
    not sw.SW_PATH.exists(), reason="data/raw/SW-All.csv not downloaded yet"
)


@needs_real_file
def test_real_file_may_2024_storm_reaches_kp_9():
    """The 10-11 May 2024 "Gannon" storm was the strongest since 2003 (G5).
    Kp must reach 9.0 (the top of the scale) and Ap 400."""
    three_hourly = sw.load_3hourly()
    storm = three_hourly.loc["2024-05-10":"2024-05-11"]
    assert storm["kp"].max() == pytest.approx(9.0)
    assert storm["ap"].max() == pytest.approx(400.0)

    daily = sw.load_daily()
    assert daily.loc["2024-05-11", "kp_max"] == pytest.approx(9.0)
    assert daily.loc["2024-05-09", "kp_max"] < 5.0  # the day before was quiet

    summary = sw.summarize_window(three_hourly, "2024-05-10", "2024-05-12")
    assert summary["n_intervals"] == 16
    assert summary["storm"] == 1.0 and summary["kp_max"] == pytest.approx(9.0)


@needs_real_file
def test_real_file_is_clean_and_on_the_right_scales():
    three_hourly = sw.load_3hourly()
    assert three_hourly.index.is_unique and three_hourly.index.is_monotonic_increasing
    assert three_hourly["kp"].between(0.0, 9.0).all()
    assert three_hourly["ap"].between(0.0, 400.0).all()
    # F10.7 normally stays between ~60 (solar minimum) and ~400. Checked for
    # the Swarm era only (launch: Nov 2013). Before that the file contains six
    # days above 500 (e.g. 938.6 on 2011-03-07): a solar flare happened during
    # the daily noon measurement. These are real file contents, not a parsing
    # error, but they are not the slowly-varying flux a model expects.
    swarm_era = three_hourly.loc["2013-11-22":]
    assert swarm_era["f107"].between(50.0, 450.0).all()
    assert not swarm_era.isna().any().any()
    # No predicted rows: nothing later than today.
    assert three_hourly.index.max() <= pd.Timestamp.now("UTC").tz_localize(None)
    # Every day has exactly eight 3-hour intervals.
    assert len(three_hourly) == 8 * len(sw.load_daily())


@pytest.mark.network
def test_fresh_download_has_the_expected_columns(tmp_path):
    path = sw.download_spaceweather(tmp_path / "SW-All.csv")
    header = path.read_text().splitlines()[0].split(",")
    for column in ["DATE", "KP1", "KP8", "AP1", "AP_AVG", "F10.7_OBS",
                   "F10.7_OBS_CENTER81", "F10.7_DATA_TYPE"]:
        assert column in header
