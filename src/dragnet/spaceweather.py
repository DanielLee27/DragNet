"""Space weather: load F10.7, Ap and Kp, and summarize them over time windows.

Source: CelesTrak's consolidated space-weather file (SW-All.csv). One row per
UTC day, holding eight 3-hourly Kp and Ap values plus the daily F10.7 solar
flux and its 81-day centered average.

Two things in the raw file are easy to get wrong:

* Kp is stored multiplied by 10 and rounded (43 means Kp = 4+, i.e. 4.33).
  We divide by 10 so Kp is on its usual 0-9 scale.
* The file runs decades into the future with *predicted* values. Those rows
  have F10.7_DATA_TYPE of PRD/PRM and empty Kp/Ap columns. We drop them so
  only observed data is ever used.

Why two tables? Geomagnetic activity (Kp/Ap) changes on a 3-hour cadence and
storms can come and go inside a day, while F10.7 is one measurement per day.
We build a single 3-hourly table and repeat the daily values across each day.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from dragnet import RAW_DIR

SW_URL = "https://celestrak.org/SpaceData/SW-All.csv"
SW_PATH = RAW_DIR / "SW-All.csv"

# Kp >= 5 is NOAA's threshold for a geomagnetic storm (G1 or stronger).
STORM_KP = 5.0
# Kp >= 7 is a strong storm (G3 or stronger); these are rare.
STRONG_STORM_KP = 7.0


def download_spaceweather(path: Path = SW_PATH, force: bool = False) -> Path:
    """Download the CelesTrak file once and cache it on disk."""
    path = Path(path)
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(SW_URL, timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def load_daily(path: Path = SW_PATH) -> pd.DataFrame:
    """Daily table of observed space weather, indexed by UTC date.

    Columns: f107, f107_81 (81-day centered average), ap_avg, kp_max, kp_sum.
    """
    raw = pd.read_csv(download_spaceweather(path), parse_dates=["DATE"])
    raw = raw[raw["F10.7_DATA_TYPE"].isin(["OBS", "INT"])]
    raw = raw.dropna(subset=["KP1", "AP1"])  # keep only days with observed Kp/Ap

    kp_cols = [f"KP{i}" for i in range(1, 9)]
    daily = pd.DataFrame(
        {
            "f107": raw["F10.7_OBS"].to_numpy(float),
            "f107_81": raw["F10.7_OBS_CENTER81"].to_numpy(float),
            "ap_avg": raw["AP_AVG"].to_numpy(float),
            "kp_max": raw[kp_cols].max(axis=1).to_numpy(float) / 10.0,
            "kp_sum": raw["KP_SUM"].to_numpy(float) / 10.0,
        },
        index=pd.DatetimeIndex(raw["DATE"], name="date"),
    )
    return daily.sort_index()


def load_3hourly(path: Path = SW_PATH) -> pd.DataFrame:
    """3-hourly table of observed space weather, indexed by interval START (UTC).

    Row at 2024-05-10 15:00 covers 15:00-18:00 UTC. Columns: kp, ap, f107,
    f107_81. The daily F10.7 values are repeated across the eight intervals.
    """
    raw = pd.read_csv(download_spaceweather(path), parse_dates=["DATE"])
    raw = raw[raw["F10.7_DATA_TYPE"].isin(["OBS", "INT"])]
    raw = raw.dropna(subset=["KP1", "AP1"]).sort_values("DATE")

    n = len(raw)
    kp = raw[[f"KP{i}" for i in range(1, 9)]].to_numpy(float) / 10.0  # (n, 8)
    ap = raw[[f"AP{i}" for i in range(1, 9)]].to_numpy(float)  # (n, 8)

    day = raw["DATE"].to_numpy("datetime64[ns]")
    offsets = np.arange(8) * np.timedelta64(3, "h")
    times = (day[:, None] + offsets[None, :]).reshape(-1)

    table = pd.DataFrame(
        {
            "kp": kp.reshape(-1),
            "ap": ap.reshape(-1),
            "f107": np.repeat(raw["F10.7_OBS"].to_numpy(float), 8),
            "f107_81": np.repeat(raw["F10.7_OBS_CENTER81"].to_numpy(float), 8),
        },
        index=pd.DatetimeIndex(times, name="time"),
    )
    assert len(table) == n * 8
    return table


def summarize_window(sw: pd.DataFrame, start, end) -> dict[str, float]:
    """Summarize 3-hourly space weather over the window [start, end).

    A 3-hour interval counts if it overlaps the window at all, so a zero-length
    window (start == end) still returns the conditions at that instant.

    Returns ap_mean, ap_max, kp_max, f107_mean, f107_81_mean, storm (0/1,
    1 if kp_max >= STORM_KP) and n_intervals. Values are NaN if the window
    falls outside the observed data.
    """
    start = pd.Timestamp(start)
    end = max(pd.Timestamp(end), start)
    first = start.floor("3h")
    # Label-based slice is inclusive on both ends; step back 1 ns from `end`
    # so an interval that *starts* exactly at `end` is excluded.
    last = max(first, (end - pd.Timedelta(1, "ns")).floor("3h"))
    window = sw.loc[first:last]

    if window.empty:
        nan = float("nan")
        return {
            "ap_mean": nan, "ap_max": nan, "kp_max": nan, "f107_mean": nan,
            "f107_81_mean": nan, "storm": nan, "n_intervals": 0,
        }

    kp_max = float(window["kp"].max())
    return {
        "ap_mean": float(window["ap"].mean()),
        "ap_max": float(window["ap"].max()),
        "kp_max": kp_max,
        "f107_mean": float(window["f107"].mean()),
        "f107_81_mean": float(window["f107_81"].mean()),
        "storm": float(kp_max >= STORM_KP),
        "n_intervals": int(len(window)),
    }


if __name__ == "__main__":
    daily = load_daily()
    three_hourly = load_3hourly()
    print(f"Daily rows:    {len(daily):>7}  {daily.index[0].date()} -> {daily.index[-1].date()}")
    print(f"3-hourly rows: {len(three_hourly):>7}")
    print("\nMay 2024 storm (should show Kp = 9):")
    print(daily.loc["2024-05-09":"2024-05-13"])
    print("\nSummary over 2024-05-10 00:00 -> 2024-05-12 00:00:")
    print(summarize_window(three_hourly, "2024-05-10", "2024-05-12"))
