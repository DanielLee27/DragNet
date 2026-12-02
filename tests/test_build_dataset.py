"""Closed-loop test of the real dataset builder, with fabricated inputs.

No real orbit files or TLE history are needed. We take one real TLE, move its
epoch to 8 May 2024, and invent a "true" orbit that is simply SGP4 one second
later. The satellite is then exactly one second (about 7.6 km) AHEAD of SGP4
along its track, so the builder must report

    along-track error = SGP4 - truth = about -7.6 km,  radial and cross-track ~ 0

at every horizon. If a frame, a time scale or a sign were wrong anywhere in the
chain (SGP4 -> TEME -> GCRS, truth -> ITRS -> interpolation -> GCRS -> RTN),
this number would come out wrong.
"""

import numpy as np
import pandas as pd
import pytest

from dragnet import build_dataset as bd
from dragnet import frames, schema, tle
from dragnet import precise_orbits as po

# Swarm A TLE from CelesTrak (2026-12-01); the epoch field is replaced below.
LINE1 = "1 39452U 13067B   26335.25622497  .00006848  00000+0  11248-3 0  9990"
LINE2 = "2 39452  87.3325 354.1764 0002837  89.6675 270.4911 15.52173676732148"

TRUTH_LEAD_S = 1.0  # the fabricated truth is SGP4 this many seconds later


def with_checksum(line: str) -> str:
    """Recompute the last digit of a TLE line after editing it."""
    total = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68])
    return line[:68] + str(total % 10)


def make_tle(epoch_field: str = "24129.50000000", mean_motion: str | None = None) -> tle.TLE:
    """The Swarm A TLE with its epoch moved (default: 2024 day 129 = 8 May, 12:00 UTC)."""
    line1 = with_checksum(LINE1[:18] + epoch_field + LINE1[32:])
    line2 = LINE2 if mean_motion is None else with_checksum(LINE2[:52] + mean_motion + LINE2[63:])
    return tle.parse_tle(line1, line2, "SWARM A")


def fabricated_truth(record: tle.TLE) -> po.PreciseOrbit:
    """An Earth-fixed 'precise orbit' equal to SGP4 evaluated TRUTH_LEAD_S later.

    Only short stretches of 10 s nodes around each horizon are created; that
    is all the interpolator needs.
    """
    node_times = []
    for horizon_h in schema.HORIZONS_H:
        centre = record.epoch + pd.Timedelta(hours=horizon_h)
        node_times += [centre + pd.Timedelta(seconds=10 * k) for k in range(-10, 11)]
    node_times = pd.DatetimeIndex(node_times).to_numpy(dtype="datetime64[ns]")

    later = node_times + np.timedelta64(int(TRUTH_LEAD_S * 1e9), "ns")
    r_teme, v_teme = tle.propagate(record, later)
    # The satellite is at SGP4(t + lead) at time t, so rotate with the Earth's
    # orientation at t (node_times), not at the later time.
    r_itrs, v_itrs = frames.teme_to_itrs(r_teme, v_teme, node_times)
    return po.PreciseOrbit(
        sat_id="L47", time_system="UTC", frame="TEST",
        time_native=node_times, time_utc=node_times, pos_km=r_itrs, vel_km_s=v_itrs,
    )


def fake_spaceweather() -> pd.DataFrame:
    """Quiet 3-hourly table for 1-20 May 2024 with a Kp 9 storm on 10 May 15:00 - 11 May."""
    index = pd.date_range("2024-05-01", "2024-05-20 21:00", freq="3h")
    sw = pd.DataFrame({"kp": 2.0, "ap": 7.0, "f107": 180.0, "f107_81": 170.0}, index=index)
    storm = (index >= "2024-05-10 15:00") & (index < "2024-05-12")
    sw.loc[storm, ["kp", "ap"]] = [9.0, 400.0]
    return sw


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    record = make_tle()
    return bd.build_satellite(schema.SATELLITES["swarm_a"], [record], fabricated_truth(record),
                              fake_spaceweather())


def test_epoch_was_moved_correctly():
    assert make_tle().epoch == pd.Timestamp("2024-05-08 12:00:00")


def test_columns_and_row_count(table):
    assert list(table.columns) == schema.ALL_COLUMNS
    assert len(table) == len(schema.HORIZONS_H)
    assert (table["data_kind"] == "real").all()
    assert (table["satellite"] == "swarm_a").all()
    assert (table["t_pred"] - table["t0"] == pd.to_timedelta(table["horizon_h"], unit="h")).all()


def test_truth_one_second_ahead_gives_negative_along_track_error(table):
    """SGP4 - truth: truth is ahead, so along-track is about -(speed * 1 s)."""
    record = make_tle()
    _, v = tle.propagate(record, record.epoch)
    speed_km_s = float(np.linalg.norm(v))  # about 7.67 km/s
    assert np.allclose(table["err_t_km"], -speed_km_s * TRUTH_LEAD_S, atol=0.03)
    assert np.abs(table["err_r_km"]).max() < 0.03
    assert np.abs(table["err_n_km"]).max() < 0.001


def test_storm_flag_follows_the_forecast_window(table):
    """The storm starts 51 h after the epoch: only horizons of 72 h or more see it."""
    by_horizon = table.set_index("horizon_h")
    assert (by_horizon.loc[[0.0, 6.0, 12.0, 24.0, 48.0], "storm"] == 0).all()
    assert (by_horizon.loc[[72.0, 120.0, 168.0], "storm"] == 1).all()
    assert by_horizon.loc[168.0, "kp_max"] == 9.0
    assert by_horizon.loc[168.0, "ap_max"] == 400.0
    # The look-back window (5-8 May) was quiet.
    assert (table["pre_ap_max"] == 7.0).all()


def test_no_truth_means_no_row():
    """Horizons the orbit does not cover are skipped, never filled in."""
    record = make_tle()
    orbit = fabricated_truth(record)
    keep = orbit.time_utc <= (record.epoch + pd.Timedelta(hours=30)).to_datetime64()
    short = po.PreciseOrbit("L47", "UTC", "TEST", orbit.time_native[keep], orbit.time_utc[keep],
                            orbit.pos_km[keep], orbit.vel_km_s[keep])
    rows = bd.build_satellite(schema.SATELLITES["swarm_a"], [record], short, fake_spaceweather())
    assert sorted(rows["horizon_h"]) == [0.0, 6.0, 12.0, 24.0]


def test_incomplete_spaceweather_window_gives_nan():
    sw = fake_spaceweather()
    inside = bd.summarize_complete_window(sw, "2024-05-08", "2024-05-10")
    beyond = bd.summarize_complete_window(sw, "2024-05-19", "2024-05-25")
    assert inside["ap_mean"] == 7.0
    assert all(np.isnan(value) for value in beyond.values())


def test_maneuver_detection():
    epochs = pd.date_range("2024-05-01", periods=5, freq="D")
    smooth = [15.5200, 15.5201, 15.5202, 15.5203, 15.5204]  # slow decay: drag only
    raised = [15.5200, 15.5201, 15.5190, 15.5191, 15.5192]  # sudden drop: orbit raise
    assert bd.find_maneuver_intervals(epochs, smooth) == []
    assert bd.find_maneuver_intervals(epochs, raised) == [(epochs[1], epochs[2])]


def test_maneuver_flag_reaches_the_rows():
    """A burn between two TLEs flags rows whose windows overlap that interval."""
    before = make_tle("24129.50000000")
    after = make_tle("24130.50000000", mean_motion="15.52073676")  # mean motion dropped
    rows = bd.build_satellite(schema.SATELLITES["swarm_a"], [before, after],
                              fabricated_truth(before), fake_spaceweather())
    by_horizon = rows[rows["t0"] == before.epoch].set_index("horizon_h")["maneuver_flag"]
    # The window [t0 - 72 h, t_pred] touches the burn interval, which starts at
    # the first TLE's own epoch, so every horizon of that TLE is flagged.
    assert by_horizon.all()
