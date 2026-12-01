"""Tests for dragnet.tle: parsing, SGP4 propagation, caching, credentials."""

import numpy as np
import pandas as pd
import pytest

from dragnet import tle

# A real Swarm A TLE, downloaded from CelesTrak on 2026-12-01.
SWARM_A_NAME = "SWARM A"
SWARM_A_L1 = "1 39452U 13067B   26335.25622497  .00006848  00000+0  11248-3 0  9990"
SWARM_A_L2 = "2 39452  87.3325 354.1764 0002837  89.6675 270.4911 15.52173676732148"

# The first satellite of the official SGP4 verification set ("SGP4-VER.TLE")
# with the expected output from "tcppver.out". Both files ship inside the
# sgp4 Python package; the numbers were copied from there.
VERIF_L1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
VERIF_L2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
VERIF_R_0 = [7022.46529266, -1400.08296755, 0.03995155]  # km at 0 min
VERIF_V_0 = [1.893841015, 6.405893759, 4.534807250]  # km/s
VERIF_R_360 = [-7154.03120202, -3783.17682504, -3536.19412294]  # km at 360 min
VERIF_V_360 = [4.741887409, -4.151817765, -2.093935425]


def with_checksum(line_without_checksum: str) -> str:
    """Append the correct checksum digit to a 68-character TLE line."""
    total = 0
    for char in line_without_checksum:
        if char.isdigit():
            total += int(char)
        elif char == "-":
            total += 1
    return line_without_checksum + str(total % 10)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def test_parse_reads_the_fields_printed_in_the_tle():
    record = tle.parse_tle(SWARM_A_L1, SWARM_A_L2, SWARM_A_NAME)
    assert record.name == "SWARM A"
    assert record.norad_id == 39452
    assert record.inclination_deg == pytest.approx(87.3325)
    assert record.eccentricity == pytest.approx(0.0002837)  # implied decimal point
    assert record.mean_motion_rev_day == pytest.approx(15.52173676, abs=1e-8)
    assert record.bstar == pytest.approx(0.11248e-3)  # "11248-3" means 0.11248e-3


def test_epoch_is_utc_day_of_year():
    """Epoch field 26335.25622497 = year 2026, day 335.25622497.

    Day 1.0 is 1 January 00:00 UTC, so day 335.256... is 334.256... days
    after that: 1 December 2026, 06:08:57.84 UTC.
    """
    record = tle.parse_tle(SWARM_A_L1, SWARM_A_L2)
    expected = pd.Timestamp("2026-01-01") + pd.Timedelta(days=334.25622497)
    assert abs(record.epoch - expected) < pd.Timedelta(milliseconds=1)
    assert record.epoch.tzinfo is None  # stored as naive UTC
    assert record.epoch.strftime("%Y-%m-%d %H:%M") == "2026-12-01 06:08"


def test_parse_text_handles_2_line_3_line_and_blank_lines():
    two_line = f"{SWARM_A_L1}\n{SWARM_A_L2}\n"
    three_line = f"{SWARM_A_NAME}   \r\n{SWARM_A_L1}\r\n{SWARM_A_L2}\r\n\r\n"
    spacetrack_style = f"0 {SWARM_A_NAME}\n{SWARM_A_L1}\n{SWARM_A_L2}\n"

    assert tle.parse_tle_text(two_line)[0].name == ""
    assert tle.parse_tle_text(three_line)[0].name == "SWARM A"
    assert tle.parse_tle_text(spacetrack_style)[0].name == "SWARM A"
    assert len(tle.parse_tle_text(two_line + three_line + two_line)) == 3
    assert tle.parse_tle_text("No GP data found") == []


def test_bad_checksum_is_rejected():
    corrupted = SWARM_A_L2.replace("87.3325", "87.3326")  # one digit changed
    with pytest.raises(ValueError, match="checksum"):
        tle.parse_tle(SWARM_A_L1, corrupted)


def test_mean_altitude_from_keplers_third_law():
    # One revolution per sidereal day (1.0027 rev/day) is the geostationary
    # orbit, famously ~35 786 km above the equator.
    assert tle.mean_altitude_km(1.00273791) == pytest.approx(35786.0, abs=5.0)
    # Swarm A in late 2026.
    record = tle.parse_tle(SWARM_A_L1, SWARM_A_L2)
    assert 380.0 < record.altitude_km < 440.0


def test_tles_to_frame_has_the_schema_feature_columns():
    from dragnet.schema import TLE_FEATURES

    table = tle.tles_to_frame([tle.parse_tle(SWARM_A_L1, SWARM_A_L2)])
    assert set(TLE_FEATURES) <= set(table.columns)
    assert len(table) == 1


# --------------------------------------------------------------------------
# Propagation
# --------------------------------------------------------------------------
def test_sgp4_reproduces_the_official_verification_vectors():
    """If this passes we are calling the library correctly (units, frame,
    time argument). Tolerance 1e-5 km = 1 cm: our epoch is rounded to the
    microsecond (7 km/s * 1e-6 s = 7 mm) and the reference file uses a
    slightly different internal mode of SGP4."""
    record = tle.parse_tle(VERIF_L1, VERIF_L2)
    times = [record.epoch, record.epoch + pd.Timedelta(minutes=360)]
    r, v = tle.propagate(record, times)

    assert r.shape == (2, 3) and v.shape == (2, 3)
    assert np.allclose(r[0], VERIF_R_0, atol=1e-5)
    assert np.allclose(v[0], VERIF_V_0, atol=1e-8)
    assert np.allclose(r[1], VERIF_R_360, atol=1e-5)
    assert np.allclose(v[1], VERIF_V_360, atol=1e-8)


def test_propagated_radius_and_speed_are_physical():
    record = tle.parse_tle(SWARM_A_L1, SWARM_A_L2)
    times = pd.date_range(record.epoch - pd.Timedelta(hours=3), periods=73, freq="5min")
    r, v = tle.propagate(record, times)  # includes times before the epoch

    radius = np.linalg.norm(r, axis=1)
    speed = np.linalg.norm(v, axis=1)
    assert np.all((radius > 6700.0) & (radius < 6850.0))  # ~410 km altitude
    assert np.all((speed > 7.5) & (speed < 7.8))  # LEO speed, km/s


def test_leap_second_is_counted_in_the_elapsed_time():
    """A leap second was inserted at the end of 2016-12-31.

    From 2016-12-31 12:00 UTC to 2017-01-01 12:00 UTC the clock label advances
    1440 minutes, but 86 401 real seconds pass. SGP4 must be given the real
    elapsed time. Ignoring the leap second moves the satellite ~7.6 km.
    """
    # Same orbit as Swarm A, epoch moved to 2016 day 366.5 (31 Dec, 12:00 UTC).
    line1 = with_checksum(SWARM_A_L1[:18] + "16366.50000000" + SWARM_A_L1[32:68])
    record = tle.parse_tle(line1, SWARM_A_L2)
    assert record.epoch == pd.Timestamp("2016-12-31 12:00:00")

    r, _ = tle.propagate(record, ["2017-01-01T12:00:00"])

    minutes_true = 86401.0 / 60.0
    _, r_true, _ = record.satrec.sgp4_tsince(minutes_true)
    _, r_naive, _ = record.satrec.sgp4_tsince(1440.0)

    assert np.allclose(r[0], r_true, atol=1e-6)
    assert np.linalg.norm(r[0] - np.array(r_naive)) > 7.0  # km


def test_failed_propagation_gives_nan_not_garbage():
    """SGP4 signals failure with an error code; we turn that into NaN."""
    # Perigee far below the surface: SGP4 gives up almost immediately.
    line2 = with_checksum("2 39452  87.3325 354.1764 9990000  89.6675 270.4911 15.52173676732148"[:68])
    record = tle.parse_tle(SWARM_A_L1, line2)
    r, v = tle.propagate(record, [record.epoch + pd.Timedelta(days=30)])
    assert np.all(np.isnan(r)) and np.all(np.isnan(v))


# --------------------------------------------------------------------------
# CelesTrak cache (no network: requests.get is replaced by a fake)
# --------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, text):
        self.text = text
        self.content = text.encode()

    def raise_for_status(self):
        pass


def test_fresh_cache_is_used_without_any_network_call(tmp_path, monkeypatch):
    (tmp_path / "celestrak_39452_latest.tle").write_text(
        f"{SWARM_A_NAME}\n{SWARM_A_L1}\n{SWARM_A_L2}\n"
    )

    def no_network(*args, **kwargs):
        raise AssertionError("the network must not be touched when the cache is fresh")

    monkeypatch.setattr(tle.requests, "get", no_network)
    record = tle.fetch_latest_tle(39452, tle_dir=tmp_path)
    assert record.norad_id == 39452


def test_download_is_cached_and_archived_only_once(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return FakeResponse(f"{SWARM_A_NAME}\r\n{SWARM_A_L1}\r\n{SWARM_A_L2}\r\n")

    monkeypatch.setattr(tle.requests, "get", fake_get)

    tle.fetch_latest_tle(39452, tle_dir=tmp_path)  # downloads
    tle.fetch_latest_tle(39452, tle_dir=tmp_path)  # cache hit
    assert len(calls) == 1
    assert "CATNR=39452" in calls[0]

    tle.fetch_latest_tle(39452, max_age_h=0.0, tle_dir=tmp_path)  # forced refresh
    assert len(calls) == 2
    # The same TLE came back, so the archive still holds exactly one copy.
    assert len(tle.load_cached_tles(39452, tle_dir=tmp_path)) == 1
    archive = (tmp_path / "celestrak_39452_archive.tle").read_text()
    assert archive.count(SWARM_A_L1) == 1


def test_unknown_satellite_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(tle.requests, "get", lambda url, timeout: FakeResponse("No GP data found"))
    with pytest.raises(ValueError, match="no TLE"):
        tle.fetch_latest_tle(99999, tle_dir=tmp_path)


def test_load_cached_tles_sorts_and_removes_duplicates(tmp_path):
    older = with_checksum(SWARM_A_L1[:18] + "26330.50000000" + SWARM_A_L1[32:68])
    (tmp_path / "celestrak_39452_archive.tle").write_text(
        f"{SWARM_A_L1}\n{SWARM_A_L2}\n{older}\n{SWARM_A_L2}\n"
    )
    (tmp_path / "spacetrack_39452_2026.tle").write_text(f"{SWARM_A_L1}\n{SWARM_A_L2}\n")
    (tmp_path / "celestrak_39451_archive.tle").write_text(f"{SWARM_A_L1}\n{SWARM_A_L2}\n")

    records = tle.load_cached_tles(39452, tle_dir=tmp_path)
    assert [r.epoch.day for r in records] == [26, 1]  # 26 Nov, then 1 Dec
    # A file named for another satellite is not read for 39451's history...
    assert tle.load_cached_tles(39451, tle_dir=tmp_path) == []  # ...ID mismatch


# --------------------------------------------------------------------------
# Space-Track (cannot be live-tested without an account)
# --------------------------------------------------------------------------
def test_spacetrack_without_credentials_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv("SPACETRACK_USER", raising=False)
    monkeypatch.delenv("SPACETRACK_PASS", raising=False)
    with pytest.raises(tle.SpaceTrackCredentialsMissing) as excinfo:
        tle.fetch_spacetrack_history(39452, 2024, 2024, tle_dir=tmp_path)
    message = str(excinfo.value)
    assert "SPACETRACK_USER" in message and "space-track.org" in message


def test_spacetrack_cached_years_need_no_login(tmp_path, monkeypatch):
    monkeypatch.delenv("SPACETRACK_USER", raising=False)
    monkeypatch.delenv("SPACETRACK_PASS", raising=False)
    (tmp_path / "spacetrack_39452_2024.tle").write_text(f"{SWARM_A_L1}\n{SWARM_A_L2}\n")
    paths = tle.fetch_spacetrack_history(39452, 2024, 2024, tle_dir=tmp_path)
    assert [p.name for p in paths] == ["spacetrack_39452_2024.tle"]


def test_spacetrack_query_url_has_the_documented_form():
    url = tle.SPACETRACK_QUERY_URL.format(norad_id=39452, start="2024-01-01", end="2025-01-01")
    assert url == (
        "https://www.space-track.org/basicspacedata/query/class/gp_history"
        "/NORAD_CAT_ID/39452/EPOCH/2024-01-01--2025-01-01/orderby/EPOCH%20asc/format/tle"
    )


# --------------------------------------------------------------------------
# Live check (needs internet)
# --------------------------------------------------------------------------
@pytest.mark.network
def test_celestrak_returns_swarm_a(tmp_path):
    record = tle.fetch_latest_tle(39452, tle_dir=tmp_path)
    assert record.norad_id == 39452
    assert 86.0 < record.inclination_deg < 89.0  # Swarm is near-polar
