"""Tests for dragnet.precise_orbits: SP3 parsing, time scales, interpolation."""

import dataclasses
import gzip
import zipfile

import numpy as np
import pandas as pd
import pytest

from dragnet import precise_orbits as po

# A tiny SP3-d file written by hand in the layout of a real Swarm A file
# (header lines shortened to the ones the parser needs). Notes:
#   * time system GPS (first %c line, columns 10-12);
#   * in the 2nd epoch the velocity touches the satellite id ("VL47-73248...");
#   * the 3rd epoch has position 0.000000 = "missing" and must be dropped.
SP3_SNIPPET = """\
#dV2026 10  7  0  0  0.00000000       4 U+u   IGc20 FIT TUD
## 2439 259200.00000000    10.00000000 61320 0.0000000000000
+    1   L47  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
/* hand-written test file
*  2026 10 07 00 00  0.00000000
PL47  2013.9385321   270.3370966  6471.2324915 999999.999999
VL47-72999.2461280   697.2520631 22631.0998699 999999.999999
*  2026 10 07 00 00 10.00000000
PL47  1940.8139155   271.0705133  6493.4507163 999999.999999
VL47-73248.4261849   769.6266076 21804.8806623 999999.999999
*  2026 10 07 00 00 20.00000000
PL47     0.0000000     0.0000000     0.0000000 999999.999999
VL47     0.0000000     0.0000000     0.0000000 999999.999999
*  2026 10 07 00 00 30.00000000
PL47  1793.8406033   272.7551151  6535.4016292 999999.999999
VL47-73718.6115241   915.1333685 20144.2609217 999999.999999
EOF
"""


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def test_parse_header_fields():
    orbit = po.parse_sp3(SP3_SNIPPET)
    assert orbit.sat_id == "L47"
    assert orbit.time_system == "GPS"
    assert orbit.frame == "IGc20"


def test_parse_positions_in_km_and_drops_missing_epoch():
    orbit = po.parse_sp3(SP3_SNIPPET)
    assert len(orbit) == 3  # 4 epochs in the file, one has no position
    assert np.allclose(orbit.pos_km[0], [2013.9385321, 270.3370966, 6471.2324915])
    assert np.allclose(orbit.pos_km[-1], [1793.8406033, 272.7551151, 6535.4016292])
    # Sanity: the radius is that of a ~400 km orbit.
    assert 6700.0 < np.linalg.norm(orbit.pos_km[0]) < 6850.0


def test_parse_velocity_converts_decimetres_per_second_to_km_per_second():
    orbit = po.parse_sp3(SP3_SNIPPET)
    # -73248.4261849 dm/s = -7.32484261849 km/s (number glued to the id).
    assert np.allclose(orbit.vel_km_s[1], [-7.32484261849, 0.0769626608, 2.18048806623])
    # Earth-fixed speed of a LEO satellite: ~7.6 km/s.
    assert 7.5 < np.linalg.norm(orbit.vel_km_s[0]) < 7.8


def test_gps_epochs_are_converted_to_utc():
    """In 2026 GPS time is 18 s ahead of UTC. 00:00:00 GPS = 23:59:42 UTC the
    day before. Real Swarm file NAMES confirm this: the file holding GPS day
    2026-10-07 is called ..._20261006T235942_20261007T235942_...
    """
    orbit = po.parse_sp3(SP3_SNIPPET)
    assert orbit.time_native[0] == np.datetime64("2026-10-07T00:00:00")
    assert orbit.time_utc[0] == np.datetime64("2026-10-06T23:59:42")
    assert orbit.time_utc[1] == np.datetime64("2026-10-06T23:59:52")


def test_utc_file_is_not_shifted_and_unknown_time_system_is_rejected():
    utc_text = SP3_SNIPPET.replace("%c M  cc GPS", "%c M  cc UTC")
    orbit = po.parse_sp3(utc_text)
    assert orbit.time_system == "UTC"
    assert orbit.time_utc[0] == np.datetime64("2026-10-07T00:00:00")

    with pytest.raises(ValueError, match="time system"):
        po.parse_sp3(SP3_SNIPPET.replace("%c M  cc GPS", "%c M  cc GLO"))


def test_file_without_velocity_records_gives_none():
    lines = [line for line in SP3_SNIPPET.splitlines() if not line.startswith("VL47")]
    orbit = po.parse_sp3("\n".join(lines))
    assert orbit.vel_km_s is None
    assert len(orbit) == 3


def test_sample_every_keeps_epochs_on_a_common_grid():
    orbit = po.parse_sp3(SP3_SNIPPET, sample_every_s=30)
    seconds = (orbit.time_native - orbit.time_native[0]) / np.timedelta64(1, "s")
    assert list(seconds) == [0.0, 30.0]


def test_not_an_sp3_file_raises():
    with pytest.raises(ValueError, match="SP3"):
        po.parse_sp3("<html>login required</html>")


def test_read_from_zip_and_gzip(tmp_path):
    zip_path = tmp_path / "SW_TEST.ZIP"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("SW_TEST.sp3", SP3_SNIPPET)
        archive.writestr("SW_TEST.HDR", "<xml/>")  # real archives hold this too
    gz_path = tmp_path / "test.sp3.gz"
    with gzip.open(gz_path, "wt") as handle:
        handle.write(SP3_SNIPPET)

    assert len(po.parse_sp3(po.read_sp3_text(zip_path))) == 3
    assert len(po.parse_sp3(po.read_sp3_text(gz_path))) == 3


# --------------------------------------------------------------------------
# GPS <-> UTC
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "date, gps_minus_utc",
    [("2014-06-01", 16), ("2015-07-02", 17), ("2017-01-02", 18), ("2026-10-07", 18)],
)
def test_gps_minus_utc_follows_the_leap_seconds(date, gps_minus_utc):
    """Leap seconds were added on 2015-06-30 and 2016-12-31; none since."""
    gps = np.array([np.datetime64(f"{date}T12:00:00", "ns")])
    utc = po.native_to_utc(gps, "GPS")
    assert (gps - utc)[0] == np.timedelta64(gps_minus_utc, "s")
    assert po.utc_to_native(utc, "GPS")[0] == gps[0]  # and back again


# --------------------------------------------------------------------------
# Interpolation
# --------------------------------------------------------------------------
def test_lagrange_weights_are_exact_for_polynomials():
    """n points determine a polynomial of degree n-1 exactly, value and slope."""
    nodes = np.array([0.0, 1.0, 2.5, 4.0, 5.0])

    def poly(x):
        return 3.0 - 2.0 * x + 0.5 * x**3 - 0.1 * x**4

    def poly_slope(x):
        return -2.0 + 1.5 * x**2 - 0.4 * x**3

    weights, slope_weights = po.lagrange_weights(nodes, 3.3)
    assert np.isclose(weights @ poly(nodes), poly(3.3))
    assert np.isclose(slope_weights @ poly(nodes), poly_slope(3.3))
    assert np.isclose(weights.sum(), 1.0)  # a constant is reproduced
    assert np.isclose(slope_weights.sum(), 0.0, atol=1e-12)  # its slope is 0


# An analytic circular orbit at 6800 km radius, inclined 87 degrees.
RADIUS_KM = 6800.0
RATE_RAD_S = np.sqrt(398600.4418 / RADIUS_KM**3)  # n = sqrt(mu / a^3)
INCLINATION = np.deg2rad(87.0)
T0 = np.datetime64("2026-10-07T00:00:00", "ns")


def circular_state(seconds):
    """Exact position [km] and velocity [km/s] on the circular orbit."""
    angle = RATE_RAD_S * np.asarray(seconds, dtype=float)
    cos_i, sin_i = np.cos(INCLINATION), np.sin(INCLINATION)
    pos = RADIUS_KM * np.stack([np.cos(angle), np.sin(angle) * cos_i, np.sin(angle) * sin_i], axis=-1)
    vel = RADIUS_KM * RATE_RAD_S * np.stack(
        [-np.sin(angle), np.cos(angle) * cos_i, np.cos(angle) * sin_i], axis=-1
    )
    return pos, vel


def circular_orbit(step_s, duration_s=6000.0, time_system="UTC"):
    """A PreciseOrbit sampled from the analytic orbit every `step_s` seconds."""
    seconds = np.arange(0.0, duration_s + step_s / 2, step_s)
    time_native = T0 + (seconds * 1e9).astype("timedelta64[ns]")
    return po.PreciseOrbit(
        sat_id="L00",
        time_system=time_system,
        frame="TEST",
        time_native=time_native,
        time_utc=po.native_to_utc(time_native, time_system),
        pos_km=circular_state(seconds)[0],
        vel_km_s=None,
    )


@pytest.mark.parametrize("step_s", [10.0, 30.0])
def test_interpolation_accuracy_on_circular_orbit(step_s):
    """10 s is the Swarm precise-orbit spacing, 30 s the GRACE-FO one.

    Tolerance 1e-9 km = 1 micrometre (measured: ~1e-11 km, i.e. float
    round-off). The velocity from the polynomial's derivative is just as good.
    """
    orbit = circular_orbit(step_s)
    # Random query times as whole milliseconds, so that the datetime64 value
    # and the float seconds describe exactly the same instant.
    query_ms = np.random.default_rng(0).integers(0, 6_000_000, size=200)
    query_s = query_ms / 1000.0
    query_times = T0 + query_ms.astype("timedelta64[ms]")

    pos, vel = po.interpolate(orbit, query_times)
    true_pos, true_vel = circular_state(query_s)

    assert np.max(np.abs(pos - true_pos)) < 1e-9
    assert np.max(np.abs(vel - true_vel)) < 1e-10


def test_interpolation_at_a_node_returns_the_node():
    orbit = circular_orbit(10.0)
    pos, _ = po.interpolate(orbit, orbit.time_utc[[0, 7, -1]])
    assert np.allclose(pos, orbit.pos_km[[0, 7, -1]], atol=1e-10)


def test_no_extrapolation_outside_the_data():
    orbit = circular_orbit(10.0)
    one_second = np.timedelta64(1, "s")
    times = [orbit.time_utc[0] - one_second, orbit.time_utc[-1] + one_second]
    pos, vel = po.interpolate(orbit, times)
    assert np.all(np.isnan(pos)) and np.all(np.isnan(vel))


def test_edges_of_the_data_are_still_accurate():
    """Inside the first/last interval the window is one-sided, not centred.
    For a 10 s grid that still gives micrometre accuracy."""
    orbit = circular_orbit(10.0)
    query_s = np.array([0.5, 4.0, 9.5, 5990.5, 5999.0])
    pos, _ = po.interpolate(orbit, T0 + (query_s * 1e9).astype("timedelta64[ns]"))
    assert np.max(np.abs(pos - circular_state(query_s)[0])) < 1e-9


def test_gap_in_the_data_gives_nan_instead_of_a_guess():
    orbit = circular_orbit(10.0)
    # Remove 5 minutes of epochs (1000 s .. 1300 s), as if the file had a hole.
    seconds = (orbit.time_native - T0) / np.timedelta64(1, "s")
    keep = (seconds <= 1000.0) | (seconds >= 1300.0)
    holed = dataclasses.replace(
        orbit, time_native=orbit.time_native[keep], time_utc=orbit.time_utc[keep],
        pos_km=orbit.pos_km[keep],
    )
    query_s = np.array([500.0, 1150.0, 1290.0, 2000.0])  # fine, in gap, near gap, fine
    pos, _ = po.interpolate(holed, T0 + (query_s * 1e9).astype("timedelta64[ns]"))

    assert not np.isnan(pos[0]).any() and not np.isnan(pos[3]).any()
    assert np.isnan(pos[1]).all()  # inside the hole
    assert np.isnan(pos[2]).all()  # its neighbours straddle the hole


def test_query_in_utc_is_matched_to_gps_labelled_data():
    """The 18-second trap. The data is labelled in GPS time; we ask in UTC.

    UTC 00:10:00 is GPS 00:10:18, i.e. 618 s after the first (GPS 00:00:00)
    epoch. Mixing the scales up would return the position at 600 s: 137 km off.
    """
    orbit = circular_orbit(10.0, time_system="GPS")
    pos, _ = po.interpolate(orbit, ["2026-10-07T00:10:00"])

    assert np.allclose(pos[0], circular_state(618.0)[0], atol=1e-9)
    assert np.linalg.norm(pos[0] - circular_state(600.0)[0]) > 100.0  # km


def test_too_few_epochs_raises():
    with pytest.raises(ValueError, match="at least"):
        po.interpolate(po.parse_sp3(SP3_SNIPPET), ["2026-10-07T00:00:05"])


# --------------------------------------------------------------------------
# Merging and file bookkeeping
# --------------------------------------------------------------------------
def test_merge_sorts_and_first_orbit_wins_on_duplicates():
    late = circular_orbit(10.0, duration_s=100.0)
    early = dataclasses.replace(
        late,
        time_native=late.time_native - np.timedelta64(50, "s"),
        time_utc=late.time_utc - np.timedelta64(50, "s"),
        pos_km=late.pos_km + 1000.0,  # recognisable
    )
    merged = po.merge_orbits([late, early])

    assert len(merged) == 16  # 11 + 11 epochs, 6 shared
    assert np.all(np.diff(merged.time_native) > np.timedelta64(0, "s"))
    # A shared epoch (T0) keeps the value of the first-listed orbit.
    shared = np.where(merged.time_native == T0)[0][0]
    assert np.allclose(merged.pos_km[shared], late.pos_km[0])


def test_file_name_time_range_for_both_naming_styles():
    start, end = po.filename_time_range("SW_OPER_SP3ACOM_2__20261006T235942_20261007T235942_0203.ZIP")
    assert start == pd.Timestamp("2026-10-06 23:59:42")
    assert end == pd.Timestamp("2026-10-07 23:59:42")

    start, end = po.filename_time_range("GFZOP_RSO_L64_G_20261125_220000_20261126_120000_v03.sp3.gz")
    assert start == pd.Timestamp("2026-11-25 22:00:00")
    assert end == pd.Timestamp("2026-11-26 12:00:00")


def test_newest_processing_version_is_chosen():
    names = [
        "SW_OPER_SP3ACOM_2__20240509T235942_20240510T235942_0203.ZIP",
        "SW_OPER_SP3ACOM_2__20240509T235942_20240510T235942_0201.ZIP",
        "SW_OPER_SP3ACOM_2__20240510T235942_20240511T235942_0201.ZIP",
    ]
    chosen = po._newest_version_per_start(names)
    assert chosen == [names[0], names[2]]


def test_cached_files_are_filtered_by_time_and_ranked_by_accuracy(tmp_path):
    folder = tmp_path / "swarm_a"
    folder.mkdir()
    names = [
        "SW_FAST_MODA_SC_1B_20261007T000000_20261007T060000_0602.ZIP",
        "SW_OPER_MODA_SC_1B_20261007T000000_20261007T235959_0602.ZIP",
        "SW_OPER_SP3ACOM_2__20261006T235942_20261007T235942_0203.ZIP",
        "SW_OPER_SP3ACOM_2__20261001T235942_20261002T235942_0203.ZIP",
        "_listing_something.json",
    ]
    for name in names:
        (folder / name).write_text("")

    found = po.cached_orbit_files("swarm_a", "2026-10-07 01:00", "2026-10-07 02:00", sp3_dir=tmp_path)
    assert [p.name for p in found] == [names[2], names[1], names[0]]  # precise, medium, fast


def test_unknown_satellite_has_a_clear_error():
    with pytest.raises(ValueError, match="no precise-orbit source"):
        po.download_orbits("swarm_b_typo", "2026-10-07", "2026-10-08")


# --------------------------------------------------------------------------
# Real data (needs internet the first time; afterwards served from data/raw)
# --------------------------------------------------------------------------
@pytest.mark.network
def test_real_swarm_a_file_parses_and_interpolates():
    """One real day of Swarm A precise orbit from ESA.

    1. Header says GPS time, 10 s spacing, satellite L47.
    2. Thin the data to 30 s and interpolate back to the removed epochs:
       must agree with the file to 5 mm (measured: 0.8 mm).
    3. The derivative of our interpolating polynomial must agree with the
       velocities stored in the file to 0.1 mm/s (measured: 0.02 mm/s). This
       also confirms the dm/s unit and that SP3 velocities are Earth-fixed.
    """
    files = po.download_orbits("swarm_a", "2026-10-07 06:00", "2026-10-07 18:00", product="precise")
    orbit = po.load_orbit(files)
    assert (orbit.sat_id, orbit.time_system) == ("L47", "GPS")
    assert np.median(np.diff(orbit.time_native)) == np.timedelta64(10, "s")

    keep = np.arange(0, len(orbit), 3)
    thinned = dataclasses.replace(
        orbit, time_native=orbit.time_native[keep], time_utc=orbit.time_utc[keep],
        pos_km=orbit.pos_km[keep], vel_km_s=orbit.vel_km_s[keep],
    )
    removed = np.arange(1, len(orbit) - 3, 37)[:300]
    removed = removed[removed % 3 != 0]
    pos, vel = po.interpolate(thinned, orbit.time_utc[removed])

    assert np.max(np.linalg.norm(pos - orbit.pos_km[removed], axis=1)) < 5e-6
    assert np.max(np.linalg.norm(vel - orbit.vel_km_s[removed], axis=1)) < 1e-7
