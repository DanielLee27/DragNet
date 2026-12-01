"""TLEs: parse them, fetch them, and propagate them with SGP4.

What is a TLE?
--------------
A Two-Line Element set is two 69-character lines of text describing one orbit
at one instant (the "epoch"). The US Space Force fits it to radar/optical
tracking. It holds *mean* orbital elements (inclination, eccentricity, mean
motion, ...) plus one drag number, B* ("B-star").

Why SGP4 and not our own integrator?
------------------------------------
The elements in a TLE are not ordinary (osculating) Kepler elements. They are
averaged in the specific way the SGP4 model defines, so only SGP4 can turn
them back into a position. Feeding them to any other propagator is wrong.

What SGP4 returns
-----------------
Position [km] and velocity [km/s] in the TEME frame (see frames.py).

Time scale
----------
A TLE epoch is UTC. SGP4 itself only needs "minutes since the epoch". We
compute that elapsed time with astropy so that a leap second between the
epoch and the target time is counted (ignoring one would move the satellite
7.6 km along its track). All times in this project are UTC, stored without a
time zone.

Where TLEs come from
--------------------
* CelesTrak: only the *latest* TLE per satellite, no login.
* Space-Track.org: the full history, needs a free account.
Both are cached under data/raw/tle/ and never re-downloaded needlessly:
both sites ask users not to hammer them and will block clients that do.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy import units as u
from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime

from dragnet import RAW_DIR
from dragnet.frames import to_astropy_utc

TLE_DIR = RAW_DIR / "tle"

CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=TLE"
# CelesTrak refreshes its data every couple of hours; asking more often than
# this is pointless and impolite.
CELESTRAK_MAX_AGE_H = 6.0

SPACETRACK_LOGIN_URL = "https://www.space-track.org/ajaxauth/login"
SPACETRACK_QUERY_URL = (
    "https://www.space-track.org/basicspacedata/query/class/gp_history"
    "/NORAD_CAT_ID/{norad_id}/EPOCH/{start}--{end}/orderby/EPOCH%20asc/format/tle"
)
# Space-Track's published limit is 30 requests/minute and 300/hour. One
# request every 15 s (4/minute, 240/hour) stays far below both.
SPACETRACK_PAUSE_S = 15.0

# Constants of the WGS-72 gravity model, the one SGP4 uses internally.
MU_KM3_S2 = 398600.8  # Earth's gravitational parameter
EARTH_RADIUS_KM = 6378.135  # equatorial radius


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TLE:
    """One parsed TLE: the raw lines, the SGP4 object, and tidy numbers."""

    name: str  # satellite name if the text had a title line, else ""
    line1: str
    line2: str
    satrec: Satrec  # the object the sgp4 library propagates
    norad_id: int
    epoch: pd.Timestamp  # UTC, no time zone attached
    mean_motion_rev_day: float
    eccentricity: float
    inclination_deg: float
    bstar: float  # drag term, units 1/earth-radii
    altitude_km: float  # mean altitude derived from the mean motion


def mean_altitude_km(mean_motion_rev_day: float) -> float:
    """Mean altitude from mean motion, using Kepler's third law.

    n^2 a^3 = mu   =>   a = (mu / n^2)^(1/3),   altitude = a - Earth radius.

    n must be in rad/s. This is a simple summary number (a model feature), not
    a precise height: it ignores the J2 correction SGP4 applies internally and
    the fact that the Earth is not a sphere.
    """
    n_rad_s = mean_motion_rev_day * 2.0 * np.pi / 86400.0
    semi_major_axis_km = (MU_KM3_S2 / n_rad_s**2) ** (1.0 / 3.0)
    return float(semi_major_axis_km - EARTH_RADIUS_KM)


def tle_checksum_ok(line: str) -> bool:
    """Check the last digit of a TLE line.

    Rule: add all digits in columns 1-68, count each minus sign as 1, ignore
    everything else; the last digit of that sum must equal column 69.
    """
    if len(line) < 69 or not line[68].isdigit():
        return False
    total = 0
    for char in line[:68]:
        if char.isdigit():
            total += int(char)
        elif char == "-":
            total += 1
    return total % 10 == int(line[68])


def parse_tle(line1: str, line2: str, name: str = "") -> TLE:
    """Turn two TLE lines into a TLE record. Raises ValueError if malformed."""
    line1 = line1.rstrip()
    line2 = line2.rstrip()
    if not (line1.startswith("1 ") and line2.startswith("2 ")):
        raise ValueError("TLE lines must start with '1 ' and '2 '")
    if not (tle_checksum_ok(line1) and tle_checksum_ok(line2)):
        raise ValueError(f"TLE checksum failed:\n{line1}\n{line2}")

    satrec = Satrec.twoline2rv(line1, line2)  # WGS-72 constants by default

    # sgp4 stores the epoch as a Julian date; this helper converts it to a
    # Python datetime (UTC). We drop the tz label: everything here is UTC.
    epoch = pd.Timestamp(sat_epoch_datetime(satrec)).tz_localize(None)

    # satrec.no_kozai is the TLE mean motion converted to radians per minute.
    mean_motion_rev_day = satrec.no_kozai * 1440.0 / (2.0 * np.pi)

    return TLE(
        name=name.strip(),
        line1=line1,
        line2=line2,
        satrec=satrec,
        norad_id=int(satrec.satnum),
        epoch=epoch,
        mean_motion_rev_day=float(mean_motion_rev_day),
        eccentricity=float(satrec.ecco),
        inclination_deg=float(np.rad2deg(satrec.inclo)),
        bstar=float(satrec.bstar),
        altitude_km=mean_altitude_km(mean_motion_rev_day),
    )


def parse_tle_text(text: str) -> list[TLE]:
    """Parse a block of text holding any number of TLEs.

    Handles both layouts found in the wild: bare 2-line sets, and 3-line sets
    where a title line (the satellite name) comes first.
    """
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    tles = []
    name = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        is_pair = line.startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 ")
        if is_pair:
            tles.append(parse_tle(line, lines[i + 1], name))
            name = ""
            i += 2
        else:
            # Not the start of a pair: treat it as the title of the next TLE.
            # ("0 NAME" is Space-Track's 3LE title style, so strip the "0 ".)
            name = line[2:] if line.startswith("0 ") else line
            i += 1
    return tles


def tles_to_frame(tles: list[TLE]) -> pd.DataFrame:
    """Tidy table (one row per TLE) for inspection and plotting."""
    rows = [
        {
            "norad_id": tle.norad_id,
            "epoch": tle.epoch,
            "mean_motion_rev_day": tle.mean_motion_rev_day,
            "eccentricity": tle.eccentricity,
            "inclination_deg": tle.inclination_deg,
            "bstar": tle.bstar,
            "altitude_km": tle.altitude_km,
        }
        for tle in tles
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Propagation
# --------------------------------------------------------------------------
def propagate(tle: TLE, times_utc) -> tuple[np.ndarray, np.ndarray]:
    """Run SGP4 to the given UTC times.

    Returns (r_teme_km, v_teme_km_s), each of shape (n, 3), in the TEME frame.
    Times before the epoch are allowed (SGP4 runs backwards just as well).
    Rows where SGP4 reports an error (e.g. the orbit has decayed) are NaN.
    """
    t = to_astropy_utc(times_utc)
    epoch = to_astropy_utc(tle.epoch)

    # True elapsed time since the TLE epoch, in days. Subtracting two astropy
    # UTC times counts leap seconds correctly.
    elapsed_days = np.atleast_1d((t - epoch).to_value(u.day))

    # The sgp4 library wants a Julian date split in two parts (whole + fraction)
    # and internally computes (date - epoch). Giving it "epoch + elapsed"
    # therefore hands SGP4 exactly our elapsed time.
    jd_whole = np.full(elapsed_days.shape, tle.satrec.jdsatepoch)
    jd_fraction = tle.satrec.jdsatepochF + elapsed_days

    error_code, r, v = tle.satrec.sgp4_array(jd_whole, jd_fraction)
    failed = error_code != 0
    r[failed] = np.nan
    v[failed] = np.nan
    return r, v


# --------------------------------------------------------------------------
# CelesTrak: latest TLE, cached
# --------------------------------------------------------------------------
def _file_age_hours(path: Path) -> float:
    return (time.time() - path.stat().st_mtime) / 3600.0


def fetch_latest_tle(norad_id: int, max_age_h: float = CELESTRAK_MAX_AGE_H,
                     tle_dir: Path = TLE_DIR) -> TLE:
    """Latest TLE for one satellite from CelesTrak, with a disk cache.

    Two files are kept per satellite in data/raw/tle/:

    * celestrak_<id>_latest.tle   the most recent download. If it is younger
      than `max_age_h` we use it and do not touch the network at all.
    * celestrak_<id>_archive.tle  every distinct TLE we have ever downloaded,
      appended over time. CelesTrak has no history, so this slowly builds one.
    """
    tle_dir = Path(tle_dir)
    tle_dir.mkdir(parents=True, exist_ok=True)
    latest_path = tle_dir / f"celestrak_{norad_id}_latest.tle"
    archive_path = tle_dir / f"celestrak_{norad_id}_archive.tle"

    if latest_path.exists() and _file_age_hours(latest_path) < max_age_h:
        return parse_tle_text(latest_path.read_text())[-1]

    response = requests.get(CELESTRAK_URL.format(norad_id=norad_id), timeout=60)
    response.raise_for_status()
    text = response.text
    tles = parse_tle_text(text)
    if not tles:
        # CelesTrak answers "No GP data found" with HTTP 200 for unknown IDs.
        raise ValueError(f"CelesTrak returned no TLE for NORAD {norad_id}: {text[:200]!r}")
    latest = tles[-1]
    if latest.norad_id != norad_id:
        raise ValueError(f"asked for NORAD {norad_id}, got {latest.norad_id}")

    latest_path.write_bytes(response.content)  # raw bytes: keep line endings as sent
    # Append to the archive only if this exact TLE is not already in it.
    already = archive_path.read_text() if archive_path.exists() else ""
    if latest.line1 not in already:
        with archive_path.open("a") as handle:
            handle.write(f"{latest.name}\n{latest.line1}\n{latest.line2}\n")
    return latest


def load_cached_tles(norad_id: int, tle_dir: Path = TLE_DIR) -> list[TLE]:
    """Every TLE on disk for one satellite, oldest first, duplicates removed.

    Reads all files in data/raw/tle/ named *_<id>_*.tle (CelesTrak archive,
    Space-Track yearly files, or files you drop there by hand).
    """
    by_epoch: dict[pd.Timestamp, TLE] = {}
    for path in sorted(Path(tle_dir).glob(f"*_{norad_id}_*.tle")):
        for tle in parse_tle_text(path.read_text()):
            if tle.norad_id == norad_id:
                by_epoch[tle.epoch] = tle  # same epoch = same TLE: keep one
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


# --------------------------------------------------------------------------
# Space-Track: TLE history (needs a free account)
# --------------------------------------------------------------------------
class SpaceTrackCredentialsMissing(RuntimeError):
    """Raised when SPACETRACK_USER / SPACETRACK_PASS are not set."""


def _spacetrack_credentials() -> tuple[str, str]:
    user = os.environ.get("SPACETRACK_USER")
    password = os.environ.get("SPACETRACK_PASS")
    if not user or not password:
        raise SpaceTrackCredentialsMissing(
            "Space-Track credentials not found.\n"
            "  1. Create a free account at https://www.space-track.org/auth/createAccount\n"
            "     (approval can take a day or two).\n"
            "  2. Set two environment variables before running Python, e.g. in PowerShell:\n"
            '       $env:SPACETRACK_USER = "you@example.com"\n'
            '       $env:SPACETRACK_PASS = "your-password"\n'
            "  Never write the password into a file that git tracks."
        )
    return user, password


def fetch_spacetrack_history(norad_id: int, first_year: int, last_year: int,
                             tle_dir: Path = TLE_DIR) -> list[Path]:
    """Download the full TLE history of one satellite, one file per year.

    NOT LIVE-TESTED: written without a Space-Track account. What was checked
    on 2026-12-01 without logging in:
      * the login URL exists and expects form fields `identity` and `password`
        (a dummy POST was answered with a password-format message);
      * the query URL returns HTTP 401 when not logged in;
      * the public documentation page shows the `gp_history` class, the
        `--` range operator and `/format/tle`, and states the usage rules.
    The first real run may still need a small fix; check the first file.

    Space-Track's rules that this function follows:
      * gp_history is "download once, then store it yourself": a year that is
        already on disk is never requested again;
      * at most 30 requests/minute and 300/hour: we pause 15 s between calls.

    Files are written to data/raw/tle/spacetrack_<id>_<year>.tle and are then
    picked up automatically by load_cached_tles().
    """
    tle_dir = Path(tle_dir)
    tle_dir.mkdir(parents=True, exist_ok=True)
    years = range(first_year, last_year + 1)
    paths = [tle_dir / f"spacetrack_{norad_id}_{year}.tle" for year in years]

    missing = [(year, path) for year, path in zip(years, paths) if not path.exists()]
    if not missing:
        return paths  # everything cached: no login, no network

    user, password = _spacetrack_credentials()

    # A Session keeps the login cookie, so we log in once and reuse it.
    with requests.Session() as session:
        login = session.post(
            SPACETRACK_LOGIN_URL, data={"identity": user, "password": password}, timeout=60
        )
        login.raise_for_status()
        if "Failed" in login.text or "does not" in login.text:
            raise RuntimeError(f"Space-Track login was rejected: {login.text[:200]}")

        for count, (year, path) in enumerate(missing):
            if count > 0:
                time.sleep(SPACETRACK_PAUSE_S)  # rate limit
            url = SPACETRACK_QUERY_URL.format(
                norad_id=norad_id, start=f"{year}-01-01", end=f"{year + 1}-01-01"
            )
            response = session.get(url, timeout=300)
            response.raise_for_status()
            if not parse_tle_text(response.text):
                raise RuntimeError(
                    f"Space-Track returned no TLEs for {norad_id} in {year}: "
                    f"{response.text[:200]!r}"
                )
            path.write_bytes(response.content)
    return paths


if __name__ == "__main__":
    from dragnet.schema import SATELLITES

    for satellite in SATELLITES.values():
        latest = fetch_latest_tle(satellite.norad_id)
        print(
            f"{satellite.name:<11} NORAD {latest.norad_id}  epoch {latest.epoch}  "
            f"n = {latest.mean_motion_rev_day:.5f} rev/day  alt ~ {latest.altitude_km:.0f} km  "
            f"B* = {latest.bstar:.3e}"
        )
        time.sleep(1.0)  # be gentle with CelesTrak
