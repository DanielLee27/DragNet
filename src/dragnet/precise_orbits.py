"""Precise orbits (the ground truth): download, parse and interpolate SP3 files.

What is a precise orbit?
------------------------
Swarm and GRACE-FO carry GPS receivers. Processing centres turn the GPS
measurements into the satellite's position with centimetre accuracy and
publish it as a table "time -> x, y, z". That table is our ground truth. It
does not come from TLEs, so comparing SGP4 against it is not circular.

The SP3 format (versions c and d)
---------------------------------
A plain-text, fixed-column format:

    #dV2026 10  7  0  0  0.00000000    8640 U+u   IGc20 FIT TUD     <- line 1
    ...
    %c M  cc GPS ccc cccc ...                                       <- time system
    ...
    *  2026 10 07 00 00 10.00000000                                 <- an epoch
    PL47  1940.8139155   271.0705133  6493.4507163 999999.999999    <- position, km
    VL47-73248.4261849   769.6266076 21804.8806623 999999.999999    <- velocity, dm/s

* Positions are in km in an **Earth-fixed** frame (ITRF; the label in line 1,
  e.g. IGc20, names the exact realisation; they differ by centimetres).
* Velocities (if the file has them) are in **decimetres per second**, and are
  velocities relative to the rotating Earth.
* Numbers sit in fixed columns and may touch each other ("VL47-73248..."), so
  lines must be cut by column, not split on spaces.

Time: GPS time is not UTC
-------------------------
The header says which time scale the epochs use. For Swarm and GRACE-FO it is
**GPS time**: a continuous atomic time with no leap seconds. UTC has had leap
seconds inserted, so the two drift apart in steps: GPS - UTC = 16 s (2014),
17 s (from July 2015), 18 s (since 2017). The satellite moves 7.6 km per
second, so reading GPS epochs as if they were UTC would create a fake 137 km
along-track error. We keep the file's own time labels (`time_native`), which
are evenly spaced, and convert query times from UTC into that scale.

  TAI (atomic time) = GPS + 19 s  (fixed forever)
  UTC = TAI - (number of leap seconds so far)   <- astropy knows the table

Interpolation
-------------
The table is sampled every 1-30 s; we need positions at arbitrary times. We
use Lagrange interpolation: the unique polynomial through the n nearest
points (n = 10 by default). The orbit is very smooth on a 10-30 s grid, so
the interpolation error is far below a millimetre (tested). The same
polynomial, differentiated, gives the velocity.

Guards: no extrapolation beyond the data, and no interpolation across a gap
(missing epochs). In both cases the result is NaN rather than a wrong number.

Where the files come from (all verified open, no login, on 2026-12-01)
----------------------------------------------------------------------
* ESA Swarm dissemination server https://swarm-diss.eo.esa.int
    "precise": Level 2 reduced-dynamic Precise Science Orbit (SP3xCOM_2_),
               10 s, cm accuracy, published ~8 weeks behind real time.
    "medium":  Level 1b Medium Accuracy Orbit (MODx_SC_1B), 1 s, ~4 days behind.
    "fast":    the same product from the FAST chain, a few hours behind.
* GFZ ISDC https://isdc-data.gfz.de/grace-fo/ORBIT/L64/RSO/
    Rapid Science Orbit for GRACE-FO 1 (SP3 id L64), 30 s, ~3 days behind.
"""

from __future__ import annotations

import gzip
import json
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.time import Time

from dragnet import RAW_DIR
from dragnet.frames import to_datetime64_utc

SP3_DIR = RAW_DIR / "sp3"

# TAI - GPS is exactly 19 s, by definition of GPS time.
TAI_MINUS_GPS_S = 19

# Seconds to wait between two downloads from the same server.
DOWNLOAD_PAUSE_S = 1.0
HTTP_HEADERS = {"User-Agent": "dragnet-research-script"}


# --------------------------------------------------------------------------
# Time scales
# --------------------------------------------------------------------------
def native_to_utc(times_native: np.ndarray, time_system: str) -> np.ndarray:
    """Convert time labels in the file's time system to UTC datetime64[ns]."""
    times_native = np.asarray(times_native, dtype="datetime64[ns]")
    if time_system == "UTC":
        return times_native
    if time_system == "GPS":
        tai_labels = times_native + np.timedelta64(TAI_MINUS_GPS_S, "s")
    elif time_system == "TAI":
        tai_labels = times_native
    else:
        raise ValueError(f"unsupported SP3 time system {time_system!r} (need GPS, UTC or TAI)")
    # astropy applies the leap-second table when going TAI -> UTC.
    return Time(tai_labels, format="datetime64", scale="tai").utc.datetime64


def utc_to_native(times_utc: np.ndarray, time_system: str) -> np.ndarray:
    """Convert UTC datetime64[ns] to labels in the file's time system."""
    times_utc = np.asarray(times_utc, dtype="datetime64[ns]")
    if time_system == "UTC":
        return times_utc
    tai_labels = Time(times_utc, format="datetime64", scale="utc").tai.datetime64
    if time_system == "TAI":
        return tai_labels
    if time_system == "GPS":
        return tai_labels - np.timedelta64(TAI_MINUS_GPS_S, "s")
    raise ValueError(f"unsupported SP3 time system {time_system!r} (need GPS, UTC or TAI)")


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
@dataclass
class PreciseOrbit:
    """One satellite's precise orbit as arrays (n epochs, sorted by time)."""

    sat_id: str  # SP3 satellite id, e.g. "L47" (Swarm A), "L64" (GRACE-FO 1)
    time_system: str  # "GPS", "UTC" or "TAI", as stated in the file header
    frame: str  # coordinate-system label from the header, e.g. "IGc20"
    time_native: np.ndarray  # datetime64[ns], labels in `time_system`
    time_utc: np.ndarray  # datetime64[ns], the same instants in UTC
    pos_km: np.ndarray  # (n, 3) Earth-fixed position
    vel_km_s: np.ndarray | None  # (n, 3) Earth-fixed velocity, or None

    def __len__(self) -> int:
        return len(self.time_native)


def _parse_epoch_line(line: str) -> tuple[np.datetime64, int]:
    """'*  2026 10 07 00 00 10.00000000' -> (datetime64, whole second of day)."""
    year, month, day, hour, minute, second = line[1:].split()
    whole_seconds = int(hour) * 3600 + int(minute) * 60 + int(float(second))
    microseconds = round((float(second) % 1.0) * 1e6)
    stamp = (
        np.datetime64(f"{int(year):04d}-{int(month):02d}-{int(day):02d}", "ns")
        + np.timedelta64(whole_seconds, "s")
        + np.timedelta64(microseconds, "us")
    )
    return stamp, whole_seconds


def _parse_xyz(line: str) -> list[float]:
    """Cut the three 14-character number fields out of a P or V record."""
    return [float(line[4:18]), float(line[18:32]), float(line[32:46])]


def parse_sp3(text: str, sat_id: str | None = None, sample_every_s: int | None = None) -> PreciseOrbit:
    """Parse the text of an SP3-c or SP3-d file.

    sat_id          which satellite to read; default: the first one in the file.
    sample_every_s  keep only epochs whose second-of-day is a multiple of this
                    (e.g. 10 turns a 1 s file into a 10 s one, on a time grid
                    that lines up across files). None keeps every epoch.

    Epochs whose position is missing (SP3 marks that with 0.000000) are dropped.
    """
    lines = text.splitlines()
    if not lines or lines[0][:2] not in ("#c", "#d"):
        raise ValueError("not an SP3-c/d file (first line must start with #c or #d)")

    frame = lines[0][46:51].strip()
    time_system = None
    file_sat_ids: list[str] = []

    times: list[np.datetime64] = []
    positions: list[list[float]] = []
    velocities: list[list[float]] = []
    keep_epoch = False  # is the epoch we are currently inside wanted?
    missing = [np.nan, np.nan, np.nan]

    for line in lines[1:]:
        if line.startswith("EOF"):
            break

        if line.startswith("+ "):
            # Satellite list: 3-character ids starting at column 10.
            ids = [line[i:i + 3] for i in range(9, len(line.rstrip()), 3)]
            file_sat_ids += [s for s in ids if s.strip() not in ("", "0")]
        elif line.startswith("%c") and time_system is None:
            time_system = line[9:12].strip()  # first %c line, columns 10-12

        elif line.startswith("* "):
            if sat_id is None:
                sat_id = file_sat_ids[0]
            stamp, second_of_day = _parse_epoch_line(line)
            keep_epoch = sample_every_s is None or second_of_day % sample_every_s == 0
            if keep_epoch:
                times.append(stamp)
                positions.append(missing)  # filled in by the P record below
                velocities.append(missing)

        elif keep_epoch and line[0] == "P" and line[1:4] == sat_id:
            xyz = _parse_xyz(line)
            if not all(value == 0.0 for value in xyz):  # 0.0 = "no data"
                positions[-1] = xyz
        elif keep_epoch and line[0] == "V" and line[1:4] == sat_id:
            xyz = _parse_xyz(line)
            velocities[-1] = [value * 1e-4 for value in xyz]  # dm/s -> km/s

    if time_system is None:
        raise ValueError("SP3 header has no %c line with the time system")
    if not times:
        raise ValueError("SP3 file contains no epochs")

    time_native = np.array(times, dtype="datetime64[ns]")
    pos = np.array(positions, dtype=float)
    vel = np.array(velocities, dtype=float)

    good = ~np.isnan(pos).any(axis=1)  # drop epochs without a position
    time_native, pos, vel = time_native[good], pos[good], vel[good]
    has_velocity = len(vel) > 0 and not np.isnan(vel).any()

    return PreciseOrbit(
        sat_id=sat_id,
        time_system=time_system,
        frame=frame,
        time_native=time_native,
        time_utc=native_to_utc(time_native, time_system),
        pos_km=pos,
        vel_km_s=vel if has_velocity else None,
    )


def read_sp3_text(path: Path) -> str:
    """Read SP3 text from a plain file, a .gz file, or a .ZIP archive."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return handle.read()
    if suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".sp3")]
            if len(members) != 1:
                raise ValueError(f"{path.name}: expected exactly one .sp3 inside, found {members}")
            return archive.read(members[0]).decode("ascii")
    return path.read_text()


def merge_orbits(orbits: list[PreciseOrbit]) -> PreciseOrbit:
    """Join several files of one satellite into one time-sorted orbit.

    Where two files contain the same epoch, the one listed FIRST wins, so put
    the most accurate product first.
    """
    first = orbits[0]
    for orbit in orbits:
        if orbit.sat_id != first.sat_id or orbit.time_system != first.time_system:
            raise ValueError("cannot merge orbits of different satellites or time systems")

    time_native = np.concatenate([o.time_native for o in orbits])
    pos = np.concatenate([o.pos_km for o in orbits])
    all_have_velocity = all(o.vel_km_s is not None for o in orbits)
    vel = np.concatenate([o.vel_km_s for o in orbits]) if all_have_velocity else None

    # np.unique returns the sorted distinct times and, for each, the index of
    # its FIRST occurrence in the concatenated array.
    _, keep = np.unique(time_native, return_index=True)
    time_native = time_native[keep]
    return PreciseOrbit(
        sat_id=first.sat_id,
        time_system=first.time_system,
        frame=first.frame,
        time_native=time_native,
        time_utc=native_to_utc(time_native, first.time_system),
        pos_km=pos[keep],
        vel_km_s=vel[keep] if vel is not None else None,
    )


def load_orbit(paths: list[Path], sample_every_s: int | None = None) -> PreciseOrbit:
    """Read and merge several SP3 files (earlier in the list = higher priority)."""
    if not paths:
        raise ValueError("no SP3 files given")
    orbits = [parse_sp3(read_sp3_text(p), sample_every_s=sample_every_s) for p in paths]
    return merge_orbits(orbits)


# --------------------------------------------------------------------------
# Interpolation
# --------------------------------------------------------------------------
def lagrange_weights(nodes: np.ndarray, x: float) -> tuple[np.ndarray, np.ndarray]:
    """Weights that turn node values into the interpolated value and slope at x.

    The Lagrange polynomial through points (x_j, y_j) is  p(x) = sum_j L_j(x) y_j
    with basis polynomials

        L_j(x) = product over m != j of (x - x_m) / (x_j - x_m)

    (L_j is 1 at its own node and 0 at all the others.) Differentiating the
    product with the product rule gives

        L_j'(x) = sum over i != j of [ 1 / (x_j - x_i) ] *
                  product over m != i, j of (x - x_m) / (x_j - x_m)

    Returns (L, L') as arrays, so  value = L @ y  and  slope = L' @ y.
    """
    n = len(nodes)
    value_weights = np.ones(n)
    slope_weights = np.zeros(n)
    for j in range(n):
        for m in range(n):
            if m != j:
                value_weights[j] *= (x - nodes[m]) / (nodes[j] - nodes[m])
        for i in range(n):
            if i == j:
                continue
            term = 1.0 / (nodes[j] - nodes[i])
            for m in range(n):
                if m != i and m != j:
                    term *= (x - nodes[m]) / (nodes[j] - nodes[m])
            slope_weights[j] += term
    return value_weights, slope_weights


def interpolate(orbit: PreciseOrbit, times_utc, n_points: int = 10,
                max_gap_factor: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity of the precise orbit at arbitrary UTC times.

    Returns (pos_km, vel_km_s), shape (n, 3) each, in the file's Earth-fixed
    frame. The velocity is the time derivative of the interpolating
    polynomial, so it is the Earth-fixed velocity (see frames.py).

    A row is NaN when
      * the time is outside the data (we never extrapolate), or
      * the n_points neighbours used contain a gap: two consecutive epochs
        further apart than max_gap_factor * (normal spacing).
    Near the start/end of the data the window cannot be centred on the query
    time; it slides inwards and stays inside the data.
    """
    if len(orbit) < n_points:
        raise ValueError(f"need at least {n_points} epochs, have {len(orbit)}")

    # Work in seconds since the first epoch, in the file's own (uniform) time
    # scale. Query times are converted from UTC into that same scale.
    origin = orbit.time_native[0]
    node_s = (orbit.time_native - origin) / np.timedelta64(1, "ns") * 1e-9
    query_native = utc_to_native(to_datetime64_utc(times_utc), orbit.time_system)
    query_s = (query_native - origin) / np.timedelta64(1, "ns") * 1e-9

    step_s = float(np.median(np.diff(node_s)))  # the normal spacing
    max_gap_s = max_gap_factor * step_s

    pos = np.full((len(query_s), 3), np.nan)
    vel = np.full((len(query_s), 3), np.nan)

    for k, t in enumerate(query_s):
        if not (node_s[0] <= t <= node_s[-1]):
            continue  # outside the data: leave NaN

        # Index of the first node at or after t, then a window of n_points
        # nodes around it, shifted if necessary to stay inside the array.
        after = int(np.searchsorted(node_s, t))
        start = after - n_points // 2
        start = min(max(start, 0), len(node_s) - n_points)
        window = slice(start, start + n_points)

        if np.max(np.diff(node_s[window])) > max_gap_s:
            continue  # gap among the neighbours: leave NaN

        # Shift so the query time is 0: keeps the numbers small and accurate.
        weights, slope_weights = lagrange_weights(node_s[window] - t, 0.0)
        pos[k] = weights @ orbit.pos_km[window]
        vel[k] = slope_weights @ orbit.pos_km[window]
    return pos, vel


# --------------------------------------------------------------------------
# Downloading (cached)
# --------------------------------------------------------------------------
def _download(url: str, path: Path) -> Path:
    """Download `url` to `path` unless the file is already there."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, headers=HTTP_HEADERS, timeout=300)
    response.raise_for_status()
    # Write under a temporary name first, so that a download interrupted
    # half-way never leaves a broken file that looks like a finished one.
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(response.content)
    partial.replace(path)
    time.sleep(DOWNLOAD_PAUSE_S)
    return path


def filename_time_range(name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start and end time written in an orbit file name.

    Works for both naming styles:
      SW_OPER_SP3ACOM_2__20261006T235942_20261007T235942_0203.ZIP
      GFZOP_RSO_L64_G_20261125_220000_20261126_120000_v03.sp3.gz
    """
    stamps = re.findall(r"(\d{8})[T_](\d{6})", name)
    if len(stamps) < 2:
        raise ValueError(f"cannot find start/end times in file name {name!r}")
    start = pd.Timestamp(f"{stamps[0][0]}T{stamps[0][1]}")
    end = pd.Timestamp(f"{stamps[1][0]}T{stamps[1][1]}")
    return start, end


# ---- ESA Swarm ------------------------------------------------------------
SWARM_SERVER = "https://swarm-diss.eo.esa.int/"
SWARM_FOLDERS = {
    "precise": "swarm/Level2daily/Latest_baselines/POD/RD/Sat_{letter}",
    "medium": "swarm/Level1b/Latest_baselines/MODx_SC/Sat_{letter}",
    "fast": "swarm/Fast/Level1b/MODx_SC/Sat_{letter}",
}
SWARM_LETTERS = {"swarm_a": "A", "swarm_b": "B", "swarm_c": "C"}
SWARM_LISTING_MAX_AGE_H = 12.0


def list_swarm_folder(folder: str, cache_dir: Path, max_age_h: float = SWARM_LISTING_MAX_AGE_H) -> list[str]:
    """Names of all files in one folder of the Swarm server (cached on disk).

    The server's web page fills its file table from a small JSON interface:
        ?do=list&maxfiles=500&pos=<offset>&file=<folder>
    It returns at most 500 entries per call, so we ask repeatedly, moving the
    offset, until an empty page comes back.
    """
    cache_dir = Path(cache_dir)
    cache_path = cache_dir / ("_listing_" + folder.replace("/", "_") + ".json")
    if cache_path.exists():
        age_h = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_h < max_age_h:
            return json.loads(cache_path.read_text())

    names: list[str] = []
    while True:
        url = f"{SWARM_SERVER}?do=list&maxfiles=500&pos={len(names)}&file={quote(folder, safe='')}"
        response = requests.get(url, headers=HTTP_HEADERS, timeout=120)
        response.raise_for_status()
        page = response.json()
        if not page.get("success"):
            raise RuntimeError(f"Swarm server refused to list {folder}: {page}")
        entries = [entry["name"] for entry in page["results"] if not entry["is_dir"]]
        if not page["results"]:
            break
        names += entries
        time.sleep(DOWNLOAD_PAUSE_S)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(names))
    return names


def _newest_version_per_start(names: list[str]) -> list[str]:
    """Some days exist in two processing versions (..._0201 and ..._0203).

    Keep only the highest version for each start time. Sorting the names puts
    the higher version last, so a dict keyed by start time keeps that one.
    """
    by_start = {}
    for name in sorted(names):
        by_start[filename_time_range(name)[0]] = name
    return list(by_start.values())


def download_swarm_orbits(sat_key: str, start, end, product: str = "precise",
                          sp3_dir: Path = SP3_DIR) -> list[Path]:
    """Download the Swarm orbit files that overlap [start, end] (UTC).

    product: "precise", "medium" or "fast" (see module docstring).
    Files are stored as downloaded (.ZIP) in data/raw/sp3/<sat_key>/ and are
    never downloaded twice. Returns the local paths, oldest first.
    """
    if sat_key not in SWARM_LETTERS:
        raise ValueError(f"{sat_key!r} is not a Swarm satellite")
    if product not in SWARM_FOLDERS:
        raise ValueError(f"product must be one of {list(SWARM_FOLDERS)}")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    folder = SWARM_FOLDERS[product].format(letter=SWARM_LETTERS[sat_key])
    target_dir = Path(sp3_dir) / sat_key

    names = [n for n in list_swarm_folder(folder, target_dir) if n.upper().endswith(".ZIP")]
    wanted = []
    for name in _newest_version_per_start(names):
        file_start, file_end = filename_time_range(name)
        if file_start <= end and file_end >= start:  # the two intervals overlap
            wanted.append(name)

    paths = []
    for name in wanted:
        url = f"{SWARM_SERVER}?do=download&file={quote(folder + '/' + name, safe='')}"
        paths.append(_download(url, target_dir / name))
    return paths


# ---- GFZ GRACE-FO ---------------------------------------------------------
GFZ_RSO_URL = "https://isdc-data.gfz.de/grace-fo/ORBIT/{sp3_id}/RSO/{year}/{doy:03d}/"
GFZ_SP3_IDS = {"grace_fo_1": "L64"}


def download_gracefo_orbits(sat_key: str, start, end, sp3_dir: Path = SP3_DIR) -> list[Path]:
    """Download GFZ Rapid Science Orbit files for GRACE-FO covering [start, end].

    GFZ publishes two overlapping 14-hour arcs per day in a folder per
    day-of-year (22:00 the day before -> 12:00, and 10:00 -> 24:00). The
    version in the file name changed over the years (v02, v03), so the names
    are read from the folder listing, not guessed. Days already on disk are
    not listed again. A day that GFZ did not publish is skipped.
    """
    if sat_key not in GFZ_SP3_IDS:
        raise ValueError(f"{sat_key!r} has no GFZ orbit source configured")
    sp3_id = GFZ_SP3_IDS[sat_key]
    target_dir = Path(sp3_dir) / sat_key
    target_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for day in pd.date_range(pd.Timestamp(start).floor("D"), pd.Timestamp(end).floor("D"), freq="D"):
        ymd = day.strftime("%Y%m%d")
        # The two arcs of this day: one ENDS at 12:00, one STARTS at 10:00.
        cached = sorted(target_dir.glob(f"GFZOP_RSO_{sp3_id}_G_*_{ymd}_120000_*.sp3.gz"))
        cached += sorted(target_dir.glob(f"GFZOP_RSO_{sp3_id}_G_{ymd}_100000_*.sp3.gz"))
        if len(cached) == 2:
            paths += cached
            continue

        folder_url = GFZ_RSO_URL.format(sp3_id=sp3_id, year=day.year, doy=day.dayofyear)
        response = requests.get(folder_url, headers=HTTP_HEADERS, timeout=120)
        if response.status_code == 404:
            continue  # GFZ has no folder for this day
        response.raise_for_status()
        time.sleep(DOWNLOAD_PAUSE_S)
        for name in sorted(set(re.findall(r'href="(GFZOP_RSO_[^"]+\.sp3\.gz)"', response.text))):
            paths.append(_download(folder_url + name, target_dir / name))
    return paths


# ---- One entry point, and reading the cache back ---------------------------
def download_orbits(sat_key: str, start, end, product: str = "precise",
                    sp3_dir: Path = SP3_DIR) -> list[Path]:
    """Download precise-orbit files for any configured satellite."""
    if sat_key in SWARM_LETTERS:
        return download_swarm_orbits(sat_key, start, end, product, sp3_dir)
    if sat_key in GFZ_SP3_IDS:
        return download_gracefo_orbits(sat_key, start, end, sp3_dir)
    raise ValueError(
        f"no precise-orbit source configured for {sat_key!r}. "
        f"Known: {sorted(SWARM_LETTERS) + sorted(GFZ_SP3_IDS)}"
    )


def _accuracy_rank(path: Path) -> int:
    """0 = best. Used to let the precise product win over medium over fast."""
    name = path.name
    if "FAST_MOD" in name:
        return 2
    if "OPER_MOD" in name:
        return 1
    return 0


def cached_orbit_files(sat_key: str, start=None, end=None, sp3_dir: Path = SP3_DIR) -> list[Path]:
    """Orbit files already on disk for a satellite, best product first.

    If start/end are given, only files whose name overlaps that span (with one
    minute of slack for the GPS/UTC offset in file names) are returned.
    """
    folder = Path(sp3_dir) / sat_key
    files = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() not in (".zip", ".gz", ".sp3"):
            continue
        file_start, file_end = filename_time_range(path.name)
        slack = pd.Timedelta(minutes=1)
        if start is not None and file_end < pd.Timestamp(start) - slack:
            continue
        if end is not None and file_start > pd.Timestamp(end) + slack:
            continue
        files.append(path)
    return sorted(files, key=lambda p: (_accuracy_rank(p), p.name))


if __name__ == "__main__":
    # Small demonstration: one day of Swarm A precise orbit.
    day = "2026-10-07"
    files = download_orbits("swarm_a", f"{day} 06:00", f"{day} 18:00", product="precise")
    orbit = load_orbit(files)
    spacing = np.median(np.diff(orbit.time_native)) / np.timedelta64(1, "s")
    print(f"files:        {[f.name for f in files]}")
    print(f"satellite id: {orbit.sat_id}   frame: {orbit.frame}   time system: {orbit.time_system}")
    print(f"epochs:       {len(orbit)}  spacing {spacing:.0f} s")
    print(f"first epoch:  {orbit.time_native[0]} ({orbit.time_system}) = {orbit.time_utc[0]} UTC")
    pos, vel = interpolate(orbit, [f"{day} 12:00:05"])
    print(f"position at {day} 12:00:05 UTC: {pos[0]} km, |r| = {np.linalg.norm(pos[0]):.3f} km")
    print(f"Earth-fixed speed: {np.linalg.norm(vel[0]):.4f} km/s")
