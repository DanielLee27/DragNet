"""Coordinate frames and the RTN projection.

Why this module exists
----------------------
Two data sources describe the same satellite in two different frames:

* SGP4 (the TLE propagator) outputs position/velocity in **TEME** ("True
  Equator, Mean Equinox"): an *almost* inertial frame that only SGP4 uses.
* Precise orbits (SP3 files) are given in **ITRS / ITRF**: the Earth-fixed
  frame that rotates with the Earth (x axis through Greenwich, z axis through
  the pole).

Before subtracting one from the other, both must be in the same frame at the
same instant. Getting this wrong gives errors of hundreds to thousands of km
without any crash, so every conversion here is tested against a published
reference case (tests/test_frames.py).

The three frames
----------------
TEME  quasi-inertial, SGP4's native frame.
GCRS  inertial (non-rotating), geocentric. The modern "J2000-like" frame.
ITRS  Earth-fixed, rotates once per sidereal day. SP3 files live here.

TEME -> ITRS is essentially one rotation about the z axis by the Greenwich
sidereal angle (how far the Earth has turned), plus a tiny "polar motion"
correction (the pole wanders by ~10 m). The sidereal angle depends on **UT1**
(the time scale that follows the Earth's actual rotation), which differs from
UTC by up to 0.9 s. A 0.1 s UT1 error moves a LEO satellite ~50 m in ITRS.
astropy looks UT1-UTC and polar motion up in IERS tables that ship with it
(the `astropy-iers-data` package), which is why astropy is the primary
converter here and skyfield is used only as an independent cross-check.

Velocity trap
-------------
"Velocity in ITRS" is the velocity seen by an observer rotating with the
Earth. It is NOT the inertial velocity: they differ by omega x r (about
0.5 km/s in LEO). The RTN frame must be built from the *inertial* velocity,
because the orbit plane is fixed in inertial space, not on the rotating Earth.

Times
-----
Every function takes UTC times. Anything pandas understands is accepted
(strings, datetime, numpy datetime64, pandas Timestamp/DatetimeIndex).
Time-zone-naive values are taken to be UTC.

Units: km and km/s everywhere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import (
    GCRS,
    ITRS,
    TEME,
    CartesianDifferential,
    CartesianRepresentation,
    EarthLocation,
)
from astropy.time import Time

# Earth's rotation rate in rad/s (IERS / WGS-84 nominal value).
EARTH_ROTATION_RAD_S = 7.292115e-5


# --------------------------------------------------------------------------
# Time helpers
# --------------------------------------------------------------------------
def to_datetime64_utc(times) -> np.ndarray:
    """Turn any time-like input into a 1-D numpy array of UTC datetime64[ns].

    Time-zone-aware inputs are converted to UTC; naive inputs are assumed UTC.
    """
    index = pd.DatetimeIndex(np.atleast_1d(times))
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.to_numpy(dtype="datetime64[ns]")


def to_astropy_utc(times) -> Time:
    """Turn any time-like input into an astropy Time array on the UTC scale.

    astropy needs to know the time *scale* (UTC, TAI, UT1, ...) so that it can
    convert between them correctly, including leap seconds.
    """
    return Time(to_datetime64_utc(times), format="datetime64", scale="utc")


# --------------------------------------------------------------------------
# Frame conversions (astropy)
# --------------------------------------------------------------------------
def _as_rows(vectors) -> np.ndarray:
    """Make sure the input is a float array of shape (n, 3)."""
    array = np.atleast_2d(np.asarray(vectors, dtype=float))
    if array.shape[1] != 3:
        raise ValueError(f"expected vectors of shape (n, 3), got {array.shape}")
    return array


def _astropy_state(r_km, v_km_s):
    """Pack position + velocity arrays into astropy's representation object."""
    r = _as_rows(r_km)
    v = _as_rows(v_km_s)
    velocity = CartesianDifferential(v[:, 0], v[:, 1], v[:, 2], unit=u.km / u.s)
    return CartesianRepresentation(
        r[:, 0], r[:, 1], r[:, 2], unit=u.km, differentials={"s": velocity}
    )


def _unpack_state(coord) -> tuple[np.ndarray, np.ndarray]:
    """Pull (n, 3) position [km] and velocity [km/s] arrays out of a frame."""
    cart = coord.cartesian
    r = cart.xyz.to_value(u.km).T
    v = cart.differentials["s"].d_xyz.to_value(u.km / u.s).T
    return r, v


def teme_to_itrs(r_teme_km, v_teme_km_s, times_utc):
    """SGP4 output (TEME) -> Earth-fixed (ITRS).

    Returns (r_itrs_km, v_itrs_km_s), each of shape (n, 3).
    NOTE: v_itrs is the velocity *relative to the rotating Earth*.
    """
    t = to_astropy_utc(times_utc)
    teme = TEME(_astropy_state(r_teme_km, v_teme_km_s), obstime=t)
    return _unpack_state(teme.transform_to(ITRS(obstime=t)))


def teme_to_gcrs(r_teme_km, v_teme_km_s, times_utc):
    """SGP4 output (TEME) -> inertial (GCRS). Velocity is inertial."""
    t = to_astropy_utc(times_utc)
    teme = TEME(_astropy_state(r_teme_km, v_teme_km_s), obstime=t)
    return _unpack_state(teme.transform_to(GCRS(obstime=t)))


def itrs_to_gcrs(r_itrs_km, v_itrs_km_s, times_utc):
    """Earth-fixed (ITRS) -> inertial (GCRS).

    v_itrs must be the Earth-fixed velocity (what SP3 files contain). astropy
    adds the omega x r term for us, so the returned velocity is inertial.
    """
    t = to_astropy_utc(times_utc)
    itrs = ITRS(_astropy_state(r_itrs_km, v_itrs_km_s), obstime=t)
    return _unpack_state(itrs.transform_to(GCRS(obstime=t)))


def inertial_velocity_in_itrs_axes(r_itrs_km, v_itrs_km_s) -> np.ndarray:
    """Inertial velocity, written along the (instantaneous) ITRS axes.

    v_inertial = v_earth_fixed + omega x r,   omega = (0, 0, Earth rate).

    This is the textbook "transport theorem" for a rotating frame. It gives a
    second, independent way to build the RTN frame directly from Earth-fixed
    data (used as a cross-check in the tests). It ignores the tiny wobble of
    the rotation axis (polar motion, precession), which changes the direction
    of the velocity by less than 1e-7 rad.
    """
    r = _as_rows(r_itrs_km)
    v = _as_rows(v_itrs_km_s)
    omega = np.array([0.0, 0.0, EARTH_ROTATION_RAD_S])
    return v + np.cross(omega, r)


def itrs_to_geodetic(r_itrs_km):
    """Earth-fixed position -> (latitude deg, longitude deg, height km).

    Geodetic latitude/height are measured from the WGS-84 ellipsoid (the
    flattened Earth shape), not from a sphere.
    """
    r = _as_rows(r_itrs_km)
    location = EarthLocation.from_geocentric(r[:, 0], r[:, 1], r[:, 2], unit=u.km)
    geodetic = location.to_geodetic("WGS84")
    return (
        geodetic.lat.to_value(u.deg),
        geodetic.lon.to_value(u.deg),
        geodetic.height.to_value(u.km),
    )


# --------------------------------------------------------------------------
# Independent cross-check with skyfield
# --------------------------------------------------------------------------
def teme_to_itrs_skyfield(r_teme_km, times_utc) -> np.ndarray:
    """TEME -> ITRS position using skyfield instead of astropy (cross-check).

    Uses skyfield's own built-in time tables. Two known differences from the
    astropy route, both measured in tests/test_frames.py:

    * skyfield applies no polar motion by default (up to ~15 m in LEO);
    * its built-in UT1 table is a *prediction* for recent dates. For late 2026
      it is off by ~0.18 s, i.e. ~90 m. So do not use this for real work on
      recent dates; it exists to catch gross (km-level) frame mistakes.
    """
    from skyfield.api import load
    from skyfield.framelib import itrs as skyfield_itrs
    from skyfield.sgp4lib import TEME as skyfield_teme

    r = _as_rows(r_teme_km)
    timescale = load.timescale(builtin=True)  # builtin=True: no download
    t = timescale.from_astropy(to_astropy_utc(times_utc))

    # Each skyfield frame gives the rotation matrix from GCRS to that frame.
    # So TEME -> ITRS is: undo (GCRS -> TEME), then apply (GCRS -> ITRS).
    gcrs_to_teme = np.moveaxis(np.atleast_3d(skyfield_teme.rotation_at(t)), -1, 0)
    gcrs_to_itrs = np.moveaxis(np.atleast_3d(skyfield_itrs.rotation_at(t)), -1, 0)

    r_itrs = np.empty_like(r)
    for i in range(len(r)):
        r_gcrs = gcrs_to_teme[i].T @ r[i]  # transpose = inverse rotation
        r_itrs[i] = gcrs_to_itrs[i] @ r_gcrs
    return r_itrs


# --------------------------------------------------------------------------
# RTN projection
# --------------------------------------------------------------------------
def rtn_basis(r, v_inertial):
    """Unit vectors of the RTN (radial / along-track / cross-track) frame.

    R  radial:       along the position vector (away from Earth's centre).
    N  cross-track:  along the angular momentum r x v (normal to the orbit plane).
    T  along-track:  N x R. It completes the right-handed set and points
                     roughly along the velocity (exactly along it for a
                     circular orbit).

    `r` and `v_inertial` must be expressed along the same axes, and the
    velocity must be INERTIAL (see module docstring). Works on single vectors
    of shape (3,) or stacks of shape (n, 3).
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v_inertial, dtype=float)

    r_hat = r / np.linalg.norm(r, axis=-1, keepdims=True)
    h = np.cross(r, v)  # angular momentum per unit mass
    n_hat = h / np.linalg.norm(h, axis=-1, keepdims=True)
    t_hat = np.cross(n_hat, r_hat)
    return r_hat, t_hat, n_hat


def project_rtn(r_true, v_true_inertial, error_vector) -> np.ndarray:
    """Split an error vector into (radial, along-track, cross-track) parts.

    The RTN frame is built at the TRUE position (project convention, see
    schema.py). `error_vector` must be expressed along the same axes as
    `r_true` and `v_true_inertial`.

    Returns an array of shape (..., 3): columns are R, T, N in the same units
    as `error_vector`.
    """
    r_hat, t_hat, n_hat = rtn_basis(r_true, v_true_inertial)
    error = np.asarray(error_vector, dtype=float)
    # A dot product with a unit vector is the component along that direction.
    radial = np.sum(error * r_hat, axis=-1)
    along = np.sum(error * t_hat, axis=-1)
    cross = np.sum(error * n_hat, axis=-1)
    return np.stack([radial, along, cross], axis=-1)
