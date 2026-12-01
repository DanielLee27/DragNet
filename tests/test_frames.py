"""Tests for dragnet.frames: frame conversions and the RTN projection.

Reference case
--------------
The TEME -> ITRF example from Vallado, Crawford, Hujsak & Kelso (2006),
"Revisiting Spacetrack Report #3", AIAA 2006-6753, Appendix C
(https://celestrak.org/publications/AIAA/2006-6753/AIAA-2006-6753-Rev2.pdf).
Epoch 2004-04-06 07:51:28.386 UTC. The numbers below were copied from
astropy's own test-suite (astropy/coordinates/tests/
test_intermediate_transformations.py::test_teme_itrf, astropy 8.0.3), which
quotes that paper. They were not typed from memory.
"""

import numpy as np
import pytest
from astropy.time import Time

from dragnet import frames

VALLADO_EPOCH = "2004-04-06T07:51:28.386"
R_TEME = np.array([5094.18016210, 6127.64465050, 6380.34453270])  # km
V_TEME = np.array([-4.746131487, 0.785818041, 5.531931288])  # km/s
R_ITRF = np.array([-1033.479383, 7901.2952740, 6380.35659580])  # km
V_ITRF = np.array([-3.225636520, -2.872451450, 5.531924446])  # km/s

# Earth-orientation values Vallado used in that example.
VALLADO_DUT1_S = -0.4399619  # UT1 - UTC
VALLADO_XP_ARCSEC = -0.140682  # polar motion
VALLADO_YP_ARCSEC = 0.333309
VALLADO_LOD_S = 0.0015563  # excess length of day

ARCSEC = np.pi / 180.0 / 3600.0  # one arcsecond in radians


# --------------------------------------------------------------------------
# TEME -> ITRS against the published reference
# --------------------------------------------------------------------------
def test_teme_to_itrs_matches_vallado_reference():
    """astropy route vs Vallado's published ITRF numbers.

    Tolerance 0.5 m / 1 mm/s. Why not tighter: astropy uses today's final
    IERS value UT1-UTC = -0.440425 s, Vallado used -0.4399619 s. That 0.46 ms
    difference turns the Earth by 0.46e-3 s * 7.29e-5 rad/s * 8000 km = 0.27 m,
    and 0.27 m is exactly the difference we measure. A real frame bug would be
    kilometres to thousands of kilometres, so 0.5 m is a sharp test.
    """
    r_itrs, v_itrs = frames.teme_to_itrs(R_TEME, V_TEME, VALLADO_EPOCH)
    assert r_itrs.shape == (1, 3)
    assert np.allclose(r_itrs[0], R_ITRF, atol=0.5e-3)  # 0.5 m in km
    assert np.allclose(v_itrs[0], V_ITRF, atol=1e-6)  # 1 mm/s in km/s


def gmst1982(days_since_j2000_ut1: float) -> float:
    """Greenwich Mean Sidereal Time (IAU 1982 model), in radians.

    This is the angle the Earth has turned; TEME -> Earth-fixed is a rotation
    about z by this angle. The polynomial gives seconds of time as a function
    of Julian centuries of UT1 since J2000. The test below checks it
    numerically against the published example, so it is not taken on trust.
    """
    centuries = days_since_j2000_ut1 / 36525.0
    seconds = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * centuries
        + 0.093104 * centuries**2
        - 6.2e-6 * centuries**3
    )
    return np.deg2rad((seconds % 86400.0) / 240.0)  # 240 s of time = 1 degree


def test_textbook_rotation_reproduces_vallado_to_millimetres():
    """Hand-written TEME -> ITRF with Vallado's own Earth-orientation values.

    This proves we understand what the library does: one rotation about z by
    GMST, then the small polar-motion rotation. With the same inputs as the
    paper it must agree to rounding (we allow 1 mm and 0.01 mm/s).
    """
    t = Time(VALLADO_EPOCH, scale="utc")
    # Keep the two halves of the Julian date separate so we do not lose
    # precision (a float64 Julian date only resolves ~40 microseconds).
    days = (t.jd1 - 2451545.0) + t.jd2 + VALLADO_DUT1_S / 86400.0
    theta = gmst1982(days)

    c, s = np.cos(theta), np.sin(theta)
    rot_z = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    r_pef = rot_z @ R_TEME  # "pseudo Earth fixed": before polar motion

    # Earth-fixed velocity = rotated inertial velocity MINUS omega x r.
    omega = 7.29211514670698e-05 * (1.0 - VALLADO_LOD_S / 86400.0)
    v_pef = rot_z @ V_TEME - np.cross([0.0, 0.0, omega], r_pef)

    # Polar motion: a rotation by tiny angles xp, yp (small-angle form).
    xp = VALLADO_XP_ARCSEC * ARCSEC
    yp = VALLADO_YP_ARCSEC * ARCSEC
    polar = np.array([[1.0, 0.0, xp], [0.0, 1.0, -yp], [-xp, yp, 1.0]])

    assert np.allclose(polar @ r_pef, R_ITRF, atol=1e-6)  # 1 mm
    assert np.allclose(polar @ v_pef, V_ITRF, atol=1e-8)  # 0.01 mm/s


def test_skyfield_agrees_with_astropy_at_reference_epoch():
    """Two independent libraries, same input, same answer.

    Tolerance 20 m: skyfield applies no polar motion by default. The pole was
    0.33 arcsec away from its reference position on that day, which moves a
    point at 6400-8000 km radius by ~10-13 m (measured difference: 12 m).
    """
    r_astropy, _ = frames.teme_to_itrs(R_TEME, V_TEME, VALLADO_EPOCH)
    r_skyfield = frames.teme_to_itrs_skyfield(R_TEME, VALLADO_EPOCH)
    difference_m = np.linalg.norm(r_astropy - r_skyfield) * 1000.0
    assert difference_m < 20.0


def test_skyfield_agrees_with_astropy_on_recent_dates_at_150m():
    """Recent dates: skyfield's built-in UT1 table is a stale prediction.

    Measured: 17 m in 2015, 110 m in Dec 2026 (UT1 off by 0.18 s). So the
    libraries only agree to ~100 m there. Still a useful guard: a wrong frame
    would be off by thousands of km. This is why astropy is the primary route.
    """
    times = ["2015-03-17T12:00:00", "2026-12-01T06:09:00"]
    r = np.tile(R_TEME, (2, 1))
    v = np.tile(V_TEME, (2, 1))
    r_astropy, _ = frames.teme_to_itrs(r, v, times)
    r_skyfield = frames.teme_to_itrs_skyfield(r, times)
    difference_m = np.linalg.norm(r_astropy - r_skyfield, axis=1) * 1000.0
    assert np.all(difference_m < 150.0)


# --------------------------------------------------------------------------
# Internal consistency of the conversions
# --------------------------------------------------------------------------
def test_rotations_preserve_length_and_gcrs_speed():
    """A frame change is a rotation: |r| never changes. Inertial speed is the
    same in TEME and GCRS, but the Earth-fixed speed is different."""
    r_gcrs, v_gcrs = frames.teme_to_gcrs(R_TEME, V_TEME, VALLADO_EPOCH)
    r_itrs, v_itrs = frames.teme_to_itrs(R_TEME, V_TEME, VALLADO_EPOCH)

    assert np.isclose(np.linalg.norm(r_gcrs), np.linalg.norm(R_TEME), atol=1e-9)
    assert np.isclose(np.linalg.norm(r_itrs), np.linalg.norm(R_TEME), atol=1e-9)
    assert np.isclose(np.linalg.norm(v_gcrs), np.linalg.norm(V_TEME), atol=1e-9)
    # Earth-fixed speed differs from inertial speed by a few hundred m/s.
    assert abs(np.linalg.norm(v_itrs) - np.linalg.norm(V_TEME)) > 0.1


def test_teme_to_gcrs_equals_teme_to_itrs_then_itrs_to_gcrs():
    """Going TEME -> GCRS directly or via ITRS must give the same state."""
    times = [VALLADO_EPOCH, "2026-12-01T06:09:00"]
    r = np.tile(R_TEME, (2, 1))
    v = np.tile(V_TEME, (2, 1))

    r_direct, v_direct = frames.teme_to_gcrs(r, v, times)
    r_itrs, v_itrs = frames.teme_to_itrs(r, v, times)
    r_via, v_via = frames.itrs_to_gcrs(r_itrs, v_itrs, times)

    assert np.allclose(r_direct, r_via, atol=1e-6)  # 1 mm
    assert np.allclose(v_direct, v_via, atol=1e-9)  # 0.001 mm/s


def test_rtn_from_earth_fixed_data_needs_the_omega_cross_r_term():
    """The velocity trap, demonstrated with numbers.

    Project the same 1 km-ish error vector three ways:
      a) in GCRS with inertial velocity (the reference);
      b) in ITRS with v + omega x r  -> must match (a);
      c) in ITRS with the raw Earth-fixed velocity -> WRONG: the T and N
         components come out visibly different (the orbit plane is tilted).
    """
    time = [VALLADO_EPOCH]
    error_teme = np.array([1.0, 2.0, 3.0])  # km, arbitrary

    r_gcrs, v_gcrs = frames.teme_to_gcrs(R_TEME, V_TEME, time)
    r_itrs, v_itrs = frames.teme_to_itrs(R_TEME, V_TEME, time)
    # The same displaced point, converted to each frame, gives the error
    # vector expressed along each frame's axes.
    shifted_gcrs, _ = frames.teme_to_gcrs(R_TEME + error_teme, V_TEME, time)
    shifted_itrs, _ = frames.teme_to_itrs(R_TEME + error_teme, V_TEME, time)

    rtn_reference = frames.project_rtn(r_gcrs, v_gcrs, shifted_gcrs - r_gcrs)
    v_fixed = frames.inertial_velocity_in_itrs_axes(r_itrs, v_itrs)
    rtn_correct = frames.project_rtn(r_itrs, v_fixed, shifted_itrs - r_itrs)
    rtn_wrong = frames.project_rtn(r_itrs, v_itrs, shifted_itrs - r_itrs)

    assert np.allclose(rtn_correct, rtn_reference, atol=1e-6)  # 1 mm
    # Radial is fine either way (it only needs r) ...
    assert np.isclose(rtn_wrong[0, 0], rtn_reference[0, 0], atol=1e-9)
    # ... but cross-track is off by tens of metres per km of error.
    assert abs(rtn_wrong[0, 2] - rtn_reference[0, 2]) > 0.01


def test_itrs_to_geodetic_known_points():
    """Equator at Greenwich, 500 km up; and the north pole, 400 km up."""
    equatorial_radius = 6378.137  # WGS-84, km
    polar_radius = 6356.752314245
    lat, lon, height = frames.itrs_to_geodetic(
        [[equatorial_radius + 500.0, 0.0, 0.0], [0.0, 0.0, polar_radius + 400.0]]
    )
    assert np.allclose(lat, [0.0, 90.0], atol=1e-9)
    assert np.isclose(lon[0], 0.0, atol=1e-9)
    assert np.allclose(height, [500.0, 400.0], atol=1e-6)


def test_time_helper_treats_naive_as_utc_and_converts_aware():
    naive = frames.to_datetime64_utc("2024-05-10T12:00:00")
    aware = frames.to_datetime64_utc("2024-05-10T14:00:00+02:00")
    assert naive[0] == aware[0] == np.datetime64("2024-05-10T12:00:00")


# --------------------------------------------------------------------------
# RTN projection
# --------------------------------------------------------------------------
# A circular equatorial orbit: satellite on the x axis moving along +y.
R_CIRC = np.array([7000.0, 0.0, 0.0])
V_CIRC = np.array([0.0, 7.5, 0.0])


def test_rtn_basis_is_orthonormal_and_right_handed():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(50, 3)) * 7000.0
    v = rng.normal(size=(50, 3)) * 7.5
    r_hat, t_hat, n_hat = frames.rtn_basis(r, v)

    for unit in (r_hat, t_hat, n_hat):
        assert np.allclose(np.linalg.norm(unit, axis=1), 1.0)
    assert np.allclose(np.sum(r_hat * t_hat, axis=1), 0.0, atol=1e-12)
    assert np.allclose(np.sum(r_hat * n_hat, axis=1), 0.0, atol=1e-12)
    assert np.allclose(np.sum(t_hat * n_hat, axis=1), 0.0, atol=1e-12)
    # Right-handed: R x T = N.
    assert np.allclose(np.cross(r_hat, t_hat), n_hat, atol=1e-12)


def test_along_velocity_offset_on_circular_orbit_is_pure_along_track():
    error = 3.0 * V_CIRC / np.linalg.norm(V_CIRC)  # 3 km ahead
    assert np.allclose(frames.project_rtn(R_CIRC, V_CIRC, error), [0.0, 3.0, 0.0])


def test_radial_offset_is_pure_radial():
    error = -2.0 * R_CIRC / np.linalg.norm(R_CIRC)  # 2 km too low
    assert np.allclose(frames.project_rtn(R_CIRC, V_CIRC, error), [-2.0, 0.0, 0.0])


def test_angular_momentum_offset_is_pure_cross_track():
    h = np.cross(R_CIRC, V_CIRC)
    error = 0.5 * h / np.linalg.norm(h)
    assert np.allclose(frames.project_rtn(R_CIRC, V_CIRC, error), [0.0, 0.0, 0.5])


def test_rtn_keeps_the_length_of_the_error_vector():
    """RTN is a rotation, so sqrt(R^2 + T^2 + N^2) = |error|."""
    rng = np.random.default_rng(1)
    r = rng.normal(size=(20, 3)) * 7000.0
    v = rng.normal(size=(20, 3)) * 7.5
    error = rng.normal(size=(20, 3))
    rtn = frames.project_rtn(r, v, error)
    assert np.allclose(np.linalg.norm(rtn, axis=1), np.linalg.norm(error, axis=1))


def test_on_eccentric_orbit_velocity_is_not_pure_along_track():
    """T is perpendicular to R by construction; velocity is not (unless the
    orbit is circular). So a velocity-direction offset has a radial part."""
    v_eccentric = np.array([1.0, 7.5, 0.0])  # has a radial (outward) component
    error = v_eccentric / np.linalg.norm(v_eccentric)
    radial, along, cross = frames.project_rtn(R_CIRC, v_eccentric, error)
    assert radial > 0.1 and along > 0.9
    assert np.isclose(cross, 0.0)


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        frames.teme_to_itrs([1.0, 2.0], [1.0, 2.0], VALLADO_EPOCH)
