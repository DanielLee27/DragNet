"""Phase 0: first propagation. Plot one day of Swarm A's ground track.

Steps (each is one function call into the dragnet package):
  1. Get the latest Swarm A TLE from CelesTrak (cached on disk).
  2. Propagate it for 24 hours with SGP4  -> position in the TEME frame.
  3. Rotate TEME -> ITRS (Earth-fixed), so the Earth's rotation is removed.
  4. Convert Earth-fixed x, y, z -> latitude, longitude.
  5. Plot longitude vs latitude: the "ground track", the path of the point
     directly below the satellite.

What to look for in the picture:
  * The track reaches up to latitude ~87.3 deg = the orbit's inclination.
  * Each orbit (~93 min) is shifted ~23 deg west of the previous one, because
    the Earth turns underneath while the orbit plane stays fixed in space.

Run:  python scripts/phase0_ground_track.py
"""

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dragnet import FIGURES_DIR, frames, tle
from dragnet.schema import SATELLITES

SATELLITE = SATELLITES["swarm_a"]
STEP_SECONDS = 30
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#666666"


def break_at_date_line(lon_deg: np.ndarray, lat_deg: np.ndarray):
    """Insert NaN where the track jumps from +180 to -180 degrees longitude.

    Without this matplotlib would draw a long horizontal line across the map
    every time the satellite crosses the date line. A NaN makes it lift the pen.
    """
    lon = lon_deg.astype(float).copy()
    lat = lat_deg.astype(float).copy()
    jumps = np.where(np.abs(np.diff(lon)) > 180.0)[0]
    lon = np.insert(lon, jumps + 1, np.nan)
    lat = np.insert(lat, jumps + 1, np.nan)
    return lon, lat


def main() -> None:
    # 1. Latest TLE.
    record = tle.fetch_latest_tle(SATELLITE.norad_id)
    print(f"TLE for {SATELLITE.name} (NORAD {record.norad_id})")
    print(f"  {record.line1}\n  {record.line2}")
    print(f"  epoch            {record.epoch} UTC")
    print(f"  mean motion      {record.mean_motion_rev_day:.5f} rev/day "
          f"(period {1440.0 / record.mean_motion_rev_day:.1f} min)")
    print(f"  inclination      {record.inclination_deg:.3f} deg")
    print(f"  eccentricity     {record.eccentricity:.6f}")
    print(f"  B* (drag term)   {record.bstar:.3e} 1/earth-radii")
    print(f"  mean altitude    {record.altitude_km:.0f} km")

    # 2. SGP4 for one day, starting at the TLE epoch.
    n_steps = 24 * 3600 // STEP_SECONDS + 1
    times = pd.date_range(record.epoch, periods=n_steps, freq=f"{STEP_SECONDS}s")
    r_teme, v_teme = tle.propagate(record, times)

    # 3. + 4. TEME -> Earth-fixed -> latitude / longitude / height.
    r_itrs, _ = frames.teme_to_itrs(r_teme, v_teme, times)
    lat, lon, height = frames.itrs_to_geodetic(r_itrs)
    print(f"\nPropagated {n_steps} points over 24 h.")
    print(f"  latitude range   {lat.min():.2f} .. {lat.max():.2f} deg")
    print(f"  height range     {height.min():.1f} .. {height.max():.1f} km (above the ellipsoid)")

    # 5. Plot.
    lon_plot, lat_plot = break_at_date_line(lon, lat)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(lon_plot, lat_plot, color=BLUE, linewidth=0.9)

    # Highlight the first orbit so the direction of travel is visible.
    first_orbit = times <= times[0] + pd.Timedelta(minutes=1440.0 / record.mean_motion_rev_day)
    lon_first, lat_first = break_at_date_line(lon[first_orbit], lat[first_orbit])
    ax.plot(lon_first, lat_first, color=ORANGE, linewidth=2.0, label="first orbit after the TLE epoch")
    ax.plot(lon[0], lat[0], "o", color=ORANGE, markersize=8, markeredgecolor="white",
            label="position at the TLE epoch")

    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.set_xlabel("Longitude (deg east)", color=GREY)
    ax.set_ylabel("Geodetic latitude (deg)", color=GREY)
    ax.tick_params(colors=GREY)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#cccccc")
    ax.set_title(
        f"{SATELLITE.name} ground track, 24 h from TLE epoch {record.epoch:%Y-%m-%d %H:%M} UTC\n"
        f"SGP4 -> TEME -> ITRS -> lat/lon   |   inclination {record.inclination_deg:.1f} deg, "
        f"mean altitude {record.altitude_km:.0f} km",
        fontsize=11, loc="left",
    )
    # Legend below the plot, where it cannot cover the track.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "phase0_ground_track.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
