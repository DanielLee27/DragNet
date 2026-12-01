"""Phase 1 sanity check: is SGP4 vs precise orbit km-level, and along-track?

This is the test that catches frame and time-scale bugs. We take the latest
TLE of a satellite, propagate it with SGP4, and compare with the precise
(GPS-derived) orbit in a common frame, as RTN components:

    error = SGP4 position - true position

What a CORRECT pipeline looks like:
  * near the TLE epoch the error is around a kilometre or less;
  * away from the epoch the ALONG-TRACK error grows fast (drag), while
    radial and cross-track stay small (km-level or below).
What a BUG looks like:
  * hundreds to thousands of km (wrong frame: the Earth turns 460 m/s at the
    equator, so forgetting its rotation is wrong by Earth-radius amounts);
  * a constant ~137 km along-track offset (GPS time read as UTC: 18 s * 7.6 km/s).

Precise orbits are published with a delay, so most of the comparison lies
BEFORE the TLE epoch (SGP4 run backwards in time). That is fine for a frame
check. It is not the forecasting experiment (that needs historical TLEs).

Truth data used (all open, no login):
  Swarm A     ESA "medium accuracy orbit" MODA_SC_1B, operational (to ~4 days
              before now) plus FAST chain (to a few hours before now).
  GRACE-FO 1  GFZ rapid science orbit (to ~3 days before now).

Run:  python scripts/phase1_sanity_check.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dragnet import FIGURES_DIR, tle
from dragnet import precise_orbits as po
from dragnet.build_dataset import sgp4_minus_truth_rtn
from dragnet.schema import SATELLITES

DAYS_BACK = 7  # how far before the TLE epoch to compare
STEP_SECONDS = 60  # spacing of the comparison points
TABLE_OFFSETS_H = [-168, -120, -72, -48, -24, -12, -6, 0, 6, 12, 24]

# Colours: one fixed colour per component, same in every panel.
COLOURS = {"radial": "#257de0", "along-track": "#f47230", "cross-track": "#00b894"}
GREY = "#666666"


def get_truth(sat_key: str, start: pd.Timestamp, end: pd.Timestamp) -> po.PreciseOrbit:
    """Download (or reuse) the truth orbit files for [start, end] and load them."""
    if sat_key.startswith("swarm"):
        medium = po.download_orbits(sat_key, start, end, product="medium")
        # The FAST product fills the last few days the operational one lacks.
        fast_from = max([po.filename_time_range(p.name)[1] for p in medium], default=start)
        po.download_orbits(sat_key, fast_from, end, product="fast")
    else:
        po.download_orbits(sat_key, start, end)
    files = po.cached_orbit_files(sat_key, start, end)
    print(f"  truth files: {len(files)}  ({files[0].name} ... {files[-1].name})")
    return po.load_orbit(files, sample_every_s=10)


def compare(sat_key: str) -> dict:
    """Run the comparison for one satellite; return times offsets and RTN errors."""
    satellite = SATELLITES[sat_key]
    record = tle.fetch_latest_tle(satellite.norad_id)
    print(f"\n=== {satellite.name} (NORAD {satellite.norad_id}) ===")
    print(f"  TLE epoch {record.epoch} UTC, mean altitude {record.altitude_km:.0f} km")

    start = record.epoch - pd.Timedelta(days=DAYS_BACK)
    end = record.epoch + pd.Timedelta(days=1)
    orbit = get_truth(sat_key, start, end)
    print(f"  truth: sat id {orbit.sat_id}, frame {orbit.frame}, time system {orbit.time_system}, "
          f"{len(orbit)} epochs, {orbit.time_utc[0]} .. {orbit.time_utc[-1]} UTC")

    # Comparison times: a regular grid that contains the TLE epoch itself.
    n_before = DAYS_BACK * 86400 // STEP_SECONDS
    n_after = 86400 // STEP_SECONDS
    offsets_s = np.arange(-n_before, n_after + 1) * STEP_SECONDS
    times = record.epoch + pd.to_timedelta(offsets_s, unit="s")

    rtn = sgp4_minus_truth_rtn(record, orbit, times)
    have_truth = ~np.isnan(rtn).any(axis=1)
    offsets_h = offsets_s[have_truth] / 3600.0
    rtn = rtn[have_truth]
    print(f"  compared at {len(rtn)} times, {offsets_h[0]:+.1f} h .. {offsets_h[-1]:+.1f} h from the epoch")

    # Table at selected offsets (nearest comparison point within 2 minutes).
    print("  offset from epoch    radial    along-track   cross-track   |error|   [km]")
    for target_h in TABLE_OFFSETS_H:
        nearest = int(np.argmin(np.abs(offsets_h - target_h)))
        if abs(offsets_h[nearest] - target_h) > 2.0 / 60.0:
            print(f"    {target_h:+6.0f} h           (no truth data at this time)")
            continue
        r, t, n = rtn[nearest]
        print(f"    {target_h:+6.0f} h        {r:+9.3f}   {t:+11.3f}   {n:+11.3f}   {np.linalg.norm(rtn[nearest]):9.3f}")

    # Summary numbers.
    near = np.abs(offsets_h) <= 1.5  # about one orbit either side of the epoch
    summary = {
        "name": satellite.name, "epoch": record.epoch, "offsets_h": offsets_h, "rtn": rtn,
        "near_count": int(near.sum()),
    }
    if near.any():
        rms_near = np.sqrt(np.mean(rtn[near] ** 2, axis=0))
        print(f"  RMS within +-1.5 h of the epoch ({near.sum()} points): "
              f"R {rms_near[0]:.3f}  T {rms_near[1]:.3f}  N {rms_near[2]:.3f} km")
    else:
        print("  no truth within +-1.5 h of the epoch (truth is published with a delay)")
    max_abs = np.max(np.abs(rtn), axis=0)
    print(f"  max |error| over the whole span: R {max_abs[0]:.3f}  T {max_abs[1]:.3f}  N {max_abs[2]:.3f} km")
    return summary


def check_medium_against_precise() -> None:
    """How good is the 'medium accuracy' truth we use for recent dates?

    For one older day both the medium orbit and the cm-level precise science
    orbit exist. Their difference tells us the error of the medium product.
    """
    day_start, day_end = "2026-10-07 02:00", "2026-10-07 22:00"
    precise = po.load_orbit(po.download_orbits("swarm_a", day_start, day_end, product="precise"))
    medium_files = po.download_orbits("swarm_a", day_start, day_end, product="medium")
    medium = po.load_orbit(medium_files, sample_every_s=10)

    times = pd.date_range(day_start, day_end, freq="97s")
    p_precise, _ = po.interpolate(precise, times)
    p_medium, _ = po.interpolate(medium, times)
    difference_m = np.linalg.norm(p_medium - p_precise, axis=1) * 1000.0
    print("\n=== Truth quality check: Swarm A medium orbit vs precise science orbit, 2026-10-07 ===")
    print(f"  {np.sum(~np.isnan(difference_m))} points: median {np.nanmedian(difference_m):.3f} m, "
          f"max {np.nanmax(difference_m):.3f} m")


def plot(results: list[dict]) -> None:
    """One row per satellite: full span on the left, zoom near the epoch on the right."""
    fig, axes = plt.subplots(len(results), 2, figsize=(12, 3.6 * len(results)), squeeze=False,
                             gridspec_kw={"width_ratios": [2, 1]})
    for row, result in enumerate(results):
        offsets_h, rtn = result["offsets_h"], result["rtn"]
        # Zoom window: the 12 hours around the comparison point nearest the epoch
        # (if truth stops days before the epoch, the zoom shows its last hours).
        nearest_h = offsets_h[np.argmin(np.abs(offsets_h))]
        zoom = np.abs(offsets_h - nearest_h) <= 12.0
        everything = np.ones(len(offsets_h), dtype=bool)
        panels = [(axes[row, 0], everything, offsets_h / 24.0, "Days from TLE epoch (negative = SGP4 run backwards)"),
                  (axes[row, 1], zoom, offsets_h, "Hours from TLE epoch")]
        for ax, mask, x, x_label in panels:
            for column, label in enumerate(COLOURS):
                ax.plot(x[mask], rtn[mask, column], color=COLOURS[label], linewidth=1.4, label=label)
            if x[mask].min() <= 0.0 <= x[mask].max():
                ax.axvline(0.0, color=GREY, linewidth=0.8, linestyle=":")  # the TLE epoch
            ax.axhline(0.0, color="#cccccc", linewidth=0.8)
            ax.set_xlabel(x_label, color=GREY)
            ax.set_ylabel("SGP4 - truth (km)", color=GREY)
            ax.tick_params(colors=GREY)
            ax.grid(True, color="#ececec", linewidth=0.8)
            for spine in ax.spines.values():
                spine.set_color("#cccccc")
        axes[row, 0].set_title(
            f"{result['name']}: SGP4 minus precise orbit, TLE epoch {result['epoch']:%Y-%m-%d %H:%M} UTC",
            loc="left", fontsize=11)
        axes[row, 1].set_title("Zoom: truth data nearest the epoch", loc="left", fontsize=11)

    # One shared legend above the panels, where it cannot cover any data.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "phase1_rtn_error.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved {out_path}")


def main() -> None:
    results = [compare("swarm_a"), compare("grace_fo_1")]
    check_medium_against_precise()
    plot(results)


if __name__ == "__main__":
    main()
