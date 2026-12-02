# DragNet

**Physics + ML hybrid: a calibrated neural correction to the standard orbit propagator (SGP4), driven by space weather, to be validated against precise GPS orbits.**

Public orbit predictions for low-Earth-orbit satellites come from TLEs propagated with SGP4. Their along-track error grows by kilometres over days, mostly because atmospheric drag follows space weather (solar flux F10.7, geomagnetic Kp/Ap) that SGP4 cannot see. DragNet keeps SGP4 and adds a small neural network that predicts SGP4's along-track error **and its uncertainty** from space-weather inputs. Accurate orbit uncertainty is what collision avoidance depends on.

The full brief is in [`D_orbit_drag_PROJECT.md`](D_orbit_drag_PROJECT.md).

## Status (2026-12-01)

| Part | State |
|---|---|
| Space weather (CelesTrak F10.7 / Ap / Kp) | Real data, working |
| TLE parsing, SGP4 propagation, latest-TLE fetch | Real data, working |
| Precise orbits (ESA Swarm, GFZ GRACE-FO SP3) | Real data, working, no login needed |
| Frames (TEME → GCRS/ITRS) and RTN projection | Tested against Vallado's reference case; SGP4 vs real Swarm A orbit = 0.59 km at epoch |
| Historical TLEs (Space-Track) | **Blocked: needs a free account.** Fetcher written, not live-tested |
| Real error dataset | Builder works end to end, but only 1 row exists until TLE history is available |
| Baselines, heteroscedastic MLP, calibration, evaluation | Working, **on a synthetic dataset** |
| Level 2: PyTorch integrator (two-body + J2 + drag, RK4) | Working, tested (energy, J2 precession) |
| Level 2: learned density correction | Working in a **twin experiment** (simulated truth). Not fitted to real orbits: needs a better gravity model first |
| Demo app | Working, shows the synthetic results |

> **Everything the models have produced so far is from SYNTHETIC orbit errors** (real space-weather record, simulated errors). Those numbers show that the pipeline runs and how the method behaves. They are not real-world results. See `data/processed/DATA_CARD_synthetic.md` after generating the data.

## Setup

The virtual environment lives outside OneDrive so OneDrive does not sync the packages.

```powershell
python -m venv $env:USERPROFILE\.venvs\dragnet
& $env:USERPROFILE\.venvs\dragnet\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest            # 150 tests; add -m "not network" to run offline
```

## Run it

```powershell
# Phase 0 and 1: real data
python scripts\phase0_ground_track.py     # figures\phase0_ground_track.png
python scripts\phase1_sanity_check.py     # figures\phase1_rtn_error.png (SGP4 vs precise orbit, RTN)

# Modelling pipeline (about 1 minute on a laptop CPU), currently synthetic
python -m dragnet.synthetic               # data\processed\errors_synthetic.parquet + data card
python -m dragnet.train                   # heteroscedastic MLP, Gaussian NLL
python -m dragnet.calibrate               # coverage + conformal adjustment (validation block only)
python -m dragnet.evaluate                # tables + figures\synthetic_signature.png
python -m dragnet.export_app_data         # app\data\dragnet_data.js
```

Then open `app\index.html` in a browser (double-click; no server or build step).

```powershell
# Level 2 twin experiment (about 2 minutes): learn a density correction through the RK4 integrator
python -m dragnet.neural_drag             # figures\level2_twin_experiment.png
```

**New to the code?** Open [`STUDY_GUIDE.html`](STUDY_GUIDE.html) in a browser. It explains every concept and walks through the key code line by line.

Once real data exists: `python -m dragnet.build_dataset`, then pass `--data data\processed\errors_real.parquet` to train / calibrate / evaluate / export.

## Next step for Daniel

1. Create a Space-Track account: <https://www.space-track.org/auth/createAccount>
2. Set `SPACETRACK_USER` and `SPACETRACK_PASS` as environment variables (never commit them).
3. Fetch TLE history for the four satellites, then run `dragnet.build_dataset` year by year.

## Layout

```
src/dragnet/
  schema.py          shared contract: satellites, horizons, dataset columns, sign convention
  spaceweather.py    F10.7 / Ap / Kp loading and window summaries
  tle.py             TLE parsing, SGP4 propagation, CelesTrak + Space-Track fetchers
  precise_orbits.py  SP3 parsing, GPS/UTC time handling, Lagrange interpolation, downloaders
  frames.py          TEME -> GCRS / ITRS, RTN projection
  build_dataset.py   the real error dataset (brief section 4.1)
  synthetic.py       synthetic stand-in dataset with the same columns
  splits.py          time-based split with purging + held-out satellite
  baselines.py       SGP4 alone, mean correction, gradient-boosted trees
  model.py, train.py heteroscedastic MLP with Gaussian NLL
  calibrate.py       coverage, conformal adjustment, out-of-range flag
  evaluate.py        tables and figures
  export_app_data.py data for the demo app
  propagator.py      Level 2: two-body + J2 + drag RK4 integrator in PyTorch
  neural_drag.py     Level 2: learned density correction, twin experiment
scripts/             phase 0 and phase 1 runnable checks
tests/               pytest suite
app/                 interactive demo (plain HTML/CSS/JS)
```

See [`DECISIONS.md`](DECISIONS.md) for the choices made so far and [`LEARNING.md`](LEARNING.md) for per-phase notes and interview questions.
