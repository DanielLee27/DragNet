# Learning log

One entry per phase: what was built, the key concepts, and questions Daniel should be able to answer. Short answers are given so you can check yourself; try answering before reading them.

---

## Phase 0 — Setup and first propagation (2026-12-01)

**Built:** the environment, `schema.py`, `spaceweather.py`, `tle.py`, and `scripts/phase0_ground_track.py`, which fetches the latest Swarm A TLE, propagates one day with SGP4 and plots the ground track.

**Key concepts**
- A TLE holds *mean* orbital elements plus a drag term B*, fitted to tracking data. They only mean something when fed to SGP4.
- SGP4 outputs position in TEME, a quasi-inertial frame. To get latitude and longitude you rotate into the Earth-fixed frame.
- Space weather: Kp is stored ×10 in the CelesTrak file, and the file contains predicted future rows that must be dropped.

**Questions**
1. *What is a TLE, and why SGP4 rather than a generic integrator?* The elements are averaged in the specific way SGP4's theory defines; another propagator would read them as something they are not.
2. *What is TEME?* True Equator, Mean Equinox: the inertial-like frame SGP4 works in. It differs from GCRS by precession/nutation, and from Earth-fixed by Earth's rotation.
3. *Why are there both 3-hourly and daily space-weather values?* Geomagnetic storms rise and fall within hours (Kp/Ap are 3-hourly); solar flux F10.7 is measured once a day.

---

## Phase 1 — Ground truth and frames (2026-12-01)

**Built:** `precise_orbits.py` (SP3 parser, interpolation, ESA Swarm and GFZ GRACE-FO downloaders), `frames.py` (TEME → GCRS / ITRS, RTN projection), `scripts/phase1_sanity_check.py`, and `build_dataset.py`.

**Result on real data:** SGP4 vs the GPS-derived Swarm A orbit differs by 0.59 km at the TLE epoch (radial 0.09, along-track 0.57, cross-track 0.11). Over 7 days of backward propagation the along-track error reaches about 6 km while radial and cross-track stay near 1 km or less. That pattern is the signature of correct frames. Backward propagation re-enters the span the TLE was fitted to, so this is a frame check and not a forecast error.

**Key concepts**
- SP3 positions are Earth-fixed (ITRF) and time-tagged in GPS time, which is 18 s ahead of UTC. At 7.6 km/s, mixing them up fakes a 137 km error.
- RTN must be built from *inertial* velocity. Earth-fixed velocity differs by ω × r, which tilts the orbit normal by about 4°.
- Along-track error grows fastest because drag changes the orbital period, and a period error accumulates every orbit.

**Questions**
1. *Why can't you subtract an SGP4 position from an SP3 position directly?* Different frames: TEME is inertial-like, ITRF rotates with Earth. The rotation needs UT1 and polar motion.
2. *What are UTC, TT and GPS time, and why do they matter?* UTC has leap seconds, GPS time does not (fixed offset from TAI), TT is the uniform scale used for dynamics. An 18 s mistake is 137 km along-track.
3. *Why is 10-point Lagrange interpolation safe here, and when is it not?* On a 10–30 s grid the orbit is very smooth (sub-millimetre error). It fails across gaps and beyond the data, so those return NaN.
4. *Why not use later TLEs as truth?* TLEs are SGP4 fits; comparing SGP4 against them is circular.

---

## Phases 2–4 — Dataset, baselines, network, calibration (2026-12-01, SYNTHETIC data only)

**Built:** `synthetic.py`, `splits.py`, `baselines.py`, `model.py`, `train.py`, `calibrate.py`, `evaluate.py`, `export_app_data.py`. These phases are **not done**: they run end to end, but on simulated orbit errors. They must be repeated on real data.

**What the synthetic run showed (not real-world results)**
- In the 2022 validation year (similar conditions to training), DragNet beats SGP4, the mean correction and the trees.
- On the 2023–2024 test block, DragNet lowers the *median* error at 3–7 days (7 days: 7.5 → 5.0 km) but is **worse than plain SGP4 in RMSE and 90th percentile at 1–3 days**, and gradient-boosted trees win RMSE at every horizon from 2 days.
- Uncertainty is calibrated on validation but over-confident on test at long horizons (1σ coverage 46 % at 7 days instead of 68 %).
- Cause: 2023–2024 is solar maximum. Solar flux is above anything in the 2014–2021 training years for 68 % of test rows. On the rows inside the training range DragNet is the best model at every horizon. The out-of-range flag correctly marks where it cannot be trusted.
- A second cause: features are averages over the forecast window, so *when* a storm happens inside the window is invisible.

**Key concepts**
- Gaussian negative log-likelihood trains a mean and a variance together.
- Time-based splits with purging prevent leakage through shared space-weather windows.
- Conformal calibration only holds if new data looks like the calibration data.

**Questions**
1. *Why Gaussian NLL instead of mean squared error?* The (y − μ)²/σ² term rewards a larger σ where errors are large, and the log σ² term penalises large σ everywhere, so the network learns a per-row uncertainty. MSE is the special case of constant σ.
2. *Why is a random row split wrong here, and what does purging do?* Neighbouring epochs and all satellites share the same space-weather windows, so random rows leak near-duplicates. Purging drops rows whose windows cross a split boundary.
3. *Why does gradient boosting make a strong tabular baseline?* It handles mixed scales, thresholds and interactions without tuning, and it does not extrapolate wildly outside the training range, which is exactly where the network failed.
4. *Conformal calibration gave 68 % on validation and 46 % on test. Why?* Its guarantee assumes test data resembles validation data. The solar maximum breaks that assumption.
5. *Why does the network not see altitude or inclination?* With three training satellites those columns identify the satellite, so the network memorises per-satellite quirks instead of physics.

---

## Phase 5 — Level 2, neural drag inside the integrator (2026-12-01, twin experiment only)

**Built:** `propagator.py` (two-body + J2 + drag, RK4, in PyTorch) and `neural_drag.py` (density = simple model x exp(network), trained by backpropagating through the integrator). Also `tests/test_build_dataset.py`, a closed-loop test of the real dataset builder.

**Results**
- Integrator checks: a circular orbit closes to under 10 cm; energy is conserved to 1e-9 over a day without drag; the node drifts at the analytic J2 rate within 1 %.
- Twin experiment (simulated truth, 0.1 m noise, 24 arcs of 190 minutes): the true density factor ranged 0.79 to 2.80 and the learned factor matched within 5.5 % after 100 iterations. Position misfit fell from 6.7 m to 0.54 m, still above the 0.17 m noise floor, so it had not fully converged.
- **Not done:** fitting real precise orbits. That needs a far better gravity model than J2.

**Key concepts**
- A universal differential equation keeps the known physics and learns only the uncertain term.
- Gradients reach the network because every RK4 step is recorded arithmetic that the chain rule can be run back through.

**Questions**
1. *What is a neural ODE / universal differential equation?* An ODE whose right-hand side is (neural ODE) or contains (UDE) a neural network, trained by matching trajectories.
2. *How do gradients flow through an ODE solver?* The solver is a long chain of differentiable operations; backpropagation applies the chain rule through every step.
3. *How does this relate to SINDy?* Both learn dynamics from data. SINDy finds sparse coefficients for a chosen library of terms and gives a readable equation; a UDE puts a flexible function where the form is unknown.
4. *Why exp(f_NN) rather than 1 + f_NN?* Density must stay positive, and f = 0 gives exactly the baseline.
5. *Why can't this be fitted to real orbits yet?* Unmodelled gravity is 100 to 1000 times larger than drag and would be absorbed into the "density".

**Full explanations of everything above:** `STUDY_GUIDE.html`.

---

## Phase 6 — Demo app (first version, 2026-12-01)

**Built:** `app/` in plain HTML, CSS and JavaScript with hand-drawn SVG charts: the error-by-horizon figure, the calibration figure, and a forecast explorer with a Kp timeline. It marks the data as synthetic throughout.
