# Project D — DragNet: Learning the Missing Drag Physics in Satellite Orbit Prediction

> **How to use this file:** Put it in the root of a new repo as `CLAUDE.md` (or keep the name and tell Claude Code "read D_orbit_drag_PROJECT.md first").
> It is written for two readers: **Daniel** (the builder, strong in ODEs/dynamics, still learning to code) and **Claude Code** (the assistant).

---

## 0. Instructions for Claude Code (read first)

You are helping Daniel build a portfolio project he must be able to **explain line by line in a job interview**. Follow these rules:

1. **Teach while you build.** Before each new file or function, explain in 2–4 sentences what it does and why. After each phase, write a short entry in `LEARNING.md`: what was built, key concepts, and 3 questions Daniel should be able to answer.
2. **Small steps.** One function or module at a time. Run it, show the output, then move on.
3. **Daniel decides.** At every design choice, present 2–3 options with trade-offs and let him choose. Record the decision in `DECISIONS.md`.
4. **Verify, don't assume.** Satellite IDs, file formats (SP3, TLE), data URLs and library APIs (`sgp4`, `skyfield`, `astropy`) must be checked, not recalled. **Coordinate frames are the #1 source of silent bugs.** Test every frame conversion against a known case.
5. **Honesty over accuracy.** Never tune on the test period. Always report the plain-SGP4 baseline next to any result.
6. **Tests.** `pytest` tests for frame conversions, the RTN projection, TLE parsing, and the time-based split (no test-period data in training).
7. **Commit at the end of each phase.**
8. Keep compute small (laptop CPU / free Colab).

---

## 1. The problem in one paragraph

There are thousands of active satellites in **low Earth orbit (LEO)**, and the public prediction of where each one will be comes from **TLEs** (Two-Line Element sets) propagated with the **SGP4** model. SGP4 is fast and standard, but its errors grow quickly, by kilometres over days. The biggest error source in LEO is **atmospheric drag**. Drag depends on air density at ~300–600 km altitude, and that density swings a lot with **space weather**: solar extreme-UV output (tracked by the **F10.7 solar flux index**, measured in Penticton, BC) and **geomagnetic storms** (tracked by the **Kp/Ap indices**). SGP4 models drag crudely: a single fitted drag term (B*) and a static atmosphere. When a storm hits, the atmosphere heats and expands, drag jumps, and predictions go badly wrong. In February 2022, a geomagnetic storm caused SpaceX to lose dozens of newly launched Starlink satellites to increased drag.

**This project:** keep the physics (SGP4 or a simple numerical propagator) and add a **neural network that learns the missing drag physics** from space-weather inputs. It predicts the correction **and its uncertainty**, especially the **along-track error**, which drag dominates. Then test honestly whether it helps at 1–7 day horizons, during quiet periods and during storms.

### Research question
> Can a neural correction driven by space weather reduce SGP4's along-track prediction error at 1–7 day horizons for LEO satellites, with calibrated uncertainty, and does it hold up during geomagnetic storms it never saw in training?

### Signature figure
x-axis: prediction horizon (0–7 days). y-axis: along-track position error (km, median and 90th percentile). Curves: **SGP4 alone** vs **SGP4 + DragNet**, shown separately for **quiet** periods and **storm** periods (shaded). A second panel shows the predicted 1σ/2σ uncertainty band coverage.

---

## 2. Physics background (Daniel: you should be able to explain all of this)

### 2.1 Orbit basics
- Two-body motion: `r̈ = −μ r / |r|³`. Perturbations add: Earth's oblateness (**J2**), atmospheric drag, solar radiation pressure, and third bodies (small in LEO).
- **Drag acceleration:** `a_drag = −½ · ρ(r, t) · (C_D A / m) · |v_rel| · v_rel`
  - `ρ`: atmospheric density (kg/m³), the uncertain part
  - `C_D A / m`: ballistic coefficient (satellite-specific)
  - `v_rel`: velocity relative to the co-rotating atmosphere
- Drag removes energy, so the orbit decays and the satellite **speeds up and runs ahead of or behind its predicted position along its track**. Small density errors integrate into **along-track errors that grow roughly quadratically in time**. That's why along-track error dominates.

### 2.2 SGP4 and TLEs
- A TLE is a set of **mean elements** fitted by the US Space Force to tracking data, plus a drag term **B\***. SGP4 is the analytic propagator designed to go with TLEs. Using TLE elements with any other propagator is wrong without conversion.
- SGP4 outputs positions in the **TEME** frame (True Equator, Mean Equinox). Conversions: TEME → GCRS/ITRS via `skyfield` or `astropy`.
- TLEs are themselves fits with roughly **~1 km-level error near epoch** (order-of-magnitude, varies by object). **That's why we must NOT use later TLEs as ground truth** (it would be circular: SGP4 fits checked against SGP4 fits).

### 2.3 RTN frame
Express errors in the satellite's local frame:
- **R** (radial): along the position vector
- **T** (along-track/transverse): roughly along velocity
- **N** (cross-track/normal): along angular momentum `r × v`

Drag mainly shows up in **T**.

### 2.4 Space weather drivers
- **F10.7** (daily, solar flux units) and its **81-day centered average**: heating from solar EUV
- **Ap / Kp** (3-hourly geomagnetic activity): storm heating at high latitudes
- Empirical atmosphere models such as **NRLMSISE-00** and **JB2008** take these as inputs. They are still imperfect, which is the gap the network learns.

---

## 3. Data

| What | Source | Notes |
|---|---|---|
| **Precise orbits (ground truth)** | **ESA Swarm** (A, B, C) precise science orbits; **GRACE-FO** precise orbits | cm-level GPS-based orbits, usually distributed as **SP3** files in an Earth-fixed frame (ITRF). Verify the current download portals and formats; ESA's Swarm data access may need a free registration. |
| **TLE history** for the same satellites | **Space-Track.org** (free account; respect the rate limits and terms) or CelesTrak | Look up the NORAD catalog IDs for Swarm A/B/C and GRACE-FO. **Do not guess IDs.** |
| **Space weather** | CelesTrak space-weather file (F10.7, F10.7 81-day avg, Ap, Kp), and/or NOAA SWPC, GFZ Potsdam (Kp) | One table, indexed by date/time |
| SGP4 | Python `sgp4` package | Official implementation port |
| Frames/time | `skyfield` and/or `astropy` | TEME ↔ ITRS conversions, UTC/TT handling |
| (Phase 5) density model | `pymsis` (NRLMSIS) or similar | Verify the package and API |

**Why Swarm/GRACE-FO:** they fly low (~450–500 km) where drag matters, have years of public precise orbits, and Swarm covers the 2015 and May 2024 storm periods. Verify date coverage before relying on it.

---

## 4. Method

### 4.1 Build the error dataset (the core data product)
For each satellite and each TLE epoch `t0`:
1. Propagate the TLE with SGP4 to times `t0 + Δ`, for Δ in {0, 6 h, 12 h, 1 d, 2 d, 3 d, 5 d, 7 d}.
2. Interpolate the **precise orbit** at the same times (SP3 → position; interpolate carefully, e.g., Lagrange/Hermite over neighbors).
3. Convert both to the **same frame and time scale** (test this!).
4. Compute the error vector and project it onto **RTN** at the true position.
5. Store a row with the TLE features (mean motion, eccentricity, inclination, B*, epoch age), the horizon Δ, space-weather summaries over [t0, t0+Δ] (mean/max Ap, mean F10.7, F10.7 81-day avg, storm flag), and the RTN errors.

### 4.2 Two modelling levels

**Level 1 — residual model (MVP, the main deliverable).**
A small network (MLP or gradient-boosted trees as a strong baseline) predicts the along-track (and radial/cross-track) error **mean and variance** at horizon Δ from the features above. Corrected prediction = SGP4 position − predicted error. Loss: **Gaussian negative log-likelihood** (heteroscedastic), so uncertainty grows with horizon and storm activity.

**Level 2 — physics-inside: a neural drag correction in a numerical propagator (stretch goal, the "wow" part).**
Write a simple PyTorch orbit integrator (two-body + J2 + drag with an empirical density ρ_model). Multiply the density by a **learned correction factor** `ρ = ρ_model · exp(f_NN(altitude, local solar time, latitude, F10.7, Ap, ...))`. Train `f_NN` by **differentiating through the ODE solver** (`torchdiffeq` or hand-written RK4) to match precise orbits. This is a **universal differential equation / neural ODE**: learning unmodeled physics inside the dynamics. It's the skill that connects to Daniel's SINDy and dynamical-systems background.

Do Level 1 fully first. Level 2 only if time allows, on one satellite and short arcs.

### 4.3 Baselines (always report)
1. Plain SGP4 (zero correction)
2. A simple correction: mean error per horizon from the training set (no space weather)
3. Gradient-boosted trees on the same features (strong tabular baseline)

The network must beat 1 and 2 to matter, and should be compared honestly to 3.

### 4.4 Splits (leakage control)
- **Split by time**: e.g., train on early years, validate on a middle block, test on a later block that **contains storms** (pick exact years after checking data coverage).
- **Also hold out one satellite** (e.g., train on Swarm A/C, test on Swarm B or GRACE-FO) to test generalization to a new object.
- Consecutive TLEs overlap in time and share space-weather windows, so **never random-split rows.**

### 4.5 Storms (be honest about statistics)
Strong storms (Kp ≥ 7) are rare, only a handful per decade. Report the **number of storm samples**. Treat storm results as **case studies with error bars**, not a statistically settled claim. Abstention is useful here: flag predictions as low-confidence when the space-weather inputs fall outside the training range.

### 4.6 Calibration
Coverage plots of predicted intervals (does the 1σ band contain the truth ~68% of the time?), by horizon and quiet vs storm. Use conformal adjustment on the validation block if needed.

---

## 5. Repository layout

```
dragnet/
  CLAUDE.md, LEARNING.md, DECISIONS.md, README.md
  requirements.txt
  data/                      # gitignored: raw SP3, TLEs, space weather
  src/dragnet/
    tle.py                   # fetch/parse TLE history
    precise_orbits.py        # download/parse/interpolate SP3
    frames.py                # TEME/ITRS/GCRS conversions + RTN projection
    spaceweather.py          # load + summarize F10.7, Ap, Kp over windows
    build_dataset.py         # §4.1 error dataset
    baselines.py             # SGP4-only, mean-correction, gradient boosting
    model.py                 # heteroscedastic MLP
    train.py, calibrate.py, evaluate.py
    propagator.py            # Level 2: PyTorch two-body + J2 + drag integrator
    neural_drag.py           # Level 2: learned density correction
  tests/
  notebooks/
  app/                       # Streamlit/Gradio demo
```

---

## 6. Phases

### Phase 0 — Setup and first propagation (≈3–4 h)
- Install `sgp4 skyfield astropy numpy pandas torch matplotlib pytest`.
- Get one recent TLE for Swarm A (look up the NORAD ID), propagate 1 day with SGP4, and plot the ground track.
- Create Space-Track and ESA data accounts (**do this early; approvals can take time**).
- **Done when:** a ground-track plot exists, and accounts work.
- **Daniel can explain:** What is a TLE? Why SGP4 and not a generic integrator for TLEs? What is TEME?

### Phase 1 — Ground truth + frames (≈10–14 h; the hardest plumbing)
- Download a few weeks of Swarm A precise orbits (SP3), parse them, and interpolate.
- `frames.py`: convert precise positions and SGP4 positions to a common frame. **Test:** SGP4 at TLE epoch vs precise orbit should differ by roughly the km level, not thousands of km. Tens of km or more means a frame/time bug.
- RTN projection with unit tests.
- **Done when:** RTN error vs horizon is plotted for one satellite over a few weeks.
- **Daniel can explain:** Why does the along-track error grow fastest? What are UTC, TT and GPS time, and why do they matter?

### Phase 2 — Error dataset at scale + space weather (≈8–10 h)
- Extend to all chosen satellites and years. Join the space weather.
- Exploratory plots: along-track error at 3 days vs mean Ap and vs F10.7. **This plot is the motivation slide.** If there's no relationship, stop and rethink.
- **Done when:** a clean dataset file exists with a data card describing rows, coverage and storm counts.

### Phase 3 — Baselines + Level-1 neural correction (≈10–12 h)
- Time-based and held-out-satellite splits (with tests).
- Baselines (§4.3), then the heteroscedastic MLP with Gaussian NLL.
- **Done when:** a table and figure of error vs horizon exist for all models on **validation**.
- **Daniel can explain:** Why Gaussian NLL? Why does gradient boosting make a strong baseline for tabular data? What leakage did we prevent and how?

### Phase 4 — Calibration, storms, final test (≈6–8 h)
- Coverage plots; conformal adjustment; out-of-range flags.
- Run once on the **test** block. Make the signature figure with quiet vs storm panels and storm sample counts.

### Phase 5 (stretch) — Level 2 neural drag inside the integrator (≈15–25 h)
- `propagator.py`: two-body + J2 + drag RK4 in PyTorch. **Test:** without drag it conserves energy (approximately), and J2 nodal precession matches the analytic rate.
- Add an empirical density (NRLMSIS via `pymsis`, or an exponential model to start), then the learned correction `exp(f_NN)`. Train on short arcs by backprop through the integrator.
- Compare the learned density correction against storm timing. Does it "discover" storm heating?
- **Daniel can explain:** What is a neural ODE / universal differential equation? How do gradients flow through an ODE solver? How does this relate to SINDy (learning dynamics from data)?

### Phase 6 — Showcase (≈6–8 h)
- **README** framing: *"Physics + ML hybrid: a calibrated neural correction to the standard orbit propagator, driven by space weather, validated against precise GPS orbits."* Mention the space-situational-awareness relevance: collision avoidance relies on accurate orbit uncertainty.
- **Demo app:** choose a satellite and a date range → plot SGP4 vs SGP4+DragNet vs truth (along-track error over 7 days) with uncertainty bands and the space-weather timeline underneath. Include the May 2024 storm as a featured case if the data covers it.
- Optional write-up explaining the storm case study.

**Estimated total: ~45–60 h for Phases 0–4 + 6; Level 2 adds ~15–25 h (unsourced estimates).**

---

## 7. Testing plan (summary)

| Test | What it proves |
|---|---|
| Frame conversion + RTN unit tests | No silent geometry bugs |
| SGP4 vs precise at epoch ≈ km-level | Pipeline sanity |
| Time-split + held-out satellite | Real generalization, no leakage |
| vs SGP4 / mean-correction / gradient boosting | The network adds real value |
| Error vs horizon, quiet vs storm | Headline result |
| Coverage plots + conformal | Uncertainty is honest |
| Storm sample counts reported | Statistical honesty |
| (Level 2) energy conservation, J2 precession | Integrator correctness |

---

## 8. Pitfalls to avoid
- **Circular ground truth:** never use later TLEs as truth. Use precise orbits.
- **Frames and time scales:** TEME vs ITRS vs GCRS, UTC vs TT vs GPS time. Test with known cases.
- **Interpolation errors** in SP3 near file boundaries.
- **Random splits:** leakage through overlapping windows.
- **Overclaiming storms:** too few events for strong statistical claims.
- **Maneuvers:** satellites occasionally fire thrusters, which creates huge "errors" that aren't drag. Detect them (sudden jumps) and exclude them, documenting how.
- **Space-Track terms of use and rate limits:** cache downloads; don't hammer the API.

## 9. Out of scope (for now)
- Full conjunction / collision probability computation (mention it as a future extension).
- Operational forecasting of space weather itself (we use observed indices; forecasting them is a different problem).
- Thousands of satellites: start with 3–5 satellites that have precise orbits.

## 10. Extensions
- Propagate the calibrated uncertainty into collision probability for real conjunction events (ESA Kelvins CDM dataset as a benchmark).
- Use forecast F10.7/Ap instead of observed values (true prediction setting).
- Apply the Level-2 model to satellites without precise orbits, as a TLE-only correction service.
