# DragNet — instructions for Claude Code

**Read `D_orbit_drag_PROJECT.md` first.** It is the project brief: the physics, the method, the phases, and the working rules in its section 0 (teach while you build, small steps, Daniel decides, verify don't assume, honesty over accuracy, tests, commit per phase, small compute). Those rules apply to every session.

## Environment

- Python lives in a virtual environment **outside OneDrive** (so OneDrive does not sync gigabytes of packages):
  `C:\Users\danie\.venvs\dragnet\Scripts\python.exe`
- The package is installed in editable mode, so `python -m dragnet.<module>` and `import dragnet` work from anywhere.
- Run tests with `python -m pytest` (add `-m "not network"` to skip tests that need internet).
- `data/` and `models/` are gitignored; everything in them can be re-downloaded or rebuilt.

## Current state

- See `README.md` for what exists and how to run it, `DECISIONS.md` for choices made so far, and `LEARNING.md` for the per-phase notes.
- The modelling pipeline currently runs on a **synthetic** error dataset (real space weather, simulated orbit errors). Every output is labelled as such. Do not describe those numbers as real-world results.
- The real dataset is blocked on historical TLEs, which need a Space-Track account (`SPACETRACK_USER` / `SPACETRACK_PASS` environment variables).

## Conventions

- `src/dragnet/schema.py` is the shared contract: satellites, horizons, dataset columns, and the sign convention (`error = SGP4 − truth`, in RTN at the true position).
- Never split rows randomly; use `dragnet.splits`. Never tune on the test period.
- Always report the plain-SGP4 baseline next to any model result.
