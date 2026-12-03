# Tests

Run the fast suite (everything except training convergence, a few seconds):

```bash
python -m pytest -m "not slow"
```

Run everything, including the end-to-end learning tests (~4 min):

```bash
python -m pytest
```

Coverage:

```bash
pip install pytest-cov
python -m pytest -m "not slow" --cov=sim --cov=rl --cov=ui --cov-report=term-missing
```

## Layout

| File                   | Covers                                              |
| ---------------------- | --------------------------------------------------- |
| `test_antenna.py`      | geometry: boresight, pointing error, pan/move limits |
| `test_link_budget.py`  | Friis FSPL, gain model, off-lobe gradient            |
| `test_environment.py`  | state spaces, sensing modes, action sets, TX drift   |
| `test_training.py`     | convergence (search/track x error/encoder), Q I/O — `slow` |
| `test_pattern.py`      | CSV parsing, interpolation, plane cuts, gain wiring  |
| `test_rendering.py`    | 3D scene + polar PNG smoke tests                     |
| `test_export.py`       | history logging, step-log cap, run export, provenance |
| `test_qtable_config.py`| Q-table config signatures, terminal updates, seeding, action labels |
| `test_validation.py`   | settings validators used by the GUI                  |

Shared fixtures live in `conftest.py`: `env`, `env_factory`,
`trainer_factory`, `synthetic_pattern`, and `sample_pattern` (loads
`tests/data/sample_pattern.csv`, skips if absent).

## Adding tests

- Pure-logic test of a sim module -> add to the matching `test_*.py`,
  use the fixtures rather than rebuilding antennas/envs by hand.
- New training scenario -> add to `test_training.py` and mark it
  `@pytest.mark.slow`.
- Drop new pattern CSVs into `tests/data/` and add a fixture in
  `conftest.py` mirroring `sample_pattern`.

`ui/app.py` is intentionally untested by the headless suite (it needs a
live Flet page); it is integration-tested by running the app.
