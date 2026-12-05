##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/conftest.py'
#   Shared pytest fixtures: environments, trainers, and radiation
#   patterns (both a tiny synthetic grid and the real sample CSV under
#   tests/data/). New test modules import these instead of rebuilding
#   the world each time.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import os
import sys

import pytest

# make the package importable when pytest is run from anywhere
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.antenna import Antenna
from sim.environment import AlignmentEnv
from sim.pattern import RadiationPattern
from rl.trainer import Trainer

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
SAMPLE_PATTERN_CSV = os.path.join(DATA_DIR, "sample_pattern.csv")


# ---------------- antenna / environment factories ----------------

def make_tx(**kw):
    defaults = dict(name="TX", position=(0, 0, 5), hpbw=15,
                    tilt_limits=(-45, 45), tx_power_dbm=10, color="tab:blue")
    defaults.update(kw)
    return Antenna(**defaults)


def make_rx(**kw):
    defaults = dict(name="RX", position=(18, 22, 8), hpbw=15,
                    tilt_limits=(-45, 45), sensitivity_dbm=-30,
                    color="tab:orange")
    defaults.update(kw)
    return Antenna(**defaults)


def make_env(seed=1, sensing="error", scenario="search",
             tx_points_at_rx=True, rx_lin=(0, 0, 0), **kw):
    tx = make_tx()
    rx = make_rx(linear_limits=rx_lin)
    return AlignmentEnv(tx, rx, step_deg=5, sensing=sensing,
                        scenario=scenario, tx_points_at_rx=tx_points_at_rx,
                        tx_misaim_deg=6, drift_period=30, drift_deg=6,
                        seed=seed, **kw)


# ---------------- fixtures ----------------

@pytest.fixture
def tx():
    return make_tx()


@pytest.fixture
def rx():
    return make_rx()


@pytest.fixture
def env():
    """A default search/error environment, already reset."""
    e = make_env()
    e.reset()
    return e


@pytest.fixture
def env_factory():
    """Returns the make_env callable so a test can build custom envs."""
    return make_env


@pytest.fixture
def trainer_factory():
    """Build a Trainer for a given env with sensible test defaults."""
    def _make(environment, episodes=0, **kw):
        defaults = dict(max_steps=200, epsilon=0.4, epsilon_decay=0.997,
                        seed=1)
        defaults.update(kw)
        tr = Trainer(environment, **defaults)
        if episodes:
            tr.run(episodes)
        return tr
    return _make


@pytest.fixture
def synthetic_pattern_csv(tmp_path):
    """A tiny, clean phi/theta/gain grid written to a temp file. Cheap
    and deterministic — use for parser/interpolation logic tests."""
    path = tmp_path / "synthetic_pattern.csv"
    with open(path, "w") as f:
        f.write("Phi[deg],Theta[deg],dB(GainTotal)\n")
        for p in range(-180, 181, 10):
            for t in range(0, 181, 10):
                g = 20.0 - 0.01 * t * t          # peak at theta=0
                f.write(f"{p},{t},{g:.4f}\n")
    return str(path)


@pytest.fixture
def synthetic_pattern(synthetic_pattern_csv):
    return RadiationPattern.from_csv(synthetic_pattern_csv)


@pytest.fixture
def sample_pattern():
    """The real sample pattern from tests/data/. Skips cleanly if the
    file isn't present so the rest of the suite still runs."""
    if not os.path.exists(SAMPLE_PATTERN_CSV):
        pytest.skip("tests/data/sample_pattern.csv not present")
    return RadiationPattern.from_csv(SAMPLE_PATTERN_CSV)


@pytest.fixture
def sample_pattern_csv():
    """Path to the real sample pattern CSV under tests/data/."""
    return SAMPLE_PATTERN_CSV
