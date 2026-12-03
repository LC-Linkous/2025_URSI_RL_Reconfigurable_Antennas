##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_validation.py'
#   Settings validators used by the GUI before applying changes.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import pytest

from sim.validation import validate_node, validate_rl, validate_experiment


def node(**kw):
    v = dict(x=18, y=22, z=8, pan=0, tilt=0, hpbw=15, pan_min=-180,
             pan_max=180, tilt_min=-45, tilt_max=45, lin_x=0, lin_y=0,
             lin_z=0, rf=-30)
    v.update(kw)
    return {k: float(x) for k, x in v.items()}


def rl(**kw):
    v = dict(alpha=0.3, gamma=0.9, epsilon=0.3, epsilon_decay=0.995,
             step_deg=5, lin_step=1.0, freq_ghz=5.8, max_steps=250,
             episodes=400, render_every=4, delay_s=0.03)
    v.update(kw)
    return v


def test_defaults_are_valid(tx):
    assert validate_node(node(), tx) == []
    assert validate_rl(rl()) == []
    assert validate_experiment(dict(drift_period=30, drift_deg=6)) == []


@pytest.mark.parametrize("bad", [
    dict(hpbw=0), dict(hpbw=200),
    dict(pan_min=10, pan_max=-10), dict(pan_min=-200),
    dict(tilt_min=-100), dict(tilt_min=20, tilt_max=10),
    dict(pan=90, pan_min=-45, pan_max=45),
    dict(tilt=60),
    dict(lin_x=-1),
    dict(x=float("nan")),
])
def test_bad_node_settings(bad, tx):
    assert validate_node(node(**bad), tx)


def test_nodes_cannot_overlap(tx):
    # TX home is (0, 0, 5)
    assert validate_node(node(x=0, y=0, z=5), tx)
    # far enough apart at home, but travel lets them meet
    assert validate_node(node(x=0, y=3, z=5, lin_y=3), tx)
    assert validate_node(node(x=0, y=3, z=5, lin_y=1), tx) == []


@pytest.mark.parametrize("bad", [
    dict(alpha=0), dict(alpha=1.5), dict(gamma=1.0), dict(epsilon=-0.1),
    dict(epsilon_decay=0), dict(step_deg=0), dict(step_deg=120),
    dict(lin_step=0), dict(freq_ghz=0), dict(max_steps=0),
    dict(episodes=0),
])
def test_bad_rl_settings(bad):
    assert validate_rl(rl(**bad))


@pytest.mark.parametrize("bad", [
    dict(drift_period=-1, drift_deg=6),
    dict(drift_period=30, drift_deg=-1),
    dict(drift_period=30, drift_deg=100),
])
def test_bad_experiment_settings(bad):
    assert validate_experiment(bad)
