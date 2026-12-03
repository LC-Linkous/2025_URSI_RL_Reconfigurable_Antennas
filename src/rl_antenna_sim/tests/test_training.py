##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_training.py'
#   End-to-end learning: both scenarios (search/track) under both
#   sensing modes (error/encoder) converge, plus Q-table persistence.
#   These run real training loops, so they are marked 'slow'.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import tempfile
import os

import numpy as np
import pytest


def _greedy_rate(tr, n=40):
    demo = []
    tr.run(n, greedy=True, on_episode=lambda e, s, ok: demo.append(ok))
    return sum(demo) / len(demo)


@pytest.mark.slow
def test_search_error_converges(env_factory, trainer_factory):
    tr = trainer_factory(env_factory(sensing="error", scenario="search"),
                         episodes=300)
    assert _greedy_rate(tr) >= 0.9


@pytest.mark.slow
def test_search_encoder_converges(env_factory, trainer_factory):
    tr = trainer_factory(env_factory(sensing="encoder", scenario="search"),
                         episodes=1500)
    assert _greedy_rate(tr) >= 0.85


@pytest.mark.slow
def test_search_encoder_signal_converges(env_factory, trainer_factory):
    tr = trainer_factory(env_factory(sensing="encoder_signal",
                                     scenario="search"), episodes=1500)
    assert _greedy_rate(tr) >= 0.85


@pytest.mark.slow
def test_search_misaimed_tx_still_solvable(env_factory, trainer_factory):
    tr = trainer_factory(env_factory(sensing="error", scenario="search",
                                     tx_points_at_rx=False), episodes=400)
    assert _greedy_rate(tr) >= 0.9


@pytest.mark.slow
def test_track_error_holds_link(env_factory, trainer_factory):
    tr = trainer_factory(env_factory(sensing="error", scenario="track"),
                         episodes=800, max_steps=150)
    assert _greedy_rate(tr) >= 0.8


@pytest.mark.slow
def test_track_position_drift_error_follows(env_factory, trainer_factory):
    # the TX actually moves, so the RX has to re-point to keep the link
    tr = trainer_factory(env_factory(sensing="error", scenario="track",
                                     drift_mode="position"),
                         episodes=800, max_steps=150)
    assert _greedy_rate(tr) >= 0.8


@pytest.mark.slow
def test_track_encoder_holds_link(env_factory, trainer_factory):
    tr = trainer_factory(env_factory(sensing="encoder", scenario="track"),
                         episodes=2500, max_steps=150)
    assert _greedy_rate(tr) >= 0.8


def test_q_save_load_roundtrip(env, trainer_factory):
    tr = trainer_factory(env, episodes=20)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "q.npz")
        tr.save(path)
        tr2 = trainer_factory(env)
        tr2.load(path)
        assert np.allclose(tr.rx_agent.Q, tr2.rx_agent.Q)
        assert tr2.episode == tr.episode


def test_load_rejects_shape_mismatch(env_factory, trainer_factory):
    env = env_factory()
    tr = trainer_factory(env, episodes=10)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "q.npz")
        tr.save(path)
        env2 = env_factory()
        env2.set_step_deg(2)            # changes the Q-table shape
        tr2 = trainer_factory(env2)
        with pytest.raises(ValueError):
            tr2.load(path)
