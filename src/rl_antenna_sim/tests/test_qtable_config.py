##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_qtable_config.py'
#   Q-table bookkeeping: config signatures (a table is only reused when
#   its states/actions mean the same thing), terminal-aware updates,
#   seeding, and action labels.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import os

import numpy as np
import pytest

from rl.q_agent import QAgent


# ---------------- config signature / matches ----------------

def test_sensing_change_invalidates_table(env_factory, trainer_factory):
    env = env_factory(sensing="error")
    tr = trainer_factory(env)
    assert tr.matches(env)
    env.set_sensing("encoder")
    assert not tr.matches(env)


def test_same_shape_different_meaning_invalidates(env_factory,
                                                  trainer_factory):
    # shifting the tilt limits keeps the bin count but moves what each
    # encoder bin means
    env = env_factory(sensing="encoder")
    tr = trainer_factory(env)
    env.rx.tilt_limits = (-30.0, 60.0)
    assert tr.rx_agent.Q.shape == (env.rx_ctl.state_shape
                                   + (env.rx_ctl.n_actions,))
    assert not tr.matches(env)


def test_scenario_change_invalidates_table(env_factory, trainer_factory):
    env = env_factory(scenario="search")
    tr = trainer_factory(env)
    env.scenario = "track"
    assert not tr.matches(env)


def test_unrelated_change_keeps_table(env_factory, trainer_factory):
    env = env_factory()
    tr = trainer_factory(env)
    env.drift_deg = 12.0            # doesn't change what states mean
    env.rx.sensitivity_dbm = -40.0
    assert tr.matches(env)


def test_load_rejects_sensing_mismatch(env_factory, trainer_factory,
                                       tmp_path):
    tr = trainer_factory(env_factory(sensing="error"), episodes=3)
    path = str(tmp_path / "q.npz")
    tr.save(path)
    tr2 = trainer_factory(env_factory(sensing="encoder"))
    with pytest.raises(ValueError, match="sensing"):
        tr2.load(path)


def test_load_accepts_legacy_file_without_signature(env, trainer_factory,
                                                    tmp_path):
    tr = trainer_factory(env, episodes=3)
    path = str(tmp_path / "legacy.npz")
    np.savez_compressed(path, rx_Q=tr.rx_agent.Q, episode=tr.episode,
                        rx_eps=tr.rx_agent.epsilon)
    tr2 = trainer_factory(env)
    tr2.load(path)
    assert np.allclose(tr2.rx_agent.Q, tr.rx_agent.Q)


# ---------------- terminal-aware update ----------------

def test_terminal_update_does_not_bootstrap():
    ag = QAgent((2,), 1, alpha=1.0, gamma=0.9, epsilon=0.0)
    ag.Q[1, 0] = 100.0              # big value in the next state
    ag.update((0,), 0, 1.0, (1,), done=True)
    assert ag.Q[0, 0] == pytest.approx(1.0)


def test_nonterminal_update_bootstraps():
    ag = QAgent((2,), 1, alpha=1.0, gamma=0.9, epsilon=0.0)
    ag.Q[1, 0] = 100.0
    ag.update((0,), 0, 1.0, (1,))
    assert ag.Q[0, 0] == pytest.approx(91.0)


# ---------------- seeding ----------------

def test_trainer_always_has_a_seed(env, trainer_factory):
    tr = trainer_factory(env, seed=None)
    assert isinstance(tr.seed, int)


def test_same_seed_same_run(env_factory, trainer_factory):
    def run(seed):
        env = env_factory(seed=99)          # env seed is overridden
        tr = trainer_factory(env, seed=seed, episodes=5)
        return [r["steps"] for r in tr.episode_log], tr.rx_agent.Q.copy()
    steps_a, q_a = run(7)
    steps_b, q_b = run(7)
    assert steps_a == steps_b
    assert np.array_equal(q_a, q_b)


# ---------------- action labels ----------------

def test_action_names_use_real_axis(env_factory, trainer_factory):
    env = env_factory(rx_lin=(0, 0, 3))     # only z unlocked
    tr = trainer_factory(env)
    names = [tr._action_name(a) for a in range(env.rx_ctl.n_actions)]
    assert names == ["pan-", "pan+", "tilt-", "tilt+", "hold",
                     "move_z-", "move_z+"]


# ---------------- stop requests ----------------

def test_stop_before_run_is_honored(env, trainer_factory):
    # a stop that lands just before the run starts (e.g. the window
    # closing) must end the run, not be silently discarded
    tr = trainer_factory(env)
    tr.stop()
    assert tr.run(50) is True
    assert tr.episode == 0
    assert tr.stop_flag is False          # consumed
    assert tr.run(3) is False             # next run is unaffected
    assert tr.episode == 3


def test_stop_during_run(env, trainer_factory):
    tr = trainer_factory(env)
    assert tr.run(50, on_episode=lambda ep, s, ok: ep == 2 and tr.stop()
                  ) is True
    assert tr.episode == 2 and tr.was_stopped


def test_clear_stop_drops_stale_request(env, trainer_factory):
    tr = trainer_factory(env)
    tr.stop()
    tr.clear_stop()
    assert tr.run(2) is False and tr.episode == 2


def test_load_message_names_each_difference(env_factory, trainer_factory,
                                            tmp_path):
    tr = trainer_factory(env_factory(sensing="error"), episodes=2)
    path = str(tmp_path / "q.npz")
    tr.save(path)
    env2 = env_factory(sensing="encoder")
    env2.rx.tilt_limits = (-30.0, 60.0)
    with pytest.raises(ValueError) as e:
        trainer_factory(env2).load(path)
    msg = str(e.value)
    assert "sensing was 'error', now 'encoder'" in msg
    assert "tilt_limits was [-45.0, 45.0], now [-30.0, 60.0]" in msg
