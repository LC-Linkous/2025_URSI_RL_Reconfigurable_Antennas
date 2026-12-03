##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_environment.py'
#   Environment state spaces, sensing modes (error vs encoder),
#   action sets, the required-angle solver, and TX drift bounding.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\


import numpy as np
import pytest


def test_required_angles_zero_error(env_factory):
    env = env_factory(seed=3)
    env.reset()
    env.rx.pan, env.rx.tilt = env.rx_ctl._required_angles()
    assert env.rx_ctl.error() < 1e-6


def test_state_bins_follow_limits(env_factory):
    # defaults: 5 deg step, full-circle pan, tilt limits -45..45
    e_err = env_factory(sensing="error")
    e_enc = env_factory(sensing="encoder")
    # pan is periodic in both: 360/5 bins, no duplicate +/-180 bin
    assert e_err.rx_ctl.state_shape[0] == 72
    assert e_enc.rx_ctl.state_shape[0] == 72
    # encoder tilt spans the limits; error tilt spans limits +/- 90
    assert e_enc.rx_ctl.state_shape[1] == 19          # -45..45
    assert e_err.rx_ctl.state_shape[1] == 55          # -135..135


def test_limited_pan_uses_limit_range(env_factory):
    e = env_factory(sensing="encoder")
    e.rx.pan_limits = (-60.0, 60.0)
    assert e.rx_ctl.state_shape[0] == 25
    e.rx.pan = -60.0
    assert e.rx_ctl.state()[0] == 0
    e.rx.pan = 60.0
    assert e.rx_ctl.state()[0] == 24


def test_full_circle_pan_wraps_bins(env_factory):
    e = env_factory(sensing="encoder")
    e.reset()
    e.rx.pan = 180.0
    a = e.rx_ctl.state()[0]
    e.rx.pan = -180.0
    assert e.rx_ctl.state()[0] == a


def test_encoder_signal_adds_margin_bin(env_factory):
    e = env_factory(sensing="encoder_signal")
    assert e.rx_ctl.state_shape == (72, 19, 1, 5)
    e.reset()
    e.rx.pan, e.rx.tilt = e.rx_ctl._required_angles()
    assert e.link_up()
    assert e.rx_ctl.state()[3] == 4               # margin >= 0
    e.rx.pan += 180.0
    e.rx.pan = ((e.rx.pan + 180) % 360) - 180
    assert e.rx_ctl.state()[3] == 0               # far below sensitivity


def test_encoder_signal_pose_part_ignores_target(env_factory):
    e = env_factory(sensing="encoder_signal")
    e.reset()
    s1 = e.rx_ctl.state()[:3]
    e.tx.position[0] += 5
    assert e.rx_ctl.state()[:3] == s1


def test_unknown_sensing_rejected(env_factory):
    with pytest.raises(ValueError):
        env_factory().set_sensing("telepathy")


def test_limits_are_part_of_signature(env_factory):
    e = env_factory(sensing="encoder")
    sig = e.config_signature()
    e.rx.tilt_limits = (-30.0, 60.0)      # same span, shifted bins
    assert e.config_signature() != sig


def test_encoder_state_does_not_leak_target(env_factory):
    # moving the TX must NOT change the encoder state (no target info)
    e = env_factory(sensing="encoder")
    e.reset()
    s1 = e.rx_ctl.state()
    e.tx.position[0] += 5
    s2 = e.rx_ctl.state()
    assert s1 == s2


def test_error_state_tracks_target(env_factory):
    # the error state SHOULD change when the target moves
    e = env_factory(sensing="error")
    e.reset()
    s1 = e.rx_ctl.state()
    e.tx.position[0] += 5
    e.rx_ctl.target_pos = e.tx.position
    s2 = e.rx_ctl.state()
    assert s1 != s2


def test_movement_adds_actions_and_dist_bins(env_factory):
    env = env_factory(rx_lin=(0, 0, 6))
    assert env.rx_ctl.n_actions == 7      # 5 + 2 z-move
    assert env.rx_ctl.n_dist_bins > 1


def test_track_drift_is_bounded(env_factory):
    env = env_factory(seed=2, scenario="track")
    env.reset()
    ideal = env._ideal_tx_pan()
    for _ in range(2000):
        env.step(4)  # RX holds
    offset = abs(((env.tx.pan - ideal) + 180) % 360 - 180)
    assert offset <= 2.0 * env.drift_deg + 1e-6


def test_link_feasible_ignores_current_tx_tilt(env_factory):
    # feasibility is about the best-aligned link, so a TX that happens
    # to be tilted away right now must not make it look infeasible
    env = env_factory()
    env.reset()
    assert env.link_feasible()
    env.tx.tilt = 40.0
    assert env.link_feasible()


def test_best_aligned_power_restores_state(env_factory):
    env = env_factory(rx_lin=(0, 0, 4))
    env.reset()
    env.rx.position[2] += 2.0
    before = (env.tx.pan, env.tx.tilt, env.rx.pan, env.rx.tilt,
              env.tx.position.copy(), env.rx.position.copy())
    env.best_aligned_power_dbm()
    after = (env.tx.pan, env.tx.tilt, env.rx.pan, env.rx.tilt,
             env.tx.position.copy(), env.rx.position.copy())
    assert before[:4] == after[:4]
    assert all((b == a).all() for b, a in zip(before[4:], after[4:]))


def test_beam_drift_never_moves_rx_target(env_factory):
    env = env_factory(seed=2, scenario="track", drift_mode="beam")
    env.reset()
    want = env.rx_ctl._required_angles()
    for _ in range(300):
        env.step(4)
    assert np.allclose(env.rx_ctl._required_angles(), want)


def test_position_drift_moves_rx_target(env_factory):
    env = env_factory(seed=2, scenario="track", drift_mode="position")
    env.reset()
    want = np.array(env.rx_ctl._required_angles())
    moved = False
    for _ in range(300):
        env.step(4)
        moved |= not np.allclose(env.rx_ctl._required_angles(), want)
    assert moved


def test_position_drift_keeps_range_and_tx_aim(env_factory):
    env = env_factory(seed=4, scenario="track", drift_mode="position")
    env.reset()
    r0 = np.linalg.norm(env.tx.position - env.rx.base_position)
    for _ in range(600):
        env.step(4)
        r = np.linalg.norm(env.tx.position - env.rx.base_position)
        assert r == pytest.approx(r0)
        # TX keeps aiming at the RX: zero TX pointing error
        assert env.tx.pointing_error_to(env.rx.position) < 1e-4


def test_position_drift_is_bounded(env_factory):
    env = env_factory(seed=5, scenario="track", drift_mode="position")
    env.reset()
    for _ in range(3000):
        env.step(4)
        assert abs(env._drift_offset[0]) <= 2 * env.drift_deg + 1e-9
        assert abs(env._drift_offset[1]) <= env.drift_deg + 1e-9


def test_reset_returns_tx_home(env_factory):
    env = env_factory(seed=6, scenario="track", drift_mode="position")
    env.reset()
    for _ in range(200):
        env.step(4)
    env.reset()
    assert np.allclose(env.tx.position, env.tx.base_position)


def test_drift_mode_is_part_of_signature(env_factory):
    env = env_factory(scenario="track", drift_mode="beam")
    sig = env.config_signature()
    env.drift_mode = "position"
    assert env.config_signature() != sig
    # irrelevant outside track
    env.scenario = "search"
    a = env.config_signature()
    env.drift_mode = "beam"
    assert env.config_signature() == a
