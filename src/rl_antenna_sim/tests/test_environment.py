##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_environment.py'
#   Environment state spaces, sensing modes (error vs encoder),
#   action sets, the required-angle solver, and TX drift bounding.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\


def test_required_angles_zero_error(env_factory):
    env = env_factory(seed=3)
    env.reset()
    env.rx.pan, env.rx.tilt = env.rx_ctl._required_angles()
    assert env.rx_ctl.error() < 1e-6


def test_error_and_encoder_share_shape(env_factory):
    e_err = env_factory(sensing="error")
    e_enc = env_factory(sensing="encoder")
    assert e_err.rx_ctl.state_shape == e_enc.rx_ctl.state_shape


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
