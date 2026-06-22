##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_sim.py'
#   Headless checks: geometry, link budget, both experiment scenarios
#   (search / track) under both sensing modes (error / encoder),
#   movement, and Q-table save/load.
#   Run with:  python -m pytest tests/ -q   (or: python tests/test_sim.py)
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.antenna import Antenna
from sim.environment import AlignmentEnv
from sim.link_budget import LinkBudget, peak_gain_dbi, gain_at
from rl.trainer import Trainer


def make_env(seed=1, sensing="error", scenario="search",
             tx_points_at_rx=True, rx_lin=(0, 0, 0)):
    tx = Antenna("TX", (0, 0, 5), hpbw=15, tilt_limits=(-45, 45),
                 tx_power_dbm=10)
    rx = Antenna("RX", (18, 22, 8), hpbw=15, tilt_limits=(-45, 45),
                 sensitivity_dbm=-30, linear_limits=rx_lin)
    return AlignmentEnv(tx, rx, step_deg=5, sensing=sensing, scenario=scenario,
                        tx_points_at_rx=tx_points_at_rx, tx_misaim_deg=6,
                        drift_period=30, drift_deg=6, seed=seed)


def _greedy_success_rate(tr, n=40, seed_episodes=None):
    demo = []
    tr.run(n, greedy=True, on_episode=lambda e, s, ok: demo.append(ok))
    return sum(demo) / len(demo)


# ---- geometry ----

def test_boresight_convention():
    a = Antenna("t", (0, 0, 5))
    assert np.allclose(a.boresight(), [0, 1, 0])
    a.pan, a.tilt = 90, 0
    assert np.allclose(a.boresight(), [-1, 0, 0], atol=1e-9)
    a.pan, a.tilt = 0, 90
    assert np.allclose(a.boresight(), [0, 0, 1], atol=1e-9)


def test_pointing_error():
    a = Antenna("t", (0, 0, 5))
    assert abs(a.pointing_error_to((0, 10, 5))) < 1e-9
    assert abs(a.pointing_error_to((10, 0, 5)) - 90) < 1e-9


def test_pan_wraps_when_full_circle():
    a = Antenna("t", (0, 0, 0), pan=175, pan_limits=(-180, 180))
    a.rotate(d_pan=10)
    assert abs(a.pan - (-175)) < 1e-9


def test_pan_clamps_when_limited():
    a = Antenna("t", (0, 0, 0), pan=85, pan_limits=(-90, 90))
    a.rotate(d_pan=10)
    assert a.pan == 90


def test_move_respects_linear_limits():
    a = Antenna("t", (0, 0, 5), linear_limits=(0, 0, 3))
    a.move(dz=10)
    assert a.position[2] == 8
    a.move(dx=5)
    assert a.position[0] == 0  # x axis locked


# ---- link budget ----

def test_link_budget_numbers():
    lb = LinkBudget(5.8)
    assert abs(peak_gain_dbi(15) - 22.63) < 0.1
    assert abs(gain_at(15, 7.5) - (peak_gain_dbi(15) - 3.0)) < 1e-6
    assert abs(lb.fspl_db(30) - 77.2) < 0.3


def test_gain_has_gradient_off_lobe():
    # the gentle off-lobe taper must keep decreasing (no flat plateau),
    # which is what makes blind/encoder search learnable
    g60 = gain_at(15, 60)
    g120 = gain_at(15, 120)
    assert g120 < g60


def test_aligned_link_is_up():
    env = make_env()
    env.reset()
    # point RX exactly at TX
    env.rx.pan, env.rx.tilt = env.rx_ctl._required_angles()
    assert env.link_up()
    assert env.status()["margin_db"] > 0


def test_required_angles_zero_error():
    env = make_env(seed=3)
    env.reset()
    env.rx.pan, env.rx.tilt = env.rx_ctl._required_angles()
    assert env.rx_ctl.error() < 1e-6


# ---- state spaces ----

def test_state_shapes_match_sensing():
    e_err = make_env(sensing="error")
    e_enc = make_env(sensing="encoder")
    # both are (pan, tilt, dist) shaped here (no movement -> dist=1)
    assert e_err.rx_ctl.state_shape == e_enc.rx_ctl.state_shape
    # encoder state must NOT depend on target position (no leak):
    # moving the TX leaves the encoder state unchanged for a fixed RX pose
    e_enc.reset()
    s1 = e_enc.rx_ctl.state()
    e_enc.tx.position[0] += 5
    s2 = e_enc.rx_ctl.state()
    assert s1 == s2
    # error state SHOULD change when the target moves
    e_err.reset()
    s1 = e_err.rx_ctl.state()
    e_err.tx.position[0] += 5
    e_err.rx_ctl.target_pos = e_err.tx.position
    s2 = e_err.rx_ctl.state()
    assert s1 != s2


def test_movement_adds_actions_and_dist_bins():
    env = make_env(rx_lin=(0, 0, 6))
    assert env.rx_ctl.n_actions == 7      # 5 + 2 z-move
    assert env.rx_ctl.n_dist_bins > 1


# ---- convergence: search ----

def test_search_error_converges():
    env = make_env(seed=1, sensing="error", scenario="search")
    tr = Trainer(env, max_steps=200, epsilon=0.4, epsilon_decay=0.997, seed=1)
    tr.run(300)
    assert _greedy_success_rate(tr) >= 0.9


def test_search_encoder_converges():
    env = make_env(seed=1, sensing="encoder", scenario="search")
    tr = Trainer(env, max_steps=200, epsilon=0.4, epsilon_decay=0.997, seed=1)
    tr.run(1500)
    assert _greedy_success_rate(tr) >= 0.85


def test_search_misaimed_tx_still_solvable():
    env = make_env(seed=1, sensing="error", scenario="search",
                   tx_points_at_rx=False)
    tr = Trainer(env, max_steps=200, epsilon=0.4, epsilon_decay=0.997, seed=1)
    tr.run(400)
    assert _greedy_success_rate(tr) >= 0.9


# ---- convergence: track ----

def test_track_error_holds_link():
    env = make_env(seed=1, sensing="error", scenario="track")
    tr = Trainer(env, max_steps=150, epsilon=0.4, epsilon_decay=0.997, seed=1)
    tr.run(800)
    assert _greedy_success_rate(tr) >= 0.8


def test_track_encoder_holds_link():
    env = make_env(seed=1, sensing="encoder", scenario="track")
    tr = Trainer(env, max_steps=150, epsilon=0.4, epsilon_decay=0.997, seed=1)
    tr.run(2500)
    assert _greedy_success_rate(tr) >= 0.8


def test_track_drift_is_bounded():
    # the TX must stay within a recoverable cone of its ideal aim so the
    # link is always re-attainable
    env = make_env(seed=2, scenario="track")
    env.reset()
    ideal = env._ideal_tx_pan()
    for _ in range(2000):
        env.step(4)  # RX holds
    offset = abs(((env.tx.pan - ideal) + 180) % 360 - 180)
    assert offset <= 2.0 * env.drift_deg + 1e-6


# ---- persistence ----

def test_q_save_load_roundtrip():
    env = make_env(seed=1)
    tr = Trainer(env, seed=1)
    tr.run(20)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "q.npz")
        tr.save(path)
        tr2 = Trainer(env, seed=2)
        tr2.load(path)
        assert np.allclose(tr.rx_agent.Q, tr2.rx_agent.Q)
        assert tr2.episode == tr.episode


def test_load_rejects_shape_mismatch():
    env = make_env(seed=1)
    tr = Trainer(env, seed=1)
    tr.run(10)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "q.npz")
        tr.save(path)
        # a finer step size changes the Q-table shape
        env2 = make_env(seed=1)
        env2.set_step_deg(2)
        tr2 = Trainer(env2, seed=1)
        try:
            tr2.load(path)
            assert False, "expected a shape-mismatch ValueError"
        except ValueError:
            pass


# ---- rendering ----

def test_renderer_produces_png():
    from ui.plot3d import SceneRenderer
    import base64
    env = make_env(seed=1, rx_lin=(0, 0, 6))
    env.reset()
    b64 = SceneRenderer(env).render_base64(episode=1, step=1, epsilon=0.3)
    png = base64.b64decode(b64)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


# ---- radiation pattern ----

def _sample_pattern_csv(tmpdir):
    """Write a small synthetic phi/theta/gain grid (a clean cone-ish
    lobe) so pattern tests don't depend on an external file."""
    import os
    path = os.path.join(tmpdir, "pat.csv")
    phi = range(-180, 181, 10)
    theta = range(0, 181, 10)
    with open(path, "w") as f:
        f.write("Phi[deg],Theta[deg],dB(GainTotal)\n")
        for p in phi:
            for t in theta:
                # peak at theta=0, falling with theta; mild phi ripple
                g = 20.0 - 0.01 * t * t
                f.write(f"{p},{t},{g:.4f}\n")
    return path


def test_pattern_parses_and_interpolates():
    from sim.pattern import RadiationPattern
    with tempfile.TemporaryDirectory() as d:
        pat = RadiationPattern.from_csv(_sample_pattern_csv(d))
        assert abs(pat.gain_at_offsets(0, 0) - pat.peak_gain_dbi) < 1e-6
        # interpolation between samples is between neighbor values
        g = pat.gain_at_offsets(0, 5)
        assert pat.gain_at_offsets(0, 10) < g < pat.gain_at_offsets(0, 0)


def test_pattern_drives_antenna_gain():
    from sim.pattern import RadiationPattern
    from sim.link_budget import antenna_gain
    with tempfile.TemporaryDirectory() as d:
        pat = RadiationPattern.from_csv(_sample_pattern_csv(d))
        a = Antenna("t", (0, 0, 5), hpbw=15)
        # without pattern: analytic cone
        g_cone = antenna_gain(a, 0.0)
        a.set_pattern(pat)
        # with pattern: peak gain from the data, and hpbw updated
        assert abs(antenna_gain(a, 0.0) - pat.peak_gain_dbi) < 1e-6
        assert a.effective_hpbw == pat.hpbw
        a.set_pattern(None)  # revert
        assert a.pattern is None
        assert abs(antenna_gain(a, 0.0) - g_cone) < 1e-6


def test_auto_calibrate_makes_link_feasible():
    from sim.pattern import RadiationPattern
    with tempfile.TemporaryDirectory() as d:
        env = make_env()
        env.rx.set_pattern(RadiationPattern.from_csv(_sample_pattern_csv(d)))
        env.auto_calibrate_sensitivity(margin_db=6.0)
        assert env.link_feasible()


def test_polar_render_produces_png():
    from sim.pattern import RadiationPattern
    from ui.polar import (render_pattern_base64,
                          render_cone_placeholder_base64)
    import base64
    with tempfile.TemporaryDirectory() as d:
        pat = RadiationPattern.from_csv(_sample_pattern_csv(d))
        for b64 in (render_pattern_base64(pat, "RX"),
                    render_cone_placeholder_base64("TX", 15)):
            assert base64.b64decode(b64)[:8] == b"\x89PNG\r\n\x1a\n"


def test_full_planes_span_360_and_close():
    from sim.pattern import RadiationPattern
    with tempfile.TemporaryDirectory() as d:
        pat = RadiationPattern.from_csv(_sample_pattern_csv(d))
        for ang, gain in (pat.elevation_plane(), pat.azimuth_plane()):
            # spans a full turn and the loop is closed (first==last point)
            assert ang.max() - ang.min() >= 359.0
            assert abs((ang[0] % 360) - (ang[-1] % 360)) < 1e-6
            assert abs(gain[0] - gain[-1]) < 1e-6


def test_elevation_plane_mirrors_half_sphere():
    # theta only spans 0..180; the full vertical plane must come from
    # stitching the peak-phi and opposite-phi half-planes, so the result
    # has roughly twice the theta sample count (minus shared poles)
    from sim.pattern import RadiationPattern
    with tempfile.TemporaryDirectory() as d:
        pat = RadiationPattern.from_csv(_sample_pattern_csv(d))
        ang, _ = pat.elevation_plane()
        assert len(ang) >= 2 * len(pat.theta) - 1


# ---- logging / export ----

def test_trainer_records_history():
    env = make_env(seed=1)
    tr = Trainer(env, max_steps=200, seed=1)
    tr.run(30)
    assert len(tr.episode_log) == 30
    assert len(tr.step_log) > 0
    # episode rows have the expected columns
    row = tr.episode_log[0]
    for col in ("episode", "success", "steps", "final_pr_dbm", "epsilon"):
        assert col in row
    # step rows too
    srow = tr.step_log[0]
    for col in ("episode", "step", "action", "rx_pan", "pr_dbm", "reward"):
        assert col in srow


def test_step_log_is_capped():
    env = make_env(seed=1)
    tr = Trainer(env, max_steps=50, seed=1)
    tr.MAX_STEP_EPISODES = 10
    tr.run(40)
    # only the most recent 10 episodes of steps retained
    eps_in_steps = {r["episode"] for r in tr.step_log}
    assert len(eps_in_steps) <= 10
    assert max(eps_in_steps) == 40


def test_export_writes_all_artifacts():
    import os
    from rl.export import export_run
    from ui.plot3d import SceneRenderer

    class _RL:
        def values(self):
            return dict(alpha=0.3, gamma=0.9, epsilon=0.4, epsilon_decay=0.997,
                        step_deg=5, lin_step=1.0, freq_ghz=5.8, max_steps=200,
                        episodes=30, render_every=4, delay_s=0.0, greedy=False)

    class _Exp:
        def values(self):
            return dict(scenario="search", sensing="error",
                        tx_points_at_rx=True, drift_period=30, drift_deg=6.0)

    class _App:
        pass

    env = make_env(seed=1)
    app = _App()
    app.env = env
    app.trainer = Trainer(env, max_steps=200, seed=1)
    app.trainer.run(30)
    app.renderer = SceneRenderer(env)
    app.tab_rl = _RL()
    app.tab_exp = _Exp()

    with tempfile.TemporaryDirectory() as d:
        folder = export_run(app, base_dir=d)
        files = set(os.listdir(folder))
        assert files == {"run_config.json", "episodes.csv", "steps.csv",
                         "learning_curve.png", "final_scene.png"}
        # episodes.csv has a header + 30 rows
        with open(os.path.join(folder, "episodes.csv")) as f:
            assert len(f.read().splitlines()) == 31
        # config json is valid and carries provenance
        import json
        cfg = json.load(open(os.path.join(folder, "run_config.json")))
        assert cfg["experiment"]["scenario"] == "search"
        assert cfg["nodes"]["RX"]["sensitivity_dbm"] == -30


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")
