##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_settings.py'
#   The adjustable TX aim offset and calibration margin, and the fixed
#   design constants recorded in run exports.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import json
import os
from unittest.mock import MagicMock

import numpy as np
import pytest

from sim.validation import validate_experiment, validate_calibration_margin


# ---------------- TX aim offset ----------------

@pytest.mark.parametrize("offset", [0.0, 6.0, -10.0, 25.0])
def test_tx_aim_offset_sets_tx_pointing_error(env_factory, offset):
    env = env_factory()
    env.set_tx_aim_offset(offset)
    env.reset()
    assert env.tx_aim_offset_deg == offset
    # the offset is in pan; with the TX tilted by t toward the RX, a pan
    # offset d gives an angular error of arccos(cos^2 t cos d + sin^2 t)
    t = np.radians(env.tx.tilt)
    d = np.radians(offset)
    want = np.degrees(np.arccos(np.cos(t) ** 2 * np.cos(d) +
                                np.sin(t) ** 2))
    assert env.tx.pointing_error_to(env.rx.position) == pytest.approx(
        want, abs=1e-3)


def test_offset_reduces_best_link(env_factory):
    env = env_factory()
    best0 = env.best_aligned_power_dbm()
    env.set_tx_aim_offset(6.0)
    env.reset()
    env.rx.pan, env.rx.tilt = env.rx_ctl._required_angles()
    assert env.received_power_dbm() < best0


@pytest.mark.parametrize("off,ok", [(0, True), (90, True), (-90, True),
                                    (91, False), (float("nan"), False)])
def test_validate_offset(off, ok):
    v = dict(tx_aim_offset_deg=float(off), drift_period=30, drift_deg=6)
    assert (validate_experiment(v) == []) is ok


# ---------------- calibration margin ----------------

@pytest.mark.parametrize("margin", [0.0, 6.0, 15.0])
def test_calibration_margin_is_applied_and_recorded(env, margin):
    sens, best = env.auto_calibrate_sensitivity(margin)
    assert sens == pytest.approx(best - margin, abs=0.05)
    assert env.calibration_margin_db == margin


def test_calibration_default_margin(env):
    env.auto_calibrate_sensitivity()
    assert env.calibration_margin_db == env.DEFAULT_CALIBRATION_MARGIN_DB


@pytest.mark.parametrize("m,ok", [(0, True), (40, True), (-1, False),
                                  (41, False), (float("nan"), False)])
def test_validate_calibration_margin(m, ok):
    assert (validate_calibration_margin(float(m)) == []) is ok


# ---------------- track threshold ----------------

def test_track_success_threshold_is_used(env_factory, trainer_factory,
                                         monkeypatch):
    from rl.trainer import Trainer
    monkeypatch.setattr(Trainer, "TRACK_SUCCESS_UPTIME", 0.0)
    tr = trainer_factory(env_factory(scenario="track"), episodes=3,
                         max_steps=20)
    assert all(r["success"] == 1 for r in tr.episode_log)


# ---------------- GUI ----------------

flet = pytest.importorskip("flet")


@pytest.fixture
def app():
    import ui.app as A
    page = MagicMock()
    page.services = []
    page.web = False
    a = A.App(page)
    a.logs = []
    orig = a.log
    a.log = lambda t, error=False: (a.logs.append((error, t)),
                                    orig(t, error))
    return a


def test_offset_field_reaches_env(app):
    app.tab_exp.f_tx_offset.value = "8"
    app._ensure_trainer(app.tab_rl.values())
    assert app.env.tx_aim_offset_deg == 8.0
    app.tab_exp.f_tx_offset.value = "0"
    app._ensure_trainer(app.tab_rl.values())
    assert app.env.tx_aim_offset_deg == 0.0


def test_start_refuses_bad_offset(app):
    app.tab_exp.f_tx_offset.value = "120"
    app.on_start()
    assert not app.running
    assert any(err and "offset" in t for err, t in app.logs)


def test_pattern_load_uses_margin_field(app, sample_pattern_csv):
    app.tab_pat.f_cal_margin.value = "10"
    with open(sample_pattern_csv, "rb") as f:
        app.load_pattern_from("rx", f.read(), "sample_pattern.csv")
    best = app.env.best_aligned_power_dbm()
    assert app.rx.sensitivity_dbm == pytest.approx(best - 10, abs=0.05)
    assert app.tab_rx.f_rf.value == str(app.rx.sensitivity_dbm)


def test_invalid_margin_leaves_sensitivity(app):
    before = app.rx.sensitivity_dbm
    app.tab_pat.f_cal_margin.value = "abc"
    app.on_recalibrate()
    assert app.rx.sensitivity_dbm == before
    assert any(err and "calibration margin" in t for err, t in app.logs)


def test_recalibrate_button(app):
    app.tab_pat.f_cal_margin.value = "3"
    app.on_recalibrate()
    best = app.env.best_aligned_power_dbm()
    assert app.rx.sensitivity_dbm == pytest.approx(best - 3, abs=0.05)
    app.running = True
    app.tab_pat.f_cal_margin.value = "12"
    app.on_recalibrate()
    assert app.rx.sensitivity_dbm == pytest.approx(best - 3, abs=0.05)


def test_export_records_settings_and_constants(app, tmp_path):
    from rl.export import export_run
    app.tab_exp.f_tx_offset.value = "6"
    v = dict(app.tab_rl.values(), episodes=3)
    app._ensure_trainer(v)
    app.run_settings = {"rl": v, "exp": app.tab_exp.values()}
    app.trainer.run(3)
    app.on_recalibrate()
    folder = export_run(app, base_dir=str(tmp_path))
    cfg = json.load(open(os.path.join(folder, "run_config.json")))
    assert cfg["experiment"]["tx_aim_offset_deg"] == 6.0
    assert cfg["calibration"]["margin_db"] == 6.0
    c = cfg["constants"]
    assert c["track_success_uptime"] == 0.7
    assert c["reward"] == {"geom_shaping": 0.5, "time_penalty": 0.05,
                           "link_bonus": 10.0}
    assert c["margin_bin_edges_db"] == [-20.0, -10.0, -3.0, 0.0]
    assert c["gain_model"]["sidelobe_floor_db"] == 30.0


def test_feasibility_includes_tx_offset(env_factory):
    env = env_factory()
    env.set_tx_aim_offset(12)        # ~0.8 dB margin left: still closes
    assert env.link_feasible()
    env.set_tx_aim_offset(14)        # ~-1.9 dB: can never close
    assert not env.link_feasible()
    # calibration stays relative to perfect alignment
    assert (env.best_aligned_power_dbm()
            > env.best_aligned_power_dbm(include_tx_offset=True))


def test_start_warns_when_link_cannot_close(app):
    app.tab_exp.f_tx_offset.value = "14"
    app.on_start()
    assert any(err and "can't close" in t for err, t in app.logs)


def test_startup_frame_has_tx_aimed(app):
    # the first frame should look like an episode start, not an unaimed TX
    assert app.env.tx.pointing_error_to(app.env.rx.position) < 1e-3


def test_greedy_demo_logs_every_episode(app):
    # failures must show up in a demo, not only every 10th episode
    v = dict(app.tab_rl.values(), episodes=3, max_steps=2, greedy=True,
             delay_s=0.0, render_every=1)
    app._ensure_trainer(v)
    app._ui = lambda fn: fn()           # run UI updates inline
    app._run_loop(v)
    lines = [t for _, t in app.logs if t.startswith("Episode ")]
    assert len(lines) == 3


# ---------------- seed field ----------------

def _train_via_gui(app, seed, episodes=30, greedy=5):
    app.tab_rl.f_seed.value = seed
    v = dict(app.tab_rl.values(), episodes=episodes)
    app._ensure_trainer(v)
    app.trainer.run(episodes)
    app.trainer.run(greedy, greedy=True)
    return [(r["mode"], r["steps"], r["success"])
            for r in app.trainer.episode_log]


def test_seed_field_makes_runs_repeatable(app):
    a = _train_via_gui(app, "1")
    app._do_clear()                       # like pressing Clear
    b = _train_via_gui(app, "1")
    assert a == b
    assert app.trainer.seed == 1


def test_blank_seed_is_random(app):
    app.tab_rl.f_seed.value = ""
    app._ensure_trainer(app.tab_rl.values())
    s1 = app.trainer.seed
    app._do_clear()
    app._ensure_trainer(app.tab_rl.values())
    assert app.trainer.seed != s1


def test_changing_seed_starts_new_table(app):
    app.tab_rl.f_seed.value = "1"
    app._ensure_trainer(app.tab_rl.values())
    t1 = app.trainer
    app._ensure_trainer(app.tab_rl.values())      # same seed: keep
    assert app.trainer is t1
    app.tab_rl.f_seed.value = "2"
    app._ensure_trainer(app.tab_rl.values())
    assert app.trainer is not t1 and app.trainer.seed == 2
    assert any("Seed changed" in t for _, t in app.logs)


@pytest.mark.parametrize("seed,ok", [("", True), ("0", True),
                                     ("4294967295", True),
                                     ("-1", False), ("4294967296", False)])
def test_validate_seed(app, seed, ok):
    from sim.validation import validate_rl
    app.tab_rl.f_seed.value = seed
    assert (validate_rl(app.tab_rl.values()) == []) is ok


def test_non_integer_seed_rejected(app):
    app.tab_rl.f_seed.value = "1.5"
    app.on_start()
    assert not app.running


def test_node_tab_shows_rounded_orientation(app):
    # startup randomizes the RX; the fields must stay readable
    for f in (app.tab_rx.f_pan, app.tab_rx.f_tilt):
        assert len(f.value.split(".")[-1]) <= 1


# ---------------- live orientation readout ----------------

def test_orientation_fields_are_readonly_and_ignored(app):
    f = app.tab_rx
    assert f.f_pan.read_only and f.f_tilt.read_only
    f.f_pan.value = "not a number"        # can't break Apply any more
    f.f_x.value = "18"
    f._apply()
    assert not any(err for err, _ in app.logs)


def test_shown_frame_updates_orientation(app):
    queued = []
    app._ui = queued.append
    app.env.reset()
    pan, tilt = app.rx.pan, app.rx.tilt
    app.refresh_plot(episode=1, step=1)
    app.rx.pan += 30.0                    # worker moves on before display
    queued[0]()
    assert app.tab_rx.f_pan.value == f"{pan:.1f}"     # as drawn
    assert app.tab_rx.f_tilt.value == f"{tilt:.1f}"
    assert app.tab_tx.f_pan.value == f"{app.tx.pan:.1f}"


def test_orientation_follows_training(app):
    app._ui = lambda fn: fn()
    v = dict(app.tab_rl.values(), episodes=2, delay_s=0.0, render_every=1)
    app._ensure_trainer(v)
    app.running = True
    app._run_loop(v)
    assert app.tab_rx.f_pan.value == f"{app.rx.pan:.1f}"


def test_track_log_reports_uptime(app):
    app.tab_exp.dd_scenario.value = "track"
    app.tab_exp._apply()
    v = dict(app.tab_rl.values(), episodes=2, max_steps=40, greedy=True,
             delay_s=0.0, render_every=40)
    app._ensure_trainer(v)
    app._ui = lambda fn: fn()
    app._run_loop(v)
    lines = [t for _, t in app.logs if t.startswith("Episode ")]
    assert len(lines) == 2
    assert all("% of 40 steps" in t for t in lines)
    assert all(" held," in t or " lost," in t for t in lines)


def test_track_log_rounds_uptime_down(app):
    # 69.6% must not print as 70% next to "lost"
    app.tab_exp.dd_scenario.value = "track"
    app.tab_exp._apply()
    v = dict(app.tab_rl.values(), episodes=1, greedy=True, delay_s=0.0,
             render_every=1000)
    app._ensure_trainer(v)
    app._ui = lambda fn: fn()

    def fake_run(n, **kw):
        app.trainer.episode_log.append({"link_uptime": 0.696})
        kw["on_episode"](1, 250, False)
        return False
    app.trainer.run = fake_run
    app._run_loop(v)
    assert any("link lost, up 69% of 250 steps" in t for _, t in app.logs)


# ---------------- link budget line ----------------

def _budget_lines(app):
    return [t for _, t in app.logs if t.startswith("Link budget")]


def test_budget_line_numbers(app):
    app._log_budget()
    line = _budget_lines(app)[-1]
    assert "Pt 10.0 + Gt 22.6 + Gr 22.6 − FSPL 76.8 (28.6 m, 5.8 GHz)" in line
    assert "= Pr -21.6 dBm, margin +8.4 dB" in line


def test_budget_line_follows_settings(app):
    app.tab_rl.f_freq.value = "2.4"
    app.tab_rl._apply()                         # frequency
    assert "FSPL 69.2 (28.6 m, 2.4 GHz)" in _budget_lines(app)[-1]
    app.tab_tx.f_rf.value = "16"
    app.tab_tx._apply()                         # TX power
    assert "Pt 16.0" in _budget_lines(app)[-1]
    app.tab_exp.f_tx_offset.value = "14"
    app.tab_exp._apply()                        # TX offset
    assert "Gt 12.3" in _budget_lines(app)[-1]


def test_budget_line_flags_impossible_link(app):
    app.tab_rx.f_rf.value = "-20"               # above best Pr
    app.tab_rx._apply()
    err, text = [(e, t) for e, t in app.logs
                 if t.startswith("Link budget")][-1]
    assert err and "can't close" in text


def test_frequency_not_changed_mid_run(app):
    app.running = True
    app.tab_rl.f_freq.value = "2.4"
    app.tab_rl._apply()
    assert app.env.link.freq_ghz == 5.8


def test_search_log_singular_step(app):
    v = dict(app.tab_rl.values(), episodes=1, greedy=True, delay_s=0.0,
             render_every=1000)
    app._ensure_trainer(v)
    app._ui = lambda fn: fn()

    def fake_run(n, **kw):
        app.trainer.episode_log.append({"link_uptime": 1.0})
        kw["on_episode"](1, 1, True)
        return False
    app.trainer.run = fake_run
    app._run_loop(v)
    assert any("link up in 1 step (" in t for _, t in app.logs)
