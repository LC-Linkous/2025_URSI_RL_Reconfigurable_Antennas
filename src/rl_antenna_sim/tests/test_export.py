##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_export.py'
#   Run history recording (episode + step logs, step-log capping) and
#   the run exporter (CSVs, config JSON, plots).
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import json
import os

from ui.plot3d import SceneRenderer
from rl.export import export_run


def test_trainer_records_history(env, trainer_factory):
    tr = trainer_factory(env, episodes=30)
    assert len(tr.episode_log) == 30
    assert len(tr.step_log) > 0
    for col in ("episode", "success", "steps", "final_pr_dbm", "epsilon"):
        assert col in tr.episode_log[0]
    for col in ("episode", "step", "action", "rx_pan", "pr_dbm", "reward"):
        assert col in tr.step_log[0]


def test_step_log_is_capped(env, trainer_factory):
    tr = trainer_factory(env, max_steps=50)
    tr.MAX_STEP_EPISODES = 10
    tr.run(40)
    eps_in_steps = {r["episode"] for r in tr.step_log}
    assert len(eps_in_steps) <= 10
    assert max(eps_in_steps) == 40


class _RLStub:
    def values(self):
        return dict(alpha=0.3, gamma=0.9, epsilon=0.4, epsilon_decay=0.997,
                    step_deg=5, lin_step=1.0, freq_ghz=5.8, max_steps=200,
                    episodes=30, render_every=4, delay_s=0.0, greedy=False)


class _ExpStub:
    def values(self):
        return dict(scenario="search", sensing="error",
                    tx_points_at_rx=True, drift_mode="beam",
                    drift_period=30, drift_deg=6.0)


class _AppStub:
    """Minimal stand-in exposing only what export_run reads."""
    def __init__(self, env, trainer):
        self.env = env
        self.trainer = trainer
        self.renderer = SceneRenderer(env)
        self.tab_rl = _RLStub()
        self.tab_exp = _ExpStub()


def test_export_writes_all_artifacts(env, trainer_factory, tmp_path):
    tr = trainer_factory(env, episodes=30)
    app = _AppStub(env, tr)
    folder = export_run(app, base_dir=str(tmp_path))
    files = set(os.listdir(folder))
    assert files == {"run_config.json", "episodes.csv", "steps.csv",
                     "learning_curve.png", "final_scene.png"}
    # episodes.csv: header + 30 rows
    with open(os.path.join(folder, "episodes.csv")) as f:
        assert len(f.read().splitlines()) == 31
    # config json carries provenance
    cfg = json.load(open(os.path.join(folder, "run_config.json")))
    assert cfg["experiment"]["scenario"] == "search"
    assert cfg["nodes"]["RX"]["sensitivity_dbm"] == -30


def test_exports_in_the_same_second_get_separate_folders(
        env, trainer_factory, tmp_path, monkeypatch):
    import rl.export
    monkeypatch.setattr(rl.export.time, "strftime",
                        lambda fmt, *a: "20260101_120000")
    app = _AppStub(env, trainer_factory(env, episodes=3))
    first = export_run(app, base_dir=str(tmp_path))
    second = export_run(app, base_dir=str(tmp_path))
    assert first != second
    assert second.endswith("_2")
    assert len(os.listdir(first)) == len(os.listdir(second)) == 5


def test_export_refuses_when_empty(env, trainer_factory, tmp_path):
    tr = trainer_factory(env)            # no episodes run
    app = _AppStub(env, tr)
    import pytest
    with pytest.raises(ValueError):
        export_run(app, base_dir=str(tmp_path))


def test_export_uses_settings_from_start(env, trainer_factory, tmp_path):
    # fields edited after the run must not rewrite the run's provenance
    tr = trainer_factory(env, episodes=5)
    app = _AppStub(env, tr)
    started = _RLStub().values()
    app.run_settings = {"rl": started, "exp": _ExpStub().values()}
    edited = dict(started, alpha=0.99)
    app.tab_rl.values = lambda: edited
    folder = export_run(app, base_dir=str(tmp_path))
    cfg = json.load(open(os.path.join(folder, "run_config.json")))
    assert cfg["hyperparameters"]["alpha"] == 0.3
    assert cfg["settings_source"] == "last Start"
    assert cfg["training"]["seed"] == tr.seed
    assert cfg["training"]["q_table_signature"]["sensing"] == "error"
