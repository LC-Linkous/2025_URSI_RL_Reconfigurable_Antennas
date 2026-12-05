##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_file_dialogs.py'
#   Pattern and Q-table files go through the file picker as bytes, so
#   they work in a browser (no paths) as well as on desktop. Uses a
#   stand-in page and picker; no window is opened.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from sim.pattern import RadiationPattern

flet = pytest.importorskip("flet")


# ---------------- core I/O from bytes ----------------

def test_pattern_from_bytes_matches_file(sample_pattern_csv):
    with open(sample_pattern_csv, "rb") as f:
        data = f.read()
    a = RadiationPattern.from_csv(sample_pattern_csv)
    b = RadiationPattern.from_csv_bytes(data, source="x.csv")
    assert np.array_equal(a.G, b.G) and b.source == "x.csv"


def test_pattern_bytes_with_bom_and_crlf(sample_pattern_csv):
    with open(sample_pattern_csv, "rb") as f:
        text = f.read().decode()
    data = b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode()
    pat = RadiationPattern.from_csv_bytes(data)
    assert pat.peak_gain_dbi == pytest.approx(
        RadiationPattern.from_csv(sample_pattern_csv).peak_gain_dbi)


def test_q_table_bytes_round_trip(env, trainer_factory):
    tr = trainer_factory(env, episodes=3)
    tr2 = trainer_factory(env)
    tr2.load(tr.to_bytes())
    assert np.array_equal(tr2.rx_agent.Q, tr.rx_agent.Q)
    assert tr2.episode == tr.episode


# ---------------- GUI dialogs, desktop and browser ----------------

@pytest.fixture
def app():
    import ui.app as A
    page = MagicMock()
    page.services = []
    page.web = False
    a = A.App(page)
    a.file_picker = MagicMock()
    a.file_picker.pick_files = AsyncMock()
    a.file_picker.save_file = AsyncMock()
    a.logs = []
    orig = a.log
    a.log = lambda t, error=False: (a.logs.append((error, t)),
                                    orig(t, error))
    return a


def _run_task(app):
    """Run the coroutine the handler passed to page.run_task."""
    fn = app.page.run_task.call_args[0][0]
    asyncio.run(fn())


def _picked(name, data=None, path=None):
    return SimpleNamespace(name=name, bytes=data, path=path)


@pytest.mark.parametrize("web", [False, True])
def test_load_pattern_from_picker_bytes(app, sample_pattern_csv, web):
    app.page.web = web
    with open(sample_pattern_csv, "rb") as f:
        data = f.read()
    app.file_picker.pick_files.return_value = [
        _picked("sample_pattern.csv", data=data)]   # no path, like web
    app.on_load_pattern("rx")
    _run_task(app)
    assert app.rx.pattern is not None
    assert app.rx.pattern.source == "sample_pattern.csv"
    assert app.file_picker.pick_files.call_args.kwargs["with_data"] is True


def test_picker_falls_back_to_path(app, sample_pattern_csv):
    # desktop builds that return a path but no bytes
    app.file_picker.pick_files.return_value = [
        _picked("sample_pattern.csv", path=sample_pattern_csv)]
    app.on_load_pattern("tx")
    _run_task(app)
    assert app.tx.pattern is not None


def test_bad_pattern_bytes_logged_not_raised(app):
    app.file_picker.pick_files.return_value = [
        _picked("junk.csv", data=b"not,a,pattern\n")]
    app.on_load_pattern("rx")
    _run_task(app)
    assert app.rx.pattern is None
    assert any(err and "pattern load failed" in t for err, t in app.logs)


def test_save_q_desktop_writes_file(app, tmp_path):
    app._ensure_trainer(app.tab_rl.values())
    path = tmp_path / "q.npz"
    app.file_picker.save_file.return_value = str(path)
    app.on_save_q()
    _run_task(app)
    sent = app.file_picker.save_file.call_args.kwargs["src_bytes"]
    assert path.read_bytes() == sent
    app.load_q_from(str(path))
    assert not any(err for err, _ in app.logs)


def test_save_q_web_downloads_without_writing(app, tmp_path,
                                              monkeypatch):
    app.page.web = True
    app._ensure_trainer(app.tab_rl.values())
    app.file_picker.save_file.return_value = None
    monkeypatch.chdir(tmp_path)
    app.on_save_q()
    _run_task(app)
    assert app.file_picker.save_file.call_args.kwargs["src_bytes"]
    assert list(tmp_path.iterdir()) == []      # nothing written server-side
    assert any("downloaded" in t for _, t in app.logs)


def test_load_q_from_picker_bytes(app):
    app._ensure_trainer(app.tab_rl.values())
    app.trainer.rx_agent.Q[0, 0, 0, 0] = 42.0
    data = app.trainer.to_bytes()
    app.trainer = None
    app.file_picker.pick_files.return_value = [_picked("q.npz", data=data)]
    app.on_load_q()
    _run_task(app)
    assert app.trainer.rx_agent.Q[0, 0, 0, 0] == 42.0
    assert any("loaded from q.npz" in t for _, t in app.logs)
