##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'tests/test_app_frames.py'
#   How the GUI hands rendered frames to Flet: images keep the old
#   frame while a new one decodes (no blink), sources are PNG bytes,
#   and frames from the training thread are coalesced, not queued.
#   Uses a stand-in page object, so no window is opened.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

from unittest.mock import MagicMock

import pytest

flet = pytest.importorskip("flet")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def app():
    import ui.app as A
    page = MagicMock()
    page.services = []
    return A.App(page)


def test_frame_images_are_gapless_png_bytes(app):
    for img in (app.img, app.tab_pat.tx_img, app.tab_pat.rx_img):
        assert img.gapless_playback is True
        assert isinstance(img.src, bytes) and img.src[:8] == PNG_MAGIC


def test_pattern_previews_stay_png_bytes(app, sample_pattern):
    app.rx.set_pattern(sample_pattern)
    app.refresh_pattern_previews()
    assert app.tab_pat.rx_img.src[:8] == PNG_MAGIC
    assert "sample_pattern.csv" in app.tab_pat.rx_status.value


def test_frames_coalesce_while_ui_is_busy(app):
    # simulate the training thread: _ui() only queues work (the event
    # loop hasn't run yet), so we can see what would be sent
    queued = []
    app._ui = queued.append
    app.refresh_plot(episode=1, step=1)
    app.refresh_plot(episode=1, step=2)
    app.refresh_plot(episode=1, step=3)
    # one UI callback for three frames, and it shows the newest
    assert queued == [app._show_pending_frame]
    newest = app._pending_frame
    queued[0]()
    assert app.img.src is newest
    assert app._pending_frame is None
    # once shown, the next frame schedules a new callback
    app.refresh_plot(episode=1, step=4)
    assert len(queued) == 2


# ---------------- closing the window mid-run ----------------

def _run_in_thread(app, v):
    import threading
    errors = []

    def worker():
        try:
            app._run_loop(v)
        except Exception as ex:          # what used to escape on close
            errors.append(ex)

    t = threading.Thread(target=worker)
    t.start()
    t.join(60)
    assert not t.is_alive(), "training thread did not exit"
    return errors


def _start(app, episodes=200):
    v = dict(app.tab_rl.values(), episodes=episodes, delay_s=0.0,
             render_every=1)
    app._ensure_trainer(v)
    app.running = True
    return v


def test_closed_event_loop_ends_run_quietly(app):
    # closing the window closes the page's event loop while the
    # training thread keeps posting frames to it
    import asyncio
    loop = asyncio.new_event_loop()
    loop.close()
    app._loop = loop
    v = _start(app)
    assert _run_in_thread(app, v) == []
    assert app._closed
    assert app.trainer.episode < v["episodes"]     # stopped early
    assert app.running is False


def test_disconnect_stops_training(app):
    queued = []
    app._ui = queued.append                # loop alive, just not running
    v = _start(app)
    app.trainer.run = (lambda *a, **k:
                       (app._on_page_gone(), None)[1])  # close mid-run
    assert _run_in_thread(app, v) == []
    assert app._closed
    assert app.trainer.stop_flag      # still pending for the run to consume


def test_nothing_sent_after_close(app):
    app._shutdown()
    before = app.img.src
    app.refresh_plot(episode=1, step=1)
    app.log("late message")
    assert app.img.src is before
    assert app._pending_frame is None
