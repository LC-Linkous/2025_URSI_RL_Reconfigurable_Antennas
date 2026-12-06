##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'ui/app.py'
#   Flet front end: 3D scene on the left; Experiment / RX Node /
#   TX Node / Patterns / RL Options tabs, a status log, and
#   Start / Stop / Clear buttons on the right.
#   Targets flet >= 0.85 (new Tabs/TabBar/TabBarView architecture).
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import threading
import time
import flet as ft

from sim.antenna import Antenna
from sim.environment import AlignmentEnv
from sim.pattern import RadiationPattern
from sim.validation import (validate_node, validate_rl, validate_experiment,
                            validate_calibration_margin)
from rl.trainer import Trainer
from ui.plot3d import SceneRenderer
from ui.polar import render_pattern_png, render_cone_placeholder_png

SIDEBAR_COLOR = "#D8BFD8"          # thistle
MAIN_BACKGROUND_COLOR = "#E0E0FF"  # pale lavender
TEXT_COLOR = "#2A0A4A"             # very dark purple, readable on lavender


def _num_field(label, value, width=105):
    return ft.TextField(
        label=label, value=str(value), width=width, dense=True,
        color=TEXT_COLOR,
        text_style=ft.TextStyle(color=TEXT_COLOR),
        label_style=ft.TextStyle(color=TEXT_COLOR),
    )


def _frame_image(png, width, height):
    """An Image for frames that get replaced over and over.

    gapless_playback keeps the previous picture on screen until the new
    one has decoded; without it Flutter clears the image for a moment
    on every source change, which shows up as a blink on each redraw.
    The source is raw PNG bytes (sent as binary) rather than a base64
    data URL, so each frame is smaller and skips a text decode."""
    return ft.Image(src=png, width=width, height=height,
                    fit=ft.BoxFit.CONTAIN, gapless_playback=True)


def _picked_bytes(picked):
    """Contents of a file chosen with FilePicker.pick_files(with_data=
    True). In a browser there is no path, only the bytes; on desktop
    some Flet versions leave bytes empty, so fall back to the path."""
    data = getattr(picked, "bytes", None)
    if data:
        return bytes(data)
    if picked.path:
        with open(picked.path, "rb") as f:
            return f.read()
    raise OSError(f"couldn't read {picked.name}")


def _hdr(text, size=None):
    """Section label / heading in the dark text color."""
    return ft.Text(text, color=TEXT_COLOR,
                   weight=ft.FontWeight.BOLD if size is None else None,
                   size=size)


class NodeSettingsTab(ft.Column):
    """Position / orientation / beam / limit / RF fields for one antenna."""

    def __init__(self, title, antenna, on_apply, rf_field="tx_power",
                 is_busy=None, other=None):
        self.antenna = antenna
        self.other = other          # the other node, for overlap checks
        self._on_apply = on_apply
        # callable -> True while training runs; edits are refused then
        # because the worker thread is stepping these same objects
        self._is_busy = is_busy or (lambda: False)
        self._rf_field = rf_field
        a = antenna
        self.f_x = _num_field("x", a.base_position[0])
        self.f_y = _num_field("y", a.base_position[1])
        self.f_z = _num_field("z", a.base_position[2])
        # Live readout, not a setting: every episode start sets the
        # orientation (Search: random RX; TX aimed at the RX), so a
        # typed value could never stick. Updated with each shown frame.
        self.f_pan = _num_field("pan° (now)", round(a.pan, 1))
        self.f_tilt = _num_field("tilt° (now)", round(a.tilt, 1))
        for f in (self.f_pan, self.f_tilt):
            f.read_only = True
            f.filled = True              # grey fill: a readout, not input
            f.fill_color = "#ECEAF2"
        self.f_hpbw = _num_field("HPBW° (cone)", a.cone_hpbw, width=130)
        self.f_pan_lo = _num_field("pan min", a.pan_limits[0])
        self.f_pan_hi = _num_field("pan max", a.pan_limits[1])
        self.f_tilt_lo = _num_field("tilt min", float(a.tilt_limits[0]))
        self.f_tilt_hi = _num_field("tilt max", float(a.tilt_limits[1]))
        self.f_lin_x = _num_field("±x", a.linear_limits[0])
        self.f_lin_y = _num_field("±y", a.linear_limits[1])
        self.f_lin_z = _num_field("±z", a.linear_limits[2])
        if rf_field == "tx_power":
            self.f_rf = _num_field("TX power (dBm)", a.tx_power_dbm, width=160)
        else:
            self.f_rf = _num_field("Sensitivity (dBm)", a.sensitivity_dbm,
                                   width=160)
        super().__init__(
            controls=[
                _hdr(title),
                _hdr("Position"),
                ft.Row([self.f_x, self.f_y, self.f_z]),
                _hdr("Orientation & beam"),
                ft.Row([self.f_pan, self.f_tilt, self.f_hpbw]),
                _hdr("Rotational limits"),
                ft.Row([self.f_pan_lo, self.f_pan_hi]),
                ft.Row([self.f_tilt_lo, self.f_tilt_hi]),
                _hdr("Linear movement limits (0 = locked)"),
                ft.Row([self.f_lin_x, self.f_lin_y, self.f_lin_z]),
                _hdr("RF"),
                ft.Row([self.f_rf]),
                ft.Row([ft.Button(content="Apply", on_click=self._apply)],
                       alignment=ft.MainAxisAlignment.END),
            ],
            spacing=8,
            scroll=ft.ScrollMode.AUTO,
        )

    def show_orientation(self, pan, tilt):
        """Update the read-only pan/tilt readout."""
        self.f_pan.value = f"{pan:.1f}"
        self.f_tilt.value = f"{tilt:.1f}"

    def _apply(self, e=None):
        a = self.antenna
        if self._is_busy():
            self._on_apply(f"{a.name}: stop the run before changing "
                           "node settings", error=True)
            return
        # parse and validate everything first, then commit, so a bad
        # field can't leave the node half-updated
        fields = dict(x=self.f_x, y=self.f_y, z=self.f_z,
                      hpbw=self.f_hpbw,
                      pan_min=self.f_pan_lo, pan_max=self.f_pan_hi,
                      tilt_min=self.f_tilt_lo, tilt_max=self.f_tilt_hi,
                      lin_x=self.f_lin_x, lin_y=self.f_lin_y,
                      lin_z=self.f_lin_z, rf=self.f_rf)
        v = {}
        for key, field in fields.items():
            try:
                v[key] = float(field.value)
            except (TypeError, ValueError):
                self._on_apply(f"{a.name}: '{field.label}' is not a number",
                               error=True)
                return
        problems = validate_node(v, self.other)
        if problems:
            self._on_apply(f"{a.name}: " + "; ".join(problems), error=True)
            return
        a.set_base_position(v["x"], v["y"], v["z"])
        a.cone_hpbw = v["hpbw"]
        a.pan_limits = (v["pan_min"], v["pan_max"])
        a.tilt_limits = (v["tilt_min"], v["tilt_max"])
        a.linear_limits = (v["lin_x"], v["lin_y"], v["lin_z"])
        if self._rf_field == "tx_power":
            a.tx_power_dbm = v["rf"]
        else:
            a.sensitivity_dbm = v["rf"]
        note = (" (cone HPBW is used after the pattern is reverted)"
                if a.pattern is not None else "")
        self._on_apply(f"{a.name} settings applied{note}")


class RLSettingsTab(ft.Column):
    """Learning hyperparameters + link/run/visualization options."""

    def __init__(self, on_apply, on_save_q=None, on_load_q=None,
                 on_export=None):
        self._on_apply = on_apply
        self.f_alpha = _num_field("alpha", 0.3)
        self.f_gamma = _num_field("gamma", 0.9)
        self.f_eps = _num_field("epsilon", 0.3)
        self.f_decay = _num_field("eps decay", 0.995)
        self.f_step = _num_field("step (deg)", 5)
        # wider fields where the label would otherwise wrap into the box
        self.f_lin_step = _num_field("move step (m)", 1.0, width=130)
        self.f_freq = _num_field("freq (GHz)", 5.8)
        self.f_max_steps = _num_field("max steps/ep", 250, width=130)
        self.f_episodes = _num_field("episodes", 400)
        # blank = a new random seed for every new Q-table; a number makes
        # the run repeatable (same settings + same seed = same results)
        self.f_seed = _num_field("seed (optional)", "", width=150)
        self.f_render_every = _num_field("draw every N", 4, width=130)
        self.f_delay = _num_field("delay (ms)", 30)
        self.sw_greedy = ft.Switch(label="Greedy demo (no learning)",
                                   value=False,
                                   label_text_style=ft.TextStyle(color=TEXT_COLOR))
        super().__init__(
            controls=[
                _hdr("Q-learning"),
                ft.Row([self.f_alpha, self.f_gamma]),
                ft.Row([self.f_eps, self.f_decay]),
                _hdr("Link & motion"),
                ft.Row([self.f_freq, self.f_step, self.f_lin_step]),
                _hdr("Episodes"),
                ft.Row([self.f_max_steps, self.f_episodes, self.f_seed]),
                _hdr("Visualization"),
                ft.Row([self.f_render_every, self.f_delay]),
                self.sw_greedy,
                _hdr("Data"),
                ft.Row([
                    ft.Button(content="Save Q", on_click=on_save_q),
                    ft.Button(content="Load Q", on_click=on_load_q),
                    ft.Button(content="Export run", on_click=on_export),
                ]),
                ft.Row([
                    ft.Button(content="Apply", on_click=self._apply),
                ], alignment=ft.MainAxisAlignment.END),
            ],
            spacing=8,
            scroll=ft.ScrollMode.AUTO,
        )

    def values(self):
        return dict(
            alpha=float(self.f_alpha.value),
            gamma=float(self.f_gamma.value),
            epsilon=float(self.f_eps.value),
            epsilon_decay=float(self.f_decay.value),
            step_deg=float(self.f_step.value),
            lin_step=float(self.f_lin_step.value),
            freq_ghz=float(self.f_freq.value),
            max_steps=int(self.f_max_steps.value),
            episodes=int(self.f_episodes.value),
            render_every=max(1, int(self.f_render_every.value)),
            seed=(int(self.f_seed.value) if (self.f_seed.value or "").strip()
                  else None),
            delay_s=max(0.0, float(self.f_delay.value)) / 1000.0,
            greedy=bool(self.sw_greedy.value),
        )

    def _apply(self, e=None):
        try:
            v = self.values()
        except ValueError:
            self._on_apply("RL: invalid number in settings", error=True)
            return
        problems = validate_rl(v)
        if problems:
            self._on_apply("RL: " + "; ".join(problems), error=True)
            return
        self._on_apply("RL settings applied")


def _dropdown(label, value, options):
    return ft.Dropdown(
        label=label, value=value, width=420,
        color=TEXT_COLOR, label_style=ft.TextStyle(color=TEXT_COLOR),
        options=[ft.DropdownOption(key=k, text=t) for k, t in options],
    )


class ExperimentTab(ft.Column):
    """Chooses which experiment runs: scenario, what the RX can sense,
    and how the TX behaves."""

    def __init__(self, on_apply, is_busy=None):
        self._on_apply = on_apply
        self._is_busy = is_busy or (lambda: False)
        self.dd_scenario = _dropdown(
            "Scenario", "search",
            [("search", "Search — TX fixed, RX must find it"),
             ("track", "Track — start aligned, TX drifts, RX follows")])
        self.dd_sensing = _dropdown(
            "RX sensing", "error",
            [("error", "Pointing error — RX knows the bearing (fast)"),
             ("encoder", "Encoder only — RX discovers it blind"),
             ("encoder_signal",
              "Encoder + signal — blind, sees link margin")])
        # 0 = TX points straight at the RX; a pan offset lowers the link
        # margin so the RX has to align more precisely
        self.f_tx_offset = _num_field("TX pan offset (deg, 0 = at RX)", 0,
                                     width=220)
        self.dd_drift_mode = _dropdown(
            "Track drift", "beam",
            [("beam", "Beam — TX rotates in place (hold alignment)"),
             ("position", "Position — TX moves around RX (re-point)")])
        self.f_drift_period = _num_field("drift every N steps", 30, width=150)
        self.f_drift_deg = _num_field("drift size (deg)", 6, width=150)
        super().__init__(
            controls=[
                _hdr("Experiment"),
                self.dd_scenario,
                self.dd_sensing,
                self.f_tx_offset,
                _hdr("Track drift (track scenario only)"),
                self.dd_drift_mode,
                ft.Row([self.f_drift_period, self.f_drift_deg]),
                ft.Text("Changing scenario, sensing, drift type, or step "
                        "size starts a fresh Q-table.", size=11,
                        color=TEXT_COLOR),
                ft.Row([ft.Button(content="Apply", on_click=self._apply)],
                       alignment=ft.MainAxisAlignment.END),
            ],
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
        )

    def values(self):
        return dict(
            scenario=self.dd_scenario.value,
            sensing=self.dd_sensing.value,
            tx_aim_offset_deg=float(self.f_tx_offset.value),
            tx_points_at_rx=(float(self.f_tx_offset.value) == 0.0),
            drift_mode=self.dd_drift_mode.value,
            drift_period=int(self.f_drift_period.value),
            drift_deg=float(self.f_drift_deg.value),
        )

    def _apply(self, e=None):
        if self._is_busy():
            self._on_apply("Experiment: stop the run before changing the "
                           "experiment", error=True)
            return
        try:
            v = self.values()
        except ValueError:
            self._on_apply("Experiment: invalid number", error=True)
            return
        problems = validate_experiment(v)
        if problems:
            self._on_apply("Experiment: " + "; ".join(problems), error=True)
            return
        self._on_apply("Experiment settings applied")


class PatternsTab(ft.Column):
    """Load a measured/simulated radiation pattern CSV for the TX and/or
    RX, or revert either to the analytic cone. Shows the two principal-
    plane polar cuts for each node."""

    def __init__(self, tx, rx, on_load, on_clear, on_recalibrate=None):
        self.tx = tx
        self.rx = rx
        self._on_load = on_load     # on_load(node_key)  -> triggers picker
        self._on_clear = on_clear   # on_clear(node_key)
        self._on_recalibrate = on_recalibrate or (lambda: None)
        self.f_cal_margin = _num_field(
            "calibration margin (dB)",
            AlignmentEnv.DEFAULT_CALIBRATION_MARGIN_DB, width=200)
        self.tx_status = ft.Text("TX: ideal cone", size=12, color=TEXT_COLOR)
        self.rx_status = ft.Text("RX: ideal cone", size=12, color=TEXT_COLOR)
        # polar preview images, seeded with each node's current cone so
        # they always have a src (flet 0.85 requires it); the App
        # refreshes them on load/clear
        tx0 = render_cone_placeholder_png("TX", tx.hpbw, color="tab:blue",
                                          width_px=560, height_px=290)
        rx0 = render_cone_placeholder_png("RX", rx.hpbw, color="tab:orange",
                                          width_px=560, height_px=290)
        self.tx_img = _frame_image(tx0, 440, 230)
        self.rx_img = _frame_image(rx0, 440, 230)
        super().__init__(
            controls=[
                _hdr("Radiation patterns"),
                ft.Text("Load a CSV of phi, theta, gain(dBi) over the "
                        "sphere (e.g. an HFSS export). Without one, the "
                        "node uses the ideal cone.", size=11,
                        color=TEXT_COLOR),
                ft.Text("Loading a pattern sets RX sensitivity this many dB "
                        "below the best-aligned received power. Larger = "
                        "easier link.", size=11, color=TEXT_COLOR),
                ft.Row([self.f_cal_margin,
                        ft.Button(content="Recalibrate now",
                                  on_click=lambda e: self._on_recalibrate())]),
                _hdr("TX"),
                ft.Row([ft.Button(content="Load TX CSV",
                                  on_click=lambda e: self._on_load("tx")),
                        ft.Button(content="Revert TX to cone",
                                  on_click=lambda e: self._on_clear("tx"))]),
                self.tx_status,
                self.tx_img,
                _hdr("RX"),
                ft.Row([ft.Button(content="Load RX CSV",
                                  on_click=lambda e: self._on_load("rx")),
                        ft.Button(content="Revert RX to cone",
                                  on_click=lambda e: self._on_clear("rx"))]),
                self.rx_status,
                self.rx_img,
            ],
            spacing=8,
            scroll=ft.ScrollMode.AUTO,
        )


class App:
    def __init__(self, page: ft.Page):
        self.page = page
        page.title = "Reconfigurable Antenna RL Simulator"
        page.bgcolor = MAIN_BACKGROUND_COLOR
        # default every control's text to the dark purple so nothing
        # falls back to the faint theme grey on the lavender background
        page.theme = ft.Theme(
            text_theme=ft.TextTheme(
                body_medium=ft.TextStyle(color=TEXT_COLOR),
                body_small=ft.TextStyle(color=TEXT_COLOR),
                body_large=ft.TextStyle(color=TEXT_COLOR),
                label_medium=ft.TextStyle(color=TEXT_COLOR),
                title_medium=ft.TextStyle(color=TEXT_COLOR),
            )
        )
        page.window.width = 1372
        page.window.height = 760

        # --- simulation core ---
        self.tx = Antenna("TX", (0.0, 0.0, 5.0), hpbw=15,
                          tilt_limits=(-45, 45), color="tab:blue")
        self.rx = Antenna("RX", (18.0, 22.0, 8.0), hpbw=15,
                          tilt_limits=(-45, 45), color="tab:orange")
        self.env = AlignmentEnv(self.tx, self.rx, step_deg=5)
        self.trainer = None
        self.running = False
        self._loop = None
        # settings captured at the last Start (used by Export run)
        self.run_settings = None
        # epsilon field value last pushed into the agent (see
        # _ensure_trainer); lets an edited epsilon take effect
        self._eps_field = None
        # RX sensitivity before any pattern auto-calibrated it, so
        # reverting both nodes to the cone can restore it
        self._sens_before_patterns = None
        self._clear_pending = False
        # set once the window/session is gone; after that nothing may be
        # sent to the page (its event loop may already be closed)
        self._closed = False
        page.on_disconnect = self._on_page_gone

        # --- left: 3D scene ---
        # start from a real episode start (TX aimed, RX at a random
        # orientation) so the first frame matches what training sees
        self.env.reset()
        self.renderer = SceneRenderer(self.env)
        self.img = _frame_image(self.renderer.render_png(), 760, 560)
        # latest scene frame not yet shown (see refresh_plot)
        self._frame_lock = threading.Lock()
        self._pending_frame = None

        # --- right: tabs, status log, buttons ---
        busy = lambda: self.running
        self.tab_exp = ExperimentTab(self.on_experiment_applied,
                                     is_busy=busy)
        self.tab_rx = NodeSettingsTab("RX Node", self.rx, self.on_node_applied,
                                      rf_field="sensitivity", is_busy=busy,
                                      other=self.tx)
        self.tab_tx = NodeSettingsTab("TX Node", self.tx, self.on_node_applied,
                                      rf_field="tx_power", is_busy=busy,
                                      other=self.rx)
        self.tab_pat = PatternsTab(self.tx, self.rx,
                                   on_load=self.on_load_pattern,
                                   on_clear=self.on_clear_pattern,
                                   on_recalibrate=self.on_recalibrate)
        self.tab_rl = RLSettingsTab(self.on_rl_applied,
                                    on_save_q=self.on_save_q,
                                    on_load_q=self.on_load_q,
                                    on_export=self.on_export_run)

        # file picker service for pattern CSVs
        self.file_picker = ft.FilePicker()
        page.services.append(self.file_picker)

        tabs = ft.Tabs(
            length=5,
            expand=True,
            content=ft.Column([
                ft.TabBar(
                    label_color=TEXT_COLOR,
                    unselected_label_color="#6A4A8A",
                    indicator_color=TEXT_COLOR,
                    scrollable=True,
                    tab_alignment=ft.TabAlignment.START,
                    tabs=[ft.Tab(label="Experiment"),
                          ft.Tab(label="RX Node"),
                          ft.Tab(label="TX Node"),
                          ft.Tab(label="Patterns"),
                          ft.Tab(label="RL Options")]),
                ft.TabBarView(expand=True, controls=[
                    ft.Container(self.tab_exp, padding=10),
                    ft.Container(self.tab_rx, padding=10),
                    ft.Container(self.tab_tx, padding=10),
                    ft.Container(self.tab_pat, padding=10),
                    ft.Container(self.tab_rl, padding=10),
                ]),
            ]),
        )

        self.status = ft.ListView(expand=True, spacing=2, auto_scroll=True)
        status_box = ft.Container(
            content=ft.Column([_hdr("Status:"),
                               self.status]),
            bgcolor=ft.Colors.WHITE, border_radius=6, padding=10, expand=True,
        )

        self.btn_start = ft.Button(content="Start", on_click=self.on_start)
        self.btn_stop = ft.Button(content="Stop", on_click=self.on_stop,
                                  disabled=True)
        self.btn_clear = ft.Button(content="Clear", on_click=self.on_clear)
        buttons = ft.Row([self.btn_start, self.btn_stop, self.btn_clear],
                         alignment=ft.MainAxisAlignment.CENTER)

        right = ft.Container(
            width=552, padding=10, bgcolor=SIDEBAR_COLOR, border_radius=8,
            content=ft.Column([
                ft.Container(tabs, expand=3, bgcolor=ft.Colors.WHITE,
                             border_radius=6, padding=4),
                status_box,
                buttons,
            ], expand=True, spacing=10),
        )

        page.add(ft.Row(
            [ft.Container(self.img, expand=True,
                          alignment=ft.Alignment(0, 0)),
             right],
            expand=True,
        ))

        self.log("Ready. Configure the nodes, then press Start to train.")
        self._log_budget()
        self.refresh_pattern_previews()

    # ---------------- helpers ----------------

    def _ui(self, fn):
        """Run a UI mutation + flush on the page's event loop.

        From a background (training) thread, calling control.update()
        directly doesn't flush: flet's update path relies on a context
        var that is only set on the main async loop, so patches sat
        unsent until a real UI event forced a sync. Marshalling onto the
        loop with call_soon_threadsafe sets that context correctly.
        """
        if self._closed:
            return
        loop = getattr(self, "_loop", None)
        if loop is None:
            # main thread (button handlers, construction): run inline
            fn()
            try:
                self.page.update()
            except (AssertionError, RuntimeError):
                pass
            return

        def _do():
            if self._closed:
                return
            fn()
            try:
                self.page.update()
            except RuntimeError:
                # session torn down between scheduling and running
                self._shutdown()

        try:
            loop.call_soon_threadsafe(_do)
        except RuntimeError:
            # "Event loop is closed": the window was closed while the
            # training thread was still running. Not an error; stop.
            self._shutdown()

    def _on_page_gone(self, e=None):
        """Window closed / client disconnected."""
        self._shutdown()

    def _shutdown(self):
        """Stop sending to the page and end any training run quietly.
        The worker sees the stop flag at its next step and exits."""
        self._closed = True
        if self.trainer:
            self.trainer.stop()

    def log(self, text, error=False):
        ts = time.strftime("%H:%M:%S")
        color = ft.Colors.RED_700 if error else TEXT_COLOR

        def _append():
            self.status.controls.append(
                ft.Text(f"[{ts}] {text}", size=12, color=color))
            if len(self.status.controls) > 400:
                del self.status.controls[:100]
        self._ui(_append)

    def log_applied(self, msg, error=False):
        self.log(msg, error=error)

    def _log_budget(self):
        """One line with the best-aligned link budget, so the margin can
        be checked by hand (tutorial Part 4)."""
        b = self.env.best_aligned_budget(include_tx_offset=True)
        m = b["margin_db"]
        self.log(f"Link budget, RX perfectly aligned: Pt {b['tx_power_dbm']:.1f}"
                 f" + Gt {b['tx_gain_dbi']:.1f} + Gr {b['rx_gain_dbi']:.1f}"
                 f" − FSPL {b['fspl_db']:.1f} ({b['distance_m']:.1f} m, "
                 f"{b['freq_ghz']:g} GHz) = Pr {b['pr_dbm']:.1f} dBm, "
                 f"margin {m:+.1f} dB"
                 + ("" if m >= 0 else " (the link can't close)"),
                 error=m < 0)

    def on_rl_applied(self, msg, error=False):
        self.log(msg, error=error)
        if error or self.running:
            return
        # frequency is the one RL Options value in the link budget
        self.env.link.freq_ghz = self.tab_rl.values()["freq_ghz"]
        self._log_budget()

    def _refuse_if_running(self, what):
        """Log and return True if a run is active. Changing the env or
        the Q-table from the UI thread while the worker steps it is a
        race (e.g. unlocking an axis changes n_actions mid-episode)."""
        if self.running:
            self.log(f"Stop the run before {what}.", error=True)
            return True
        return False

    # ---------------- pattern handlers ----------------

    def _node(self, key):
        return self.tx if key == "tx" else self.rx

    def refresh_pattern_previews(self):
        """Update both polar preview images in the Patterns tab."""
        # render first (slow matplotlib work), then swap the images in
        # one quick UI update
        updates = []
        for key, img, status, color, name in (
                ("tx", self.tab_pat.tx_img, self.tab_pat.tx_status,
                 "tab:blue", "TX"),
                ("rx", self.tab_pat.rx_img, self.tab_pat.rx_status,
                 "tab:orange", "RX")):
            ant = self._node(key)
            if ant.pattern is not None:
                png = render_pattern_png(ant.pattern, name, color=color,
                                         width_px=560, height_px=290)
                text = f"{name}: {ant.pattern.summary()}"
            else:
                png = render_cone_placeholder_png(
                    name, ant.hpbw, color=color,
                    width_px=560, height_px=290)
                text = f"{name}: ideal cone (HPBW {ant.hpbw:.0f}°)"
            updates.append((img, png, status, text))

        def _do():
            for img, png, status, text in updates:
                img.src = png
                status.value = text
        self._ui(_do)

    def on_load_pattern(self, key):
        """Open the native picker (async) and load the chosen CSV."""
        if self._refuse_if_running("loading a pattern"):
            return
        self._loop = self.page.loop

        async def _pick():
            try:
                files = await self.file_picker.pick_files(
                    dialog_title=f"Choose {key.upper()} pattern CSV",
                    allowed_extensions=["csv"], allow_multiple=False,
                    with_data=True)
                if not files:
                    return
                if self.running:   # a run may have started while picking
                    self.log("Run started — pattern not applied.",
                             error=True)
                    return
                try:
                    data = _picked_bytes(files[0])
                except OSError as ex:
                    self.log(f"{key.upper()} pattern load failed: {ex}",
                             error=True)
                    return
                self.load_pattern_from(key, data, files[0].name)
            finally:
                if not self.running:
                    self._loop = None

        self.page.run_task(_pick)

    def load_pattern_from(self, key, data, name):
        """Apply a pattern CSV (raw bytes) to node `key` ("tx"/"rx")."""
        try:
            pat = RadiationPattern.from_csv_bytes(data, source=name)
        except ValueError as ex:
            self.log(f"{key.upper()} pattern load failed: {ex}", error=True)
            return
        ant = self._node(key)
        if self._sens_before_patterns is None:
            self._sens_before_patterns = self.rx.sensitivity_dbm
        ant.set_pattern(pat)
        self.log(f"{key.upper()} pattern loaded — {pat.summary()}")
        # a real pattern's gain level rarely matches the default
        # sensitivity; recalibrate so the link can still close
        if self._calibrate("auto-set") and not self.env.link_feasible():
            self.log("Warning: link still infeasible with this pattern — "
                     "check geometry / TX power.", error=True)
        # pattern changes the gain landscape → existing Q-table stale
        if self.trainer is not None:
            self.trainer = None
            self.log("Pattern changed — Q-table will reset on next Start.")
        self._log_budget()
        self.env.reset()
        self.refresh_pattern_previews()
        self.refresh_plot()

    def _calibrate(self, verb):
        """Set RX sensitivity the Patterns-tab margin below the best-
        aligned power. Returns False (sensitivity unchanged) if the
        margin field is invalid."""
        try:
            margin = float(self.tab_pat.f_cal_margin.value)
        except (TypeError, ValueError):
            margin = float("nan")
        problems = validate_calibration_margin(margin)
        if problems:
            self.log("RX sensitivity not changed: " + "; ".join(problems),
                     error=True)
            return False
        sens, best = self.env.auto_calibrate_sensitivity(margin)
        self.tab_rx.f_rf.value = str(sens)
        self.log(f"RX sensitivity {verb} to {sens} dBm ({margin:g} dB "
                 f"below best-aligned Pr {best:.1f} dBm)")
        return True

    def on_recalibrate(self, e=None):
        """Recalibrate RX sensitivity with the current margin, for the
        antennas as they are now (patterns or cones)."""
        if self._refuse_if_running("recalibrating"):
            return
        if self._calibrate("re-calibrated"):
            self._log_budget()
            self.refresh_plot()

    def on_clear_pattern(self, key):
        if self._refuse_if_running("reverting a pattern"):
            return
        ant = self._node(key)
        if ant.pattern is None:
            self.log(f"{key.upper()} already using the ideal cone.")
            return
        ant.set_pattern(None)
        self.log(f"{key.upper()} reverted to the ideal cone.")
        # undo the sensitivity auto-calibration that loading did, or the
        # cone link keeps a pattern-sized margin and becomes trivial
        if self.tx.pattern is None and self.rx.pattern is None:
            if self._sens_before_patterns is not None:
                self.rx.sensitivity_dbm = self._sens_before_patterns
                self._sens_before_patterns = None
                self.log(f"RX sensitivity restored to "
                         f"{self.rx.sensitivity_dbm} dBm")
        else:
            self._calibrate("re-calibrated")
        self.tab_rx.f_rf.value = str(self.rx.sensitivity_dbm)
        if self.trainer is not None:
            self.trainer = None
            self.log("Pattern changed — Q-table will reset on next Start.")
        self._log_budget()
        self.env.reset()
        self.refresh_pattern_previews()
        self.refresh_plot()

    def on_node_applied(self, msg, error=False):
        self.log(msg, error=error)
        if not error:
            self.env._refresh_ranges()
            self._log_budget()
            self.env.reset()
            self.refresh_pattern_previews()
            self.refresh_plot()

    def on_experiment_applied(self, msg, error=False):
        self.log(msg, error=error)
        if error:
            return
        ev = self.tab_exp.values()
        self.env.scenario = ev["scenario"]
        self.env.set_sensing(ev["sensing"])
        self.env.set_tx_aim_offset(ev["tx_aim_offset_deg"])
        self.env.drift_period = ev["drift_period"]
        self.env.drift_deg = ev["drift_deg"]
        self.env.drift_mode = ev["drift_mode"]
        # a config change may invalidate the current Q-table
        if self.trainer is not None and not self.trainer.matches(self.env):
            self.trainer = None
            self.log("Experiment changed — Q-table will reset on next Start.")
        self._log_budget()             # the TX offset changes the margin
        self.env.reset()
        self.refresh_plot()

    Q_PATH = "q_tables.npz"     # default file name offered in dialogs

    def on_save_q(self, e=None):
        if self.trainer is None:
            self.log("Nothing to save yet — train first.", error=True)
            return
        self._loop = self.page.loop

        async def _save():
            try:
                data = self.trainer.to_bytes()
                # src_bytes is required in a browser (it becomes the
                # download). On desktop, newer Flet writes it to the
                # chosen path itself and 0.85 only returns the path, so
                # we also write it there; same bytes either way.
                path = await self.file_picker.save_file(
                    dialog_title="Save Q-table", file_name=self.Q_PATH,
                    allowed_extensions=["npz"], src_bytes=data)
                if self.page.web:
                    self.log(f"Q-table downloaded as {path or self.Q_PATH} "
                             f"(episode {self.trainer.episode})")
                    return
                if not path:
                    return              # dialog cancelled
                try:
                    with open(path, "wb") as f:
                        f.write(data)
                except OSError as ex:
                    self.log(f"Save failed: {ex}", error=True)
                    return
                self.log(f"Q-table saved to {path} "
                         f"(episode {self.trainer.episode})")
            finally:
                if not self.running:
                    self._loop = None

        self.page.run_task(_save)

    def on_export_run(self, e=None):
        from rl.export import export_run
        if self.trainer is None or not self.trainer.episode_log:
            self.log("Nothing to export yet — run training first.",
                     error=True)
            return
        try:
            folder = export_run(self)
        except (ValueError, OSError) as ex:
            self.log(f"Export failed: {ex}", error=True)
            return
        import os
        n_ep = len(self.trainer.episode_log)
        n_st = len(self.trainer.step_log)
        self.log(f"Exported {n_ep} episodes + {n_st} step rows to "
                 f"{os.path.relpath(folder)}  "
                 f"(episodes.csv, steps.csv, run_config.json, "
                 f"learning_curve.png, final_scene.png)")

    def on_load_q(self, e=None):
        if self._refuse_if_running("loading a Q-table"):
            return
        self._loop = self.page.loop

        async def _pick():
            try:
                files = await self.file_picker.pick_files(
                    dialog_title="Load Q-table", allowed_extensions=["npz"],
                    allow_multiple=False, with_data=True)
                if not files:
                    return
                if self.running:
                    self.log("Run started — Q-table not loaded.", error=True)
                    return
                try:
                    data = _picked_bytes(files[0])
                except OSError as ex:
                    self.log(f"Load failed: {ex}", error=True)
                    return
                self.load_q_from(data, name=files[0].name)
            finally:
                if not self.running:
                    self._loop = None

        self.page.run_task(_pick)

    def load_q_from(self, source, name=None):
        """Load a saved Q-table (path or raw .npz bytes) into a trainer
        for the current settings."""
        name = name or source
        try:
            v = self.tab_rl.values()
            self._ensure_trainer(v)
            self.trainer.load(source)
            self.log(f"Q-table loaded from {name} "
                     f"(episode {self.trainer.episode}, "
                     f"ε={self.trainer.rx_agent.epsilon:.3f})")
        except (ValueError, KeyError, OSError) as ex:
            self.log(f"Load failed: {ex}", error=True)

    def _ensure_trainer(self, v):
        """Create the trainer, or rebuild it if the state/action space
        changed (step size, movement limits, scenario, or sensing mode)."""
        ev = self.tab_exp.values()
        self.env.scenario = ev["scenario"]
        self.env.set_sensing(ev["sensing"])
        self.env.set_tx_aim_offset(ev["tx_aim_offset_deg"])
        self.env.drift_period = ev["drift_period"]
        self.env.drift_deg = ev["drift_deg"]
        self.env.drift_mode = ev["drift_mode"]
        self.env.set_step_deg(v["step_deg"])
        self.env.set_lin_step(v["lin_step"])
        self.env.link.freq_ghz = v["freq_ghz"]
        self.env._refresh_ranges()
        if self.trainer is not None and not self.trainer.matches(self.env):
            self.log("State/action space changed — Q-table reset.")
            self.trainer = None
        seed = v.get("seed")
        if (self.trainer is not None and seed is not None
                and seed != self.trainer.seed):
            # the seed only means something from the start of a table
            self.log(f"Seed changed to {seed} — new Q-table.")
            self.trainer = None
        if self.trainer is None:
            self.trainer = Trainer(self.env, alpha=v["alpha"],
                                   gamma=v["gamma"], epsilon=v["epsilon"],
                                   epsilon_decay=v["epsilon_decay"],
                                   max_steps=v["max_steps"], seed=seed)
            self._eps_field = v["epsilon"]
            self.log(f"New Q-table {self.trainer.rx_agent.Q.shape}, "
                     f"seed {self.trainer.seed}")
        else:
            self.trainer.max_steps = v["max_steps"]
            ag = self.trainer.rx_agent
            ag.alpha, ag.gamma = v["alpha"], v["gamma"]
            ag.epsilon_decay = v["epsilon_decay"]
            # the agent's epsilon decays during training; only override
            # it when the user has actually edited the field
            if v["epsilon"] != self._eps_field:
                ag.epsilon = v["epsilon"]
                self._eps_field = v["epsilon"]
                self.log(f"Exploration reset to ε={ag.epsilon:.3f}")

    def refresh_plot(self, episode=None, step=None):
        """Render the scene and show it.

        Called from the training thread. If the UI hasn't shown the
        previous frame yet, the new one simply replaces it, so frames
        never queue up behind a slow window: the screen always jumps to
        the latest state instead of replaying a backlog."""
        if self._closed:
            return              # nobody to show it to
        eps = self.trainer.rx_agent.epsilon if self.trainer else None
        png = self.renderer.render_png(episode=episode, step=step,
                                       epsilon=eps)
        # orientation as drawn in this frame (the worker moves on)
        orient = (self.rx.pan, self.rx.tilt, self.tx.pan, self.tx.tilt)
        with self._frame_lock:
            already_scheduled = self._pending_frame is not None
            self._pending_frame = png
            self._pending_orient = orient
        if not already_scheduled:
            self._ui(self._show_pending_frame)

    def _show_pending_frame(self):
        with self._frame_lock:
            png, self._pending_frame = self._pending_frame, None
            orient = getattr(self, "_pending_orient", None)
        if png is not None:
            self.img.src = png
            if orient is not None:
                self.tab_rx.show_orientation(orient[0], orient[1])
                self.tab_tx.show_orientation(orient[2], orient[3])

    # ---------------- button handlers ----------------

    def on_start(self, e=None):
        if self.running:
            return
        try:
            v = self.tab_rl.values()
            ev = self.tab_exp.values()
        except ValueError:
            self.log("Settings contain an invalid number", error=True)
            return
        problems = validate_rl(v) + validate_experiment(ev)
        if problems:
            self.log("Can't start: " + "; ".join(problems), error=True)
            return
        self._ensure_trainer(v)
        if not self.env.link_feasible():
            best = self.env.best_aligned_power_dbm(include_tx_offset=True)
            self.log(f"Warning: the link can't close even with the RX "
                     f"perfectly aligned (best Pr {best:.1f} dBm < "
                     f"sensitivity {self.rx.sensitivity_dbm:.1f} dBm). "
                     "Reduce the TX pan offset or distance, or raise TX "
                     "power / lower sensitivity.", error=True)
        # what this run actually used, for Export run
        self.run_settings = {"rl": dict(v), "exp": self.tab_exp.values()}
        mode = "greedy demo" if v["greedy"] else "training"
        self.log(f"Starting {mode}: {v['episodes']} episodes ...")
        self.running = True
        self.btn_start.disabled = True
        self.btn_stop.disabled = False
        self.page.update()  # main thread: flush button state directly
        # capture the page's event loop so the worker thread can marshal
        # UI updates back onto it (see _ui)
        self._loop = self.page.loop
        # a deliberate Start: drop any stale stop request (e.g. a Stop
        # click that landed just as the previous run finished)
        self.trainer.clear_stop()
        self.page.run_thread(self._run_loop, v)

    def _run_loop(self, v):
        def on_step(ep, st):
            if self._closed:
                return          # window gone; _shutdown() asked to stop
            self.refresh_plot(episode=ep, step=st)
            if v["delay_s"] > 0:
                time.sleep(v["delay_s"])

        def on_episode(ep, steps, success):
            # a demo is short and every episode matters, so log them all;
            # in training, log successes and every 10th episode
            if not (v["greedy"] or success or ep % 10 == 0):
                return
            eps = self.trainer.rx_agent.epsilon
            if self.env.scenario == "track":
                # track episodes always run full length: what matters is
                # how much of the time the link stayed up
                up = self.trainer.episode_log[-1]["link_uptime"]
                tag = "held" if success else "lost"
                # round down, so 69.6% shows as 69% and never looks like
                # it reached the 70% success threshold
                pct = int(up * 100 + 1e-9)
                self.log(f"Episode {ep}: link {tag}, up {pct}% of "
                         f"{steps} steps (ε={eps:.3f})")
            else:
                tag = "link up" if success else "no link"
                unit = "step" if steps == 1 else "steps"
                self.log(f"Episode {ep}: {tag} in {steps} {unit} "
                         f"(ε={eps:.3f})")

        try:
            stopped = self.trainer.run(v["episodes"], greedy=v["greedy"],
                                       on_step=on_step,
                                       on_episode=on_episode,
                                       render_every=v["render_every"])
            self.log("Stopped." if stopped else "Run complete.")
        finally:
            self.running = False
            self.btn_start.disabled = False
            self.btn_stop.disabled = True
            self._flush_buttons()
            if self._clear_pending:
                self._clear_pending = False
                self._do_clear()
            self.refresh_plot()
            self._loop = None

    def _flush_buttons(self):
        def _noop():
            pass
        # the disabled flags are already set on the control objects;
        # marshalling a flush ships them to the client
        self._ui(_noop)

    def on_stop(self, e=None):
        if self.trainer:
            self.trainer.stop()
        self.log("Stopping ...")

    def on_clear(self, e=None):
        if self.running:
            # resetting the Q-table while the worker is mid-update is a
            # race; stop first and let the worker run the clear on exit
            self._clear_pending = True
            self.on_stop(e)
            return
        self._do_clear()
        self.refresh_plot()

    def _do_clear(self):
        # drop the trainer entirely so the next Start rebuilds it from
        # the current settings (including epsilon and a fresh seed)
        self.trainer = None
        self.run_settings = None
        self.env.reset()
        self._ui(self.status.controls.clear)
        self.log("Cleared: Q-table reset, RX orientation re-randomized.")


def run(page: ft.Page):
    App(page)
