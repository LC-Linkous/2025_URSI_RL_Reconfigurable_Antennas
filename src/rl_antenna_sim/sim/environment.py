##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'sim/environment.py'
#   Single-learner antenna-alignment environment for Q-learning.
#   The RX is the learning node; the TX is a (non-learning) source.
#   Two scenarios:
#     "search" : TX fixed, RX starts random and must find/point at it.
#     "track"  : both start aligned and the TX drifts every N steps.
#                drift_mode chooses what drifts:
#                  "beam"     - the TX rotates in place. The RX's best
#                               pointing never changes; only the link
#                               margin fluctuates (hold alignment).
#                  "position" - the TX moves on a sphere around the RX
#                               (and keeps aiming at it), so the RX's
#                               best pointing moves and it must re-point.
#   Three sensing modes for the RX state:
#     "error"          : RX observes its true signed pointing error
#                        (fast, but privileged — it effectively knows
#                        where the TX is).
#     "encoder"        : RX observes only its OWN absolute pan/tilt
#                        (what a positioner reads from its encoders) and
#                        learns, purely from the received-power reward,
#                        which pose yields a link. Blind discovery of one
#                        fixed geometry.
#     "encoder_signal" : encoder pose plus a coarse link-margin bin, so
#                        the RX can tell "lost the link" from "have it"
#                        at the same pose (needed when the TX moves).
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import numpy as np
from sim.antenna import Antenna
from sim.link_budget import LinkBudget, antenna_gain_toward

N_DIST_BINS = 8     # distance resolution (only used when RX can move)

# link-margin bin edges (dB) for "encoder_signal": <-20, -20..-10,
# -10..-3, -3..0, >=0 (link up). Coarse on purpose: a received-power
# reading is something a real receiver has, but every extra bin
# multiplies the table size.
MARGIN_EDGES_DB = (-20.0, -10.0, -3.0, 0.0)

SENSING_MODES = ("error", "encoder", "encoder_signal")
BLIND_SENSING = ("encoder", "encoder_signal")


def _wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


class AntennaControl:
    """Wraps the learning antenna (RX) as a small discrete MDP.

    Actions: pan -/+ step, tilt -/+ step, hold, plus a -/+ translate
             step for every unlocked linear axis.

    The state depends on `sensing`:
      "error"          -> (pan_error_bin, tilt_error_bin, dist_bin)
                          signed error to the target; privileged.
      "encoder"        -> (pan_bin, tilt_bin, dist_bin)
                          the antenna's OWN absolute pan/tilt. No target
                          direction is ever exposed.
      "encoder_signal" -> (pan_bin, tilt_bin, dist_bin, margin_bin)
                          as encoder, plus a coarse link-margin reading.

    Angle bins are sized to the range the quantity can actually take:
    absolute angles use the node's pan/tilt limits; errors use the
    reachable error range. A full-circle pan (or pan error) is periodic,
    so -180 and +180 fall in the same bin.
    """

    def __init__(self, antenna: Antenna, step_deg=5.0, lin_step=1.0,
                 sensing="error"):
        self.antenna = antenna
        self.step_deg = float(step_deg)
        self.lin_step = float(lin_step)
        self.sensing = sensing
        self.target_pos = None       # TX live position (set by env)
        self.dist_range = (1.0, 50.0)
        # callable -> received power (dBm); set by the env. Used by
        # "encoder_signal" when state() is called without a reading.
        self.power_fn = None

    # ---- action space ----

    def actions(self):
        acts = [("pan", -1), ("pan", +1), ("tilt", -1), ("tilt", +1),
                ("hold", 0)]
        for ax in self.antenna.movable_axes():
            acts.append(("move", (ax, -1)))
            acts.append(("move", (ax, +1)))
        return acts

    @property
    def n_actions(self):
        return len(self.actions())

    def apply(self, action):
        kind, arg = self.actions()[action]
        if kind == "pan":
            self.antenna.rotate(d_pan=arg * self.step_deg)
        elif kind == "tilt":
            self.antenna.rotate(d_tilt=arg * self.step_deg)
        elif kind == "move":
            ax, sign = arg
            delta = [0.0, 0.0, 0.0]
            delta[ax] = sign * self.lin_step
            self.antenna.move(*delta)
        # hold: no-op

    # ---- geometry / power helpers ----

    def _required_angles(self):
        """Pan/tilt that point the boresight exactly at the target."""
        v = np.asarray(self.target_pos, dtype=float) - self.antenna.position
        d = v / np.linalg.norm(v)
        t_star = np.degrees(np.arcsin(np.clip(d[2], -1.0, 1.0)))
        p_star = np.degrees(np.arctan2(-d[0], d[1]))
        return p_star, t_star

    def errors(self):
        p_star, t_star = self._required_angles()
        return (_wrap180(self.antenna.pan - p_star),
                _wrap180(self.antenna.tilt - t_star))

    def error(self):
        """Total off-axis angle (deg) between boresight and target."""
        return self.antenna.pointing_error_to(self.target_pos)

    def aligned(self):
        return self.antenna.illuminates(self.target_pos)

    def distance(self):
        return float(np.linalg.norm(
            np.asarray(self.target_pos, dtype=float) - self.antenna.position))

    # ---- state space ----

    @property
    def n_dist_bins(self):
        return N_DIST_BINS if self.antenna.movable_axes() else 1

    @property
    def state_shape(self):
        shape = (self._axis_spec("pan")[1], self._axis_spec("tilt")[1],
                 self.n_dist_bins)
        if self.sensing == "encoder_signal":
            shape += (len(MARGIN_EDGES_DB) + 1,)
        return shape

    def _axis_spec(self, axis):
        """(lo, n_bins, periodic) for the pan or tilt state dimension."""
        a = self.antenna
        if axis == "pan":
            lo, hi = a.pan_limits
            if self.sensing == "error" or hi - lo >= 360.0:
                # the error always wraps; a full-circle pan wraps too
                return -180.0, max(1, int(round(360.0 / self.step_deg))), True
        else:
            lo, hi = a.tilt_limits
            if self.sensing == "error":
                # error = tilt - required_tilt, required_tilt in [-90, 90]
                lo, hi = max(lo - 90.0, -180.0), min(hi + 90.0, 180.0)
        n = int(round((hi - lo) / self.step_deg)) + 1
        return float(lo), max(1, n), False

    def _ang_bin(self, value, axis):
        lo, n, periodic = self._axis_spec(axis)
        if periodic:
            width = 360.0 / n
            return int(round((_wrap180(value) + 180.0) / width)) % n
        return int(np.clip(round((value - lo) / self.step_deg), 0, n - 1))

    def _margin_bin(self, power_dbm):
        margin = power_dbm - self.antenna.sensitivity_dbm
        return int(np.digitize(margin, MARGIN_EDGES_DB))

    def _dist_bin(self):
        if self.n_dist_bins == 1:
            return 0
        lo, hi = self.dist_range
        frac = (self.distance() - lo) / max(hi - lo, 1e-9)
        return int(np.clip(frac * self.n_dist_bins, 0, self.n_dist_bins - 1))

    def state(self, power_dbm=None):
        if self.sensing in BLIND_SENSING:
            # the antenna's own absolute pan/tilt — no target info
            pa, ta = self.antenna.pan, self.antenna.tilt
        else:  # "error": signed error toward the (known) target
            pa, ta = self.errors()
        s = (self._ang_bin(pa, "pan"), self._ang_bin(ta, "tilt"),
             self._dist_bin())
        if self.sensing == "encoder_signal":
            if power_dbm is None:
                power_dbm = self.power_fn()
            s += (self._margin_bin(power_dbm),)
        return s


class AlignmentEnv:
    """RX learns to align to the TX. TX is a non-learning source whose
    behavior is set by the scenario."""

    GEOM_SHAPING = 0.5
    TIME_PENALTY = 0.05
    LINK_BONUS = 10.0

    def __init__(self, tx: Antenna, rx: Antenna, step_deg=5.0, lin_step=1.0,
                 freq_ghz=5.8, sensing="error", scenario="search",
                 tx_points_at_rx=True, tx_misaim_deg=6.0,
                 drift_period=25, drift_deg=8.0, drift_mode="beam",
                 seed=None):
        self.tx = tx
        self.rx = rx
        self.link = LinkBudget(freq_ghz)
        self.scenario = scenario          # "search" or "track"
        self.tx_points_at_rx = tx_points_at_rx
        self.tx_misaim_deg = float(tx_misaim_deg)
        self.calibration_margin_db = None   # set when auto-calibrated
        self.drift_period = int(drift_period)
        self.drift_deg = float(drift_deg)
        self.drift_mode = drift_mode      # "beam" or "position"
        # accumulated position drift: TX bearing seen from the RX home,
        # as (azimuth, elevation) offsets in degrees from the base layout
        self._drift_offset = np.zeros(2)
        self.rx_ctl = AntennaControl(rx, step_deg, lin_step, sensing=sensing)
        self.rx_ctl.target_pos = self.tx.position
        self.rx_ctl.power_fn = self.received_power_dbm
        self.rng = np.random.default_rng(seed)
        self._step_in_episode = 0
        self._refresh_ranges()

    # ---- config plumbing ----

    def set_step_deg(self, step_deg):
        self.rx_ctl.step_deg = float(step_deg)

    def set_lin_step(self, lin_step):
        self.rx_ctl.lin_step = float(lin_step)

    def set_sensing(self, sensing):
        if sensing not in SENSING_MODES:
            raise ValueError(f"unknown sensing mode {sensing!r}")
        self.rx_ctl.sensing = sensing

    def reseed(self, seed):
        """Restart the env's RNG (episode starts, TX drift) from seed."""
        self.rng = np.random.default_rng(seed)

    def config_signature(self):
        """Everything that changes what a Q-table's states and actions
        MEAN, not just its shape. Error and encoder sensing share a
        shape but encode different quantities in the same bins, so a
        shape check alone can't tell them apart."""
        return {
            "sensing": self.rx_ctl.sensing,
            "scenario": self.scenario,
            "drift_mode": self.drift_mode if self.scenario == "track"
            else None,
            "step_deg": float(self.rx_ctl.step_deg),
            "lin_step": float(self.rx_ctl.lin_step),
            "movable_axes": list(self.rx.movable_axes()),
            # limits set where the absolute-angle bins sit
            "pan_limits": [float(v) for v in self.rx.pan_limits],
            "tilt_limits": [float(v) for v in self.rx.tilt_limits],
        }

    def _refresh_ranges(self):
        self.rx_ctl.target_pos = self.tx.position
        base_d = float(np.linalg.norm(self.rx.base_position -
                                      self.tx.base_position))
        travel = sum(self.rx.linear_limits)
        self.rx_ctl.dist_range = (max(0.5, base_d - travel),
                                  base_d + travel + 1e-6)

    def _aim_tx_at_rx(self, offset_deg=0.0):
        v = self.rx.position - self.tx.position
        d = v / np.linalg.norm(v)
        self.tx.tilt = float(np.degrees(np.arcsin(np.clip(d[2], -1, 1))))
        self.tx.pan = float(np.degrees(np.arctan2(-d[0], d[1])))
        if offset_deg:
            # nudge the TX off perfect aim by a fixed amount — still
            # generally toward RX, but the RX must point more precisely
            # to stay inside the (now off-center) overlap
            self.tx.pan += offset_deg

    # ---- episode lifecycle ----

    def reset(self):
        self._step_in_episode = 0
        self._drift_offset[:] = 0.0
        self.rx.position[:] = self.rx.base_position
        self.tx.position[:] = self.tx.base_position

        # TX aim: dead-on, or a fixed offset that makes alignment tighter
        tx_off = 0.0 if self.tx_points_at_rx else self.tx_misaim_deg
        self._aim_tx_at_rx(tx_off)

        if self.scenario == "track":
            # both start aligned; RX is then perturbed off true so it has
            # to settle, and the TX will drift during the episode
            rx_p, rx_t = self.rx_ctl._required_angles()
            self.rx.pan = rx_p + float(self.rng.uniform(-self.drift_deg,
                                                        self.drift_deg))
            self.rx.tilt = rx_t + float(self.rng.uniform(-self.drift_deg,
                                                         self.drift_deg))
        else:  # "search": RX starts pointed somewhere random
            self.rx.randomize_orientation(self.rng)

        self._refresh_ranges()
        return self.rx_ctl.state(self.received_power_dbm())

    def _maybe_drift_tx(self):
        """In the track scenario, nudge the TX every drift_period steps.
        The RX is NOT told — it only sees the resulting power drop and
        must re-align by climbing the signal back up. The drift is a
        random walk bounded near 'pointing at RX' so the link always
        stays recoverable (an unbounded walk would eventually point the
        TX beam completely away and make the link impossible)."""
        if self.scenario != "track" or self.drift_period <= 0:
            return False
        if self._step_in_episode > 0 and \
                self._step_in_episode % self.drift_period == 0:
            if self.drift_mode == "position":
                self._drift_tx_position()
                return True
            self.tx.rotate(
                d_pan=float(self.rng.uniform(-self.drift_deg, self.drift_deg)),
                d_tilt=float(self.rng.uniform(-self.drift_deg * 0.5,
                                              self.drift_deg * 0.5)))
            # keep the TX within a bounded cone of its ideal aim at RX
            ideal_p = self._ideal_tx_pan()
            cap = 2.0 * self.drift_deg
            self.tx.pan = ideal_p + float(np.clip(
                _wrap180(self.tx.pan - ideal_p), -cap, cap))
            return True
        return False

    def _drift_tx_position(self):
        """Move the TX along a sphere centred on the RX home position.

        The TX keeps its distance (so the link budget stays comparable
        to the beam mode) and keeps aiming at the RX, so only the RX
        has work to do: the bearing it must point along has changed by
        up to drift_deg in azimuth (half that in elevation) per event.
        Accumulated drift is capped at 2*drift_deg from the starting
        bearing, mirroring the beam-mode bound, so episodes stay
        recoverable and the TX doesn't wander out of the tilt range."""
        step = np.array([
            self.rng.uniform(-self.drift_deg, self.drift_deg),
            self.rng.uniform(-self.drift_deg * 0.5, self.drift_deg * 0.5)])
        cap = 2.0 * self.drift_deg
        self._drift_offset = np.clip(self._drift_offset + step,
                                     [-cap, -cap * 0.5], [cap, cap * 0.5])
        v0 = self.tx.base_position - self.rx.base_position
        r = float(np.linalg.norm(v0))
        az = np.arctan2(v0[1], v0[0]) + np.radians(self._drift_offset[0])
        el = np.arcsin(np.clip(v0[2] / r, -1, 1)) + \
            np.radians(self._drift_offset[1])
        el = np.clip(el, -np.pi / 2 + 1e-3, np.pi / 2 - 1e-3)
        self.tx.position[:] = self.rx.base_position + r * np.array(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        tx_off = 0.0 if self.tx_points_at_rx else self.tx_misaim_deg
        self._aim_tx_at_rx(tx_off)

    def _ideal_tx_pan(self):
        v = self.rx.position - self.tx.position
        d = v / np.linalg.norm(v)
        return float(np.degrees(np.arctan2(-d[0], d[1])))

    # ---- reward ----

    def _snapshot(self):
        ctl = self.rx_ctl
        return {
            "gain": antenna_gain_toward(ctl.antenna, self.tx.position),
            "err": ctl.error(),
            "fspl": self.link.fspl_db(ctl.distance()),
            "power": self.received_power_dbm(),
        }

    def _reward(self, prev, link_up):
        ctl = self.rx_ctl
        now = self._snapshot()
        if ctl.sensing in BLIND_SENSING:
            # blind mode: reward only what the agent can perceive — an
            # increase in received power — plus the link bonus. No
            # angle/error terms, so nothing leaks the target direction.
            r = (now["power"] - prev["power"]) * 0.5
            r -= self.TIME_PENALTY
            if link_up:
                r += self.LINK_BONUS
            return r
        r = (now["gain"] - prev["gain"])
        r += (prev["fspl"] - now["fspl"])
        r += self.GEOM_SHAPING * (prev["err"] - now["err"]) / ctl.step_deg
        r -= self.TIME_PENALTY
        if link_up:
            r += self.LINK_BONUS
        return r

    def step(self, rx_action):
        prev = self._snapshot()
        self.rx_ctl.apply(rx_action)
        self._step_in_episode += 1
        drifted = self._maybe_drift_tx()
        self._refresh_ranges()

        power = self.received_power_dbm()
        done = self.link_up()
        reward = self._reward(prev, done)
        next_state = self.rx_ctl.state(power)
        info = {"drifted": drifted, "power_dbm": power, "link_up": done}
        return next_state, reward, done, info

    # ---- link status ----

    # default margin below the best-aligned power when calibrating RX
    # sensitivity for a loaded pattern (Patterns tab can override)
    DEFAULT_CALIBRATION_MARGIN_DB = 6.0

    @property
    def tx_aim_offset_deg(self):
        """TX pan offset from pointing straight at the RX (0 = exact)."""
        return 0.0 if self.tx_points_at_rx else float(self.tx_misaim_deg)

    def set_tx_aim_offset(self, deg):
        """Aim the TX `deg` degrees off the RX in pan; 0 = straight at it.
        Takes effect at the next reset()."""
        deg = float(deg)
        self.tx_points_at_rx = (deg == 0.0)
        if deg != 0.0:
            self.tx_misaim_deg = deg

    def auto_calibrate_sensitivity(self, margin_db=None):
        """Set the RX sensitivity a fixed margin below the best-aligned
        received power for the current antennas/patterns, so a freshly
        loaded pattern (which may have very different peak gain than the
        analytic cone) still yields a closeable link. Returns the new
        sensitivity and the best-aligned Pr for display.

        margin_db defaults to DEFAULT_CALIBRATION_MARGIN_DB; the value
        used is kept in self.calibration_margin_db for run exports."""
        if margin_db is None:
            margin_db = self.DEFAULT_CALIBRATION_MARGIN_DB
        self.calibration_margin_db = float(margin_db)
        best = self.best_aligned_power_dbm()
        self.rx.sensitivity_dbm = round(best - margin_db, 1)
        return self.rx.sensitivity_dbm, best

    def best_aligned_power_dbm(self, include_tx_offset=False):
        """Received power with both nodes at home and pointed exactly at
        each other (pan AND tilt). Node state is restored afterwards.

        With include_tx_offset=True the TX keeps its configured pan
        offset (see set_tx_aim_offset), i.e. the best the RX can do in
        the experiment as set up. Calibration uses the default (False),
        so the margin is always relative to perfect alignment."""
        return float(self.best_aligned_budget(include_tx_offset)["pr_dbm"])

    def best_aligned_budget(self, include_tx_offset=False):
        """The full link-budget breakdown (LinkBudget.budget) for the
        best-aligned link described in best_aligned_power_dbm()."""
        save = (self.tx.pan, self.tx.tilt, self.rx.pan, self.rx.tilt,
                self.tx.position.copy(), self.rx.position.copy())
        try:
            self.tx.position[:] = self.tx.base_position
            self.rx.position[:] = self.rx.base_position
            self._refresh_ranges()
            self._aim_tx_at_rx(self.tx_aim_offset_deg
                               if include_tx_offset else 0.0)
            self.rx.pan, self.rx.tilt = self.rx_ctl._required_angles()
            b = self.link.budget(self.tx, self.rx)
            b["tx_power_dbm"] = float(self.tx.tx_power_dbm)
            b["freq_ghz"] = float(self.link.freq_ghz)
            return b
        finally:
            (self.tx.pan, self.tx.tilt, self.rx.pan, self.rx.tilt,
             txp, rxp) = save
            self.tx.position[:] = txp
            self.rx.position[:] = rxp
            self._refresh_ranges()

    def link_feasible(self):
        """True if the RX can close the link at all: the best it can do,
        with the TX at its configured offset, clears sensitivity (given
        current geometry, powers, and patterns)."""
        return (self.best_aligned_power_dbm(include_tx_offset=True)
                >= self.rx.sensitivity_dbm)

    def received_power_dbm(self):
        return self.link.received_power_dbm(self.tx, self.rx)

    def link_up(self):
        return self.received_power_dbm() >= self.rx.sensitivity_dbm

    def status(self):
        b = self.link.budget(self.tx, self.rx)
        b["tx_error"] = b.pop("tx_error_deg")
        b["rx_error"] = b.pop("rx_error_deg")
        b["rx_aligned"] = self.rx_ctl.aligned()
        b["tx_aligned"] = self.tx.illuminates(self.rx.position)
        b["scenario"] = self.scenario
        b["drift_mode"] = self.drift_mode
        b["sensing"] = self.rx_ctl.sensing
        return b
