##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'sim/environment.py'
#   Single-learner antenna-alignment environment for Q-learning.
#   The RX is the learning node; the TX is a (non-learning) source.
#   Two scenarios:
#     "search" : TX fixed, RX starts random and must find/point at it.
#     "track"  : both start aligned; the TX drifts a little now and
#                then, and the RX must notice (via dropped signal) and
#                re-align.
#   Two sensing modes for the RX state:
#     "error"   : RX observes its true signed pointing error (fast, but
#                 privileged — it effectively knows where the TX is).
#     "encoder" : RX observes only its OWN absolute pan/tilt (which any
#                 real positioner reads from its encoders) and learns,
#                 purely from received-signal-power reward, which pose
#                 yields a link. It is never told the target direction —
#                 true blind discovery of this geometry.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import numpy as np
from sim.antenna import Antenna
from sim.link_budget import LinkBudget, gain_at, antenna_gain

N_DIST_BINS = 8     # distance resolution (only used when RX can move)


def _wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


class AntennaControl:
    """Wraps the learning antenna (RX) as a small discrete MDP.

    Actions: pan -/+ step, tilt -/+ step, hold, plus a -/+ translate
             step for every unlocked linear axis.

    The state depends on `sensing`:
      "error"   -> (pan_error_bin, tilt_error_bin, dist_bin)
                   signed error to the target; privileged but instant.
      "encoder" -> (pan_bin, tilt_bin, dist_bin)
                   the antenna's OWN absolute pan/tilt — what a real
                   servo reads from its encoders. No target direction is
                   ever exposed; the agent discovers which pose links by
                   climbing the received-power reward.
    """

    def __init__(self, antenna: Antenna, step_deg=5.0, lin_step=1.0,
                 sensing="error"):
        self.antenna = antenna
        self.step_deg = float(step_deg)
        self.lin_step = float(lin_step)
        self.sensing = sensing
        self.target_pos = None       # TX live position (set by env)
        self.dist_range = (1.0, 50.0)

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
        # both modes are (pan, tilt, dist) shaped; they differ only in
        # WHAT the pan/tilt bins encode (error vs absolute angle)
        return (self._n_ang_bins(), self._n_ang_bins(), self.n_dist_bins)

    def _n_ang_bins(self):
        return 2 * int(round(180.0 / self.step_deg)) + 1

    def _dist_bin(self):
        if self.n_dist_bins == 1:
            return 0
        lo, hi = self.dist_range
        frac = (self.distance() - lo) / max(hi - lo, 1e-9)
        return int(np.clip(frac * self.n_dist_bins, 0, self.n_dist_bins - 1))

    def state(self, power_dbm=None):
        half = int(round(180.0 / self.step_deg))
        if self.sensing == "encoder":
            # the antenna's own absolute pan/tilt — no target info
            pa, ta = self.antenna.pan, self.antenna.tilt
        else:  # "error": signed error toward the (known) target
            pa, ta = self.errors()
        p = int(np.clip(round(pa / self.step_deg) + half, 0,
                        self._n_ang_bins() - 1))
        t = int(np.clip(round(ta / self.step_deg) + half, 0,
                        self._n_ang_bins() - 1))
        return (p, t, self._dist_bin())


class AlignmentEnv:
    """RX learns to align to the TX. TX is a non-learning source whose
    behavior is set by the scenario."""

    GEOM_SHAPING = 0.5
    TIME_PENALTY = 0.05
    LINK_BONUS = 10.0

    def __init__(self, tx: Antenna, rx: Antenna, step_deg=5.0, lin_step=1.0,
                 freq_ghz=5.8, sensing="error", scenario="search",
                 tx_points_at_rx=True, tx_misaim_deg=6.0,
                 drift_period=25, drift_deg=8.0, seed=None):
        self.tx = tx
        self.rx = rx
        self.link = LinkBudget(freq_ghz)
        self.scenario = scenario          # "search" or "track"
        self.tx_points_at_rx = tx_points_at_rx
        self.tx_misaim_deg = float(tx_misaim_deg)
        self.drift_period = int(drift_period)
        self.drift_deg = float(drift_deg)
        self.rx_ctl = AntennaControl(rx, step_deg, lin_step, sensing=sensing)
        self.rx_ctl.target_pos = self.tx.position
        self.rng = np.random.default_rng(seed)
        self._step_in_episode = 0
        self._refresh_ranges()

    # ---- config plumbing ----

    def set_step_deg(self, step_deg):
        self.rx_ctl.step_deg = float(step_deg)

    def set_lin_step(self, lin_step):
        self.rx_ctl.lin_step = float(lin_step)

    def set_sensing(self, sensing):
        self.rx_ctl.sensing = sensing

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

    def _ideal_tx_pan(self):
        v = self.rx.position - self.tx.position
        d = v / np.linalg.norm(v)
        return float(np.degrees(np.arctan2(-d[0], d[1])))

    # ---- reward ----

    def _snapshot(self):
        ctl = self.rx_ctl
        return {
            "gain": antenna_gain(ctl.antenna, ctl.error()),
            "err": ctl.error(),
            "fspl": self.link.fspl_db(ctl.distance()),
            "power": self.received_power_dbm(),
        }

    def _reward(self, prev, link_up):
        ctl = self.rx_ctl
        now = self._snapshot()
        if ctl.sensing == "encoder":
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

    def auto_calibrate_sensitivity(self, margin_db=6.0):
        """Set the RX sensitivity a fixed margin below the best-aligned
        received power for the current antennas/patterns, so a freshly
        loaded pattern (which may have very different peak gain than the
        analytic cone) still yields a closeable link. Returns the new
        sensitivity and the best-aligned Pr for display."""
        save = (self.tx.pan, self.tx.tilt, self.rx.pan, self.rx.tilt,
                self.tx.position.copy(), self.rx.position.copy())
        self.tx.position[:] = self.tx.base_position
        self.rx.position[:] = self.rx.base_position
        self._refresh_ranges()
        self.tx.pan = self._ideal_tx_pan()
        v = self.rx.position - self.tx.position
        d = v / np.linalg.norm(v)
        self.tx.tilt = float(np.degrees(np.arcsin(np.clip(d[2], -1, 1))))
        self.rx.pan, self.rx.tilt = self.rx_ctl._required_angles()
        best = self.received_power_dbm()
        (self.tx.pan, self.tx.tilt, self.rx.pan, self.rx.tilt,
         txp, rxp) = save
        self.tx.position[:] = txp
        self.rx.position[:] = rxp
        self.rx.sensitivity_dbm = round(best - margin_db, 1)
        return self.rx.sensitivity_dbm, best

    def link_feasible(self):
        """True if the best-aligned link can clear sensitivity at all
        (given current geometry, powers, and patterns)."""
        save = (self.tx.pan, self.tx.tilt, self.rx.pan, self.rx.tilt)
        self.tx.pan = self._ideal_tx_pan()
        self.rx.pan, self.rx.tilt = self.rx_ctl._required_angles()
        ok = self.received_power_dbm() >= self.rx.sensitivity_dbm
        self.tx.pan, self.tx.tilt, self.rx.pan, self.rx.tilt = save
        return ok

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
        b["sensing"] = self.rx_ctl.sensing
        return b
