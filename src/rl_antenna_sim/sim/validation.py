##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'sim/validation.py'
#   Sanity checks for user-entered settings. Each validator takes the
#   parsed values and returns a list of human-readable problems (empty
#   when the settings are usable). Kept free of any UI code so the
#   rules are unit-testable and reusable from scripts.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import math

import numpy as np

# closest two node homes may be, after both nodes' linear travel (m);
# matches the floor AlignmentEnv uses for the distance-bin range
MIN_SEPARATION_M = 0.5


def _finite(values, names, problems):
    ok = True
    for n in names:
        v = values[n]
        if not math.isfinite(v):
            problems.append(f"{n} must be a finite number")
            ok = False
    return ok


def validate_node(v, other=None):
    """Node settings: keys x, y, z, hpbw, pan_min, pan_max, tilt_min,
    tilt_max, lin_x, lin_y, lin_z, rf; optionally pan and tilt (checked
    against the limits when given).

    `other` is the other Antenna (or None); used to keep the two nodes
    from overlapping anywhere in their travel ranges."""
    p = []
    keys = ("x", "y", "z", "hpbw", "pan_min", "pan_max",
            "tilt_min", "tilt_max", "lin_x", "lin_y", "lin_z", "rf")
    keys += tuple(k for k in ("pan", "tilt") if k in v)
    if not _finite(v, keys, p):
        return p
    if not 0.0 < v["hpbw"] <= 180.0:
        p.append("HPBW must be in (0, 180]°")
    if not -180.0 <= v["pan_min"] < v["pan_max"] <= 180.0:
        p.append("pan limits must satisfy -180 ≤ pan min < pan max ≤ 180")
    elif "pan" in v and not v["pan_min"] <= v["pan"] <= v["pan_max"]:
        p.append("pan must be within the pan limits")
    if not -90.0 <= v["tilt_min"] < v["tilt_max"] <= 90.0:
        p.append("tilt limits must satisfy -90 ≤ tilt min < tilt max ≤ 90")
    elif "tilt" in v and not v["tilt_min"] <= v["tilt"] <= v["tilt_max"]:
        p.append("tilt must be within the tilt limits")
    lin = (v["lin_x"], v["lin_y"], v["lin_z"])
    if any(x < 0 for x in lin):
        p.append("linear travel limits must be ≥ 0 (0 locks an axis)")
    if other is not None and not p:
        d = float(np.linalg.norm(np.array([v["x"], v["y"], v["z"]]) -
                                 other.base_position))
        reach = (float(np.linalg.norm(lin)) +
                 float(np.linalg.norm(other.linear_limits)))
        if d - reach < MIN_SEPARATION_M:
            p.append(f"nodes too close: homes are {d:.2f} m apart, but "
                     f"travel can bring them within {MIN_SEPARATION_M} m")
    return p


def validate_rl(v):
    """RL Options values as returned by RLSettingsTab.values()."""
    p = []
    keys = ("alpha", "gamma", "epsilon", "epsilon_decay", "step_deg",
            "lin_step", "freq_ghz", "max_steps", "episodes",
            "render_every", "delay_s")
    if not _finite(v, keys, p):
        return p
    if not 0.0 < v["alpha"] <= 1.0:
        p.append("alpha must be in (0, 1]")
    if not 0.0 <= v["gamma"] < 1.0:
        p.append("gamma must be in [0, 1)")
    if not 0.0 <= v["epsilon"] <= 1.0:
        p.append("epsilon must be in [0, 1]")
    if not 0.0 < v["epsilon_decay"] <= 1.0:
        p.append("eps decay must be in (0, 1]")
    if not 0.0 < v["step_deg"] <= 90.0:
        p.append("step (deg) must be in (0, 90]")
    if v["lin_step"] <= 0:
        p.append("move step must be > 0")
    if v["freq_ghz"] <= 0:
        p.append("freq must be > 0 GHz")
    if v["max_steps"] < 1:
        p.append("max steps/ep must be ≥ 1")
    if v["episodes"] < 1:
        p.append("episodes must be ≥ 1")
    if v["render_every"] < 1:
        p.append("draw every N must be ≥ 1")
    if v["delay_s"] < 0:
        p.append("delay must be ≥ 0")
    seed = v.get("seed")
    if seed is not None and not 0 <= seed < 2 ** 32:
        p.append("seed must be blank or a whole number from 0 to 4294967295")
    return p


def validate_experiment(v):
    """Experiment tab values as returned by ExperimentTab.values()."""
    p = []
    off = v.get("tx_aim_offset_deg", 0.0)
    if not math.isfinite(off) or not -90.0 <= off <= 90.0:
        p.append("TX pan offset must be in [-90, 90]°")
    if v["drift_period"] < 0:
        p.append("drift every N steps must be ≥ 0 (0 disables drift)")
    if not math.isfinite(v["drift_deg"]) or not 0.0 <= v["drift_deg"] <= 90.0:
        p.append("drift size must be in [0, 90]°")
    return p


def validate_calibration_margin(margin_db):
    """Margin (dB) below the best-aligned power for RX sensitivity."""
    if not math.isfinite(margin_db) or not 0.0 <= margin_db <= 40.0:
        return ["calibration margin must be in [0, 40] dB"]
    return []
