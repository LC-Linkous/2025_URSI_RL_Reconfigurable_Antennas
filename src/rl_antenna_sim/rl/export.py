##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'rl/export.py'
#   Export one training run to a timestamped folder:
#     run_config.json     - full provenance (scenario, hyperparams, geometry,
#                           patterns, seed, timestamp) to reproduce the run
#     episodes.csv        - one row per episode (the learning curve data)
#     steps.csv           - per-step trajectory (recent episodes)
#     learning_curve.png  - success-rate + steps-to-align plot
#     final_scene.png     - the 3D scene at export time
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure


def _plain(v):
    """Coerce numpy scalars to built-in types for clean JSON/CSV."""
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _write_csv(path, rows):
    if not rows:
        # still write a header-less empty file so the artifact exists
        open(path, "w").close()
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: _plain(v) for k, v in r.items()})


def _constants(env, tr):
    from sim import environment as E
    from sim import link_budget as L
    return {
        "reward": {
            "geom_shaping": env.GEOM_SHAPING,
            "time_penalty": env.TIME_PENALTY,
            "link_bonus": env.LINK_BONUS,
        },
        "track_success_uptime": (tr.TRACK_SUCCESS_UPTIME if tr else None),
        "margin_bin_edges_db": list(E.MARGIN_EDGES_DB),
        "n_dist_bins": E.N_DIST_BINS,
        "epsilon_min": (tr.rx_agent.epsilon_min if tr else None),
        "gain_model": {
            "sidelobe_floor_db": L.SIDELOBE_FLOOR_DB,
            "off_lobe_taper_db_per_deg": L.OFF_LOBE_TAPER_DB_PER_DEG,
        },
        "step_log_episodes": (tr.MAX_STEP_EPISODES if tr else None),
    }


def _run_config(app):
    """Assemble the provenance dict from the app's live state."""
    env = app.env
    tr = app.trainer
    # Prefer the settings captured when the run was started: the text
    # fields may have been edited since, and would then describe a run
    # that never happened. Fall back to the live fields if no snapshot.
    snap = getattr(app, "run_settings", None)
    if snap:
        rv, ev = snap["rl"], snap["exp"]
        settings_source = "last Start"
    else:
        rv = app.tab_rl.values()
        ev = app.tab_exp.values()
        settings_source = "GUI fields at export time"

    def node(ant):
        return {
            "base_position": [float(x) for x in ant.base_position],
            "pan": float(ant.pan), "tilt": float(ant.tilt),
            "hpbw_deg": float(ant.hpbw),          # effective
            "cone_hpbw_deg": float(ant.cone_hpbw),
            "pan_limits": list(ant.pan_limits),
            "tilt_limits": list(ant.tilt_limits),
            "linear_limits": list(ant.linear_limits),
            "tx_power_dbm": float(ant.tx_power_dbm),
            "sensitivity_dbm": float(ant.sensitivity_dbm),
            "pattern": (ant.pattern.source if ant.pattern is not None
                        else None),
            "pattern_summary": (ant.pattern.summary()
                                if ant.pattern is not None else None),
        }

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings_source": settings_source,
        "experiment": {
            "scenario": ev["scenario"],
            "sensing": ev["sensing"],
            "tx_points_at_rx": ev["tx_points_at_rx"],
            "tx_aim_offset_deg": ev.get("tx_aim_offset_deg",
                                        env.tx_aim_offset_deg),
            "drift_mode": ev.get("drift_mode", "beam"),
            "drift_period": ev["drift_period"],
            "drift_deg": ev["drift_deg"],
        },
        "hyperparameters": {
            "alpha": rv["alpha"], "gamma": rv["gamma"],
            "epsilon_start": rv["epsilon"],
            "epsilon_decay": rv["epsilon_decay"],
            "step_deg": rv["step_deg"], "lin_step": rv["lin_step"],
            "freq_ghz": rv["freq_ghz"],
            "max_steps": rv["max_steps"],
            "episodes_requested": rv["episodes"],
            "seed_field": rv.get("seed"),      # None = random
        },
        "link": {
            "freq_ghz": float(env.link.freq_ghz),
        },
        "nodes": {"TX": node(env.tx), "RX": node(env.rx)},
        "calibration": {
            # None if sensitivity was never auto-calibrated this session
            "margin_db": env.calibration_margin_db,
        },
        # fixed design values: not GUI settings, but recorded so a run
        # can be reproduced if they are changed in code later
        "constants": _constants(env, tr),
        "training": {
            "seed": (tr.seed if tr else None),
            "q_table_signature": (tr.signature if tr else None),
            "episodes_completed": tr.episode if tr else 0,
            "final_epsilon": (round(float(tr.rx_agent.epsilon), 4)
                              if tr else None),
            "q_table_shape": (list(tr.rx_agent.Q.shape) if tr else None),
        },
    }


def _learning_curve_png(path, episode_log, window=25):
    """Plot success-rate (rolling) and steps-to-align vs episode."""
    if not episode_log:
        return
    fig = Figure(figsize=(7, 4.5), dpi=100, tight_layout=True)
    ax1 = fig.add_subplot(111)
    eps = [r["episode"] for r in episode_log]
    succ = np.array([r["success"] for r in episode_log], dtype=float)
    steps = np.array([r["steps"] for r in episode_log], dtype=float)
    # trailing rolling success rate (no artificial edge droop)
    if len(succ) >= window:
        roll = np.array([succ[max(0, i - window + 1):i + 1].mean()
                         for i in range(len(succ))])
    else:
        roll = np.cumsum(succ) / (np.arange(len(succ)) + 1)
    ax1.plot(eps, roll, color="tab:green",
             label=f"success rate ({window}-ep avg)")
    ax1.set_xlabel("episode")
    ax1.set_ylabel("success rate", color="tab:green")
    ax1.set_ylim(-0.02, 1.02)
    ax1.tick_params(axis="y", labelcolor="tab:green")
    ax2 = ax1.twinx()
    ax2.plot(eps, steps, color="tab:blue", alpha=0.4, label="steps")
    ax2.set_ylabel("steps to align", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_title("Learning curve")
    fig.savefig(path)


def export_run(app, base_dir=None):
    """Write the full run export. Returns the created folder path.

    app must expose: env, trainer, renderer, tab_rl, tab_exp.
    """
    if app.trainer is None or not app.trainer.episode_log:
        raise ValueError("nothing to export yet — run training first.")

    base_dir = base_dir or os.path.join(os.getcwd(), "exports")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    snap = getattr(app, "run_settings", None)
    ev = snap["exp"] if snap else app.tab_exp.values()
    name = f"run_{stamp}_{ev['scenario']}_{ev['sensing']}"
    folder = os.path.join(base_dir, name)
    # two exports in the same second must not overwrite each other
    n = 2
    while os.path.exists(folder):
        folder = os.path.join(base_dir, f"{name}_{n}")
        n += 1
    os.makedirs(folder)

    # config / provenance
    with open(os.path.join(folder, "run_config.json"), "w") as f:
        json.dump(_run_config(app), f, indent=2)

    # episode + step CSVs
    _write_csv(os.path.join(folder, "episodes.csv"), app.trainer.episode_log)
    _write_csv(os.path.join(folder, "steps.csv"), app.trainer.step_log)

    # learning-curve plot
    _learning_curve_png(os.path.join(folder, "learning_curve.png"),
                        app.trainer.episode_log)

    # final 3D scene
    import base64
    b64 = app.renderer.render_base64()
    with open(os.path.join(folder, "final_scene.png"), "wb") as f:
        f.write(base64.b64decode(b64))

    return folder
