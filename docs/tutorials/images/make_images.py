"""Regenerate the simulator-drawn images used by the tutorials.

GUI screenshots (whole window, tabs) are taken by hand and are not made
here; this script makes the 3D-scene, polar and plot images, using the
app's own renderers so they look exactly like the GUI's.

It builds the real App with a stand-in Flet page (no window opens),
follows the tutorial steps with a fixed seed, exports the run like the
Export run button does, and plots the export with the same pandas code
the tutorials show.

Run from anywhere:
    python docs/tutorials/images/make_images.py          # every part
    python docs/tutorials/images/make_images.py 3 6      # just parts 3 and 6
Needs the simulator's requirements plus pandas.
"""

import os
import sys
import tempfile

sys.dont_write_bytecode = True   # keep __pycache__ out of docs/ and src/
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.normpath(os.path.join(HERE, "..", "..", "..", "src",
                                    "rl_antenna_sim"))
sys.path.insert(0, SIM)

import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402
import pandas as pd                                        # noqa: E402

import ui.app as A                                         # noqa: E402
from rl.export import export_run                           # noqa: E402
from ui.polar import render_cone_placeholder_png           # noqa: E402

SEED = 1          # fixed so the images are reproducible
SCENE_SEED = 7    # starting orientation shown in Part 0


def save(name, png_bytes):
    path = os.path.join(HERE, name)
    with open(path, "wb") as f:
        f.write(png_bytes)
    print("wrote", name)


def make_app():
    page = MagicMock()
    page.services = []
    page.web = False
    return A.App(page)


def part0(app):
    env, r = app.env, app.renderer
    # a fresh episode start, as the window shows on launch / after Clear
    env.reseed(SCENE_SEED)
    env.reset()
    save("00-scene-start.png", r.render_png())
    # the same scene with the RX pointed straight at the TX
    env.rx.pan, env.rx.tilt = env.rx_ctl._required_angles()
    save("00-scene-link-up.png", r.render_png())
    # Patterns tab with no pattern loaded (the default 15 deg cone)
    save("00-polar-cone.png", render_cone_placeholder_png(
        "RX", app.rx.hpbw, color="tab:orange", width_px=640,
        height_px=330))


def part1(app):
    # --- step 2: train 400 episodes with the default settings, seed 1
    # (typed into the seed field, exactly as a reader would) ---
    app.tab_rl.f_seed.value = str(SEED)
    v = app.tab_rl.values()
    app._ensure_trainer(v)
    app.run_settings = {"rl": dict(v), "exp": app.tab_exp.values()}
    tr = app.trainer

    # a frame from early training, as the window shows it
    shot = {}

    def on_step(ep, st):
        if ep == 3 and st == 40 and not shot:
            shot["png"] = app.renderer.render_png(
                episode=ep, step=st, epsilon=tr.rx_agent.epsilon)

    tr.run(v["episodes"], on_step=on_step, render_every=1)
    save("01-scene-training.png", shot["png"])

    # --- step 4: greedy demo, 5 episodes (same seed field, so the
    # trainer is kept and the demo continues the same random sequence) ---
    tr.run(5, greedy=True)
    save("01-scene-greedy-done.png", app.renderer.render_png(
        episode=tr.episode, epsilon=tr.rx_agent.epsilon))

    # --- step 5: Export run ---
    out = tempfile.mkdtemp()
    run = export_run(app, base_dir=out)
    with open(os.path.join(run, "learning_curve.png"), "rb") as f:
        save("01-learning-curve.png", f.read())

    # --- step 6: the tutorial's pandas code, unchanged ---
    ep = pd.read_csv(f"{run}/episodes.csv")
    train = ep[ep["mode"] == "train"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train["episode"], train["steps"], alpha=0.3,
            label="steps per episode")
    ax.plot(train["episode"], train["steps"].rolling(25).mean(),
            label="25-episode average")
    ax.set_xlabel("episode")
    ax.set_ylabel("steps to close the link")
    ax.legend()
    fig.savefig(os.path.join(HERE, "01-steps-per-episode.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 01-steps-per-episode.png")

    st = pd.read_csv(f"{run}/steps.csv")
    demo = st[st["mode"] == "greedy"]
    longest = demo["episode"].value_counts().idxmax()  # most steps
    last = demo[demo["episode"] == longest]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(last["step"], last["rx_error_deg"], marker="o",
             color="tab:orange")
    ax1.set_xlabel("step")
    ax1.set_ylabel("RX pointing error (deg)", color="tab:orange")
    ax2 = ax1.twinx()
    ax2.plot(last["step"], last["pr_dbm"], marker=".", color="tab:blue")
    ax2.axhline(app.rx.sensitivity_dbm, ls="--", color="gray")
    ax2.set_ylabel("received power (dBm)", color="tab:blue")
    fig.savefig(os.path.join(HERE, "01-greedy-episode.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 01-greedy-episode.png")

    # numbers quoted in the tutorial text, for checking after a regen
    print("\nfor the text:")
    print("  mean steps, episodes 1-50:   ",
          round(train["steps"][:50].mean(), 1))
    print("  mean steps, episodes 351-400:",
          round(train["steps"][-50:].mean(), 1))
    print("  success rate, all training:  ",
          round(train["success"].mean(), 3))
    print("  greedy demo steps:           ",
          list(ep[ep["mode"] == "greedy"]["steps"]))
    print("  final epsilon:               ",
          round(train["epsilon"].iloc[-1], 3))
    print("  plotted demo episode, start error / steps:",
          last["rx_error_deg"].iloc[0], len(last))
    return run


def part2(app, part1_run):
    import numpy as np
    from matplotlib.colors import ListedColormap

    # --- step 1: Encoder only, Apply; seed 1, 2000 episodes ---
    app.tab_exp.dd_sensing.value = "encoder"
    app.tab_exp._apply()
    app.tab_rl.f_seed.value = str(SEED)
    app.tab_rl.f_episodes.value = "2000"
    v = app.tab_rl.values()
    app._ensure_trainer(v)
    app.run_settings = {"rl": dict(v), "exp": app.tab_exp.values()}
    tr = app.trainer
    shot = {}

    def on_step(ep, st):
        if ep == 5 and st == 40 and not shot:
            shot["png"] = app.renderer.render_png(
                episode=ep, step=st, epsilon=tr.rx_agent.epsilon)

    tr.run(v["episodes"], on_step=on_step, render_every=1)
    save("02-scene-blind-training.png", shot["png"])

    # --- step 3: greedy demo, 5 episodes ---
    tr.run(5, greedy=True)
    demo = [r["steps"] for r in tr.episode_log if r["mode"] == "greedy"]

    # --- step 4: export, and Save Q ---
    out = tempfile.mkdtemp()
    run = export_run(app, base_dir=out)
    qfile = os.path.join(out, "q_encoder.npz")
    tr.save(qfile)

    # --- step 4: the tutorial's comparison code ---
    runs = {"pointing error (Part 1)": part1_run,
            "encoder only (Part 2)": run}
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, folder in runs.items():
        ep = pd.read_csv(f"{folder}/episodes.csv")
        train = ep[ep["mode"] == "train"]
        ax.plot(train["episode"], train["steps"].rolling(50).mean(),
                label=label)
    ax.set_xlabel("episode")
    ax.set_ylabel("steps to close the link\n(50-episode average)")
    ax.legend()
    fig.savefig(os.path.join(HERE, "02-compare-steps.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 02-compare-steps.png")

    # --- step 5: the tutorial's policy-map code ---
    Q = np.load(qfile)["rx_Q"]                   # (72, 19, 1, 5)
    q = Q[:, :, 0, :]                            # drop the distance bin
    best = q.argmax(axis=-1)                     # best action per pose
    unseen = (q == 0).all(axis=-1)               # never visited
    pans = -180 + 5 * np.arange(q.shape[0])
    tilts = -45 + 5 * np.arange(q.shape[1])
    names = ["pan −", "pan +", "tilt −", "tilt +", "hold"]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "black"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(np.ma.masked_where(unseen, best).T, origin="lower",
              aspect="auto", cmap=ListedColormap(colors), vmin=-0.5,
              vmax=4.5, interpolation="nearest",
              extent=[pans[0] - 2.5, pans[-1] + 2.5,
                      tilts[0] - 2.5, tilts[-1] + 2.5])
    ax.plot(140.7, -6.0, marker="*", ms=16, color="gold",
            markeredgecolor="black")             # direction of the TX
    for n, c in zip(names, colors):
        ax.plot([], [], "s", color=c, label=n)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_xlabel("RX pan (deg)")
    ax.set_ylabel("RX tilt (deg)")
    fig.savefig(os.path.join(HERE, "02-policy-map.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 02-policy-map.png")

    # --- step 6: move the RX and replay the same table ---
    app.tab_rx.f_x.value = "-18"
    app.tab_rx._apply()
    tr.run(5, greedy=True)
    moved = [(r["steps"], r["success"]) for r in tr.episode_log[-5:]]
    save("02-scene-moved.png", app.renderer.render_png(
        episode=tr.episode, epsilon=tr.rx_agent.epsilon))

    log = [r for r in tr.episode_log if r["mode"] == "train"]
    steps = np.array([r["steps"] for r in log])
    succ = np.array([r["success"] for r in log])
    print("\nfor the Part 2 text:")
    print("  table shape:                 ", list(Q.shape))
    print("  unvisited poses:             ", int(unseen.sum()), "of",
          unseen.size)
    print("  mean steps, episodes 1-50:   ", round(steps[:50].mean(), 1))
    print("  mean steps, last 200:        ", round(steps[-200:].mean(), 1))
    print("  failed training episodes:    ", int((succ == 0).sum()),
          "(first 200:", int((succ[:200] == 0).sum()), ")")
    print("  total training steps:        ", int(steps.sum()))
    print("  greedy demo steps:           ", demo)
    print("  after moving RX (steps, ok): ", moved)
    print("  RX pan/tilt at end of moved demo:", round(app.rx.pan, 1),
          round(app.rx.tilt, 1), " TX now at pan/tilt:",
          [round(x, 1) for x in app.env.rx_ctl._required_angles()])
    hold = (best == 4) & ~unseen
    print("  poses whose best action is hold:", int(hold.sum()))


# ---------------- Part 3 ----------------

def plot_episode(run, ax, title):
    """The Part 3 tutorial's plotting function, unchanged: received power
    through a typical greedy-demo episode of an export (the one with the
    median link uptime), with each TX drift marked."""
    st = pd.read_csv(f"{run}/steps.csv")
    demo = st[st["mode"] == "greedy"]
    uptime = demo.groupby("episode")["link_up"].mean().sort_values()
    typical = uptime.index[len(uptime) // 2]            # the median one
    one = demo[demo["episode"] == typical]
    ax.plot(one["step"], one["pr_dbm"], color="tab:blue")
    ax.axhline(-30, ls="--", color="gray")              # sensitivity
    for s in one.loc[one["tx_drifted"] == 1, "step"]:
        ax.axvline(s, color="tab:red", alpha=0.35)       # a TX drift
    up = one["link_up"].mean()
    ax.set_title(f"{title}: link up {up:.0%} of steps", fontsize=10)
    ax.set_ylabel("Pr (dBm)")


def track_run(sensing, drift_mode, drift_deg, episodes, frame_at=None):
    """Follow Part 3's GUI steps for one experiment with seed 1."""
    app = make_app()
    app.tab_exp.dd_scenario.value = "track"
    app.tab_exp.dd_sensing.value = sensing
    app.tab_exp.dd_drift_mode.value = drift_mode
    app.tab_exp.f_drift_deg.value = str(drift_deg)
    app.tab_exp._apply()
    app.tab_rl.f_seed.value = str(SEED)
    app.tab_rl.f_episodes.value = str(episodes)
    v = app.tab_rl.values()
    app._ensure_trainer(v)
    app.run_settings = {"rl": dict(v), "exp": app.tab_exp.values()}
    tr = app.trainer
    shot = {}

    def on_step(ep, st):
        # the first moment a drift has left the RX well off target
        if (frame_at and not shot and ep >= frame_at
                and st % app.env.drift_period == 0
                and app.env.rx_ctl.error() > 8 and not app.env.link_up()):
            shot["png"] = app.renderer.render_png(
                episode=ep, step=st, epsilon=tr.rx_agent.epsilon)

    tr.run(episodes, on_step=on_step, render_every=1)
    tr.run(5, greedy=True)
    run = export_run(app, base_dir=tempfile.mkdtemp())
    log = tr.episode_log
    train = [r for r in log if r["mode"] == "train"]
    demo = [r for r in log if r["mode"] == "greedy"]
    stats = dict(
        shape=list(tr.rx_agent.Q.shape),
        train_uptime_last100=round(
            sum(r["link_uptime"] for r in train[-100:]) / 100, 3),
        demo_uptime=[r["link_uptime"] for r in demo],
        demo_success=[r["success"] for r in demo],
    )
    return run, stats, shot.get("png")


def reference_uptime(drift_mode, drift_deg, policy, episodes=40):
    """Link uptime of two fixed policies, for scale: "hold" never moves;
    "perfect" always takes the turn that most reduces the true pointing
    error. Not trainable in the GUI; quoted in Part 3."""
    app = make_app()
    env = app.env
    env.scenario = "track"
    env.drift_mode = drift_mode
    env.drift_deg = float(drift_deg)
    env.drift_period = 30
    env.reseed(99)
    ups = []
    for _ in range(episodes):
        env.reset()
        up = 0
        for _ in range(250):
            if policy == "hold":
                a = 4
            else:
                errs = []
                for a2 in range(5):
                    save = (env.rx.pan, env.rx.tilt)
                    env.rx_ctl.apply(a2)
                    errs.append(env.rx.pointing_error_to(env.tx.position))
                    env.rx.pan, env.rx.tilt = save
                a = int(min(range(5), key=errs.__getitem__))
            env.step(a)
            up += env.link_up()
        ups.append(up / 250)
    return round(sum(ups) / len(ups), 3)


def part3():
    cases = [
        ("Beam drift 6°, pointing error", ("error", "beam", 6, 300)),
        ("Position drift 12°, pointing error",
         ("error", "position", 12, 300)),
        ("Position drift 12°, encoder only",
         ("encoder", "position", 12, 600)),
        ("Position drift 12°, encoder + signal",
         ("encoder_signal", "position", 12, 600)),
    ]
    runs = {}
    print("\nfor the Part 3 text:")
    for mode, deg in (("beam", 6), ("position", 12), ("position", 6),
                      ("beam", 12)):
        print(f"  reference uptime, {mode} {deg}°: hold "
              f"{reference_uptime(mode, deg, 'hold')}, perfect "
              f"{reference_uptime(mode, deg, 'perfect')}")
    for i, (label, args) in enumerate(cases):
        frame = 3 if i == 1 else None      # from episode 3 on
        run, stats, png = track_run(*args, frame_at=frame)
        runs[label] = run
        print(f"  {label}: {stats}")
        if png:
            save("03-scene-track-drift.png", png)

    # the tutorial's per-episode plot, once per experiment
    fig, axes = plt.subplots(4, 1, figsize=(8, 9.5), sharex=True)
    for ax, (label, run) in zip(axes, runs.items()):
        plot_episode(run, ax, label)
    axes[-1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "03-power-traces.png"), dpi=110)
    print("wrote 03-power-traces.png")

    # the tutorial's uptime comparison
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, run in list(runs.items())[1:]:
        ep = pd.read_csv(f"{run}/episodes.csv")
        train = ep[ep["mode"] == "train"]
        ax.plot(train["episode"], train["link_uptime"].rolling(25).mean(),
                label=label.split(", ")[1])
    ax.axhline(0.54, ls=":", color="gray")
    ax.text(5, 0.555, "holding still", color="gray", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("episode")
    ax.set_ylabel("link uptime\n(25-episode average)")
    ax.set_title("Position drift 12°")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(HERE, "03-uptime-compare.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 03-uptime-compare.png")


# ---------------- Part 4 ----------------

def closing_angle(app):
    """Largest RX error (TX perfectly aimed) at which the link is up,
    found by turning the RX away from the TX in 0.1 deg steps."""
    import numpy as np
    env = app.env
    env.reset()
    p0, t0 = env.rx_ctl._required_angles()
    best = 0.0
    for e in np.arange(0, 90, 0.1):
        env.rx.pan, env.rx.tilt = p0 + e, t0
        if not env.link_up():
            break
        best = env.rx.pointing_error_to(env.tx.position)
    return best


def part4():
    import numpy as np
    from sim.link_budget import gain_at

    def budget_case(label, setup):
        app = make_app()
        setup(app)
        b = app.env.best_aligned_budget(include_tx_offset=True)
        th = closing_angle(app) if b["margin_db"] >= 0 else None
        print(f"  {label:28s} d {b['distance_m']:.2f} m, FSPL "
              f"{b['fspl_db']:.2f}, Gr {b['rx_gain_dbi']:.2f}, Pr "
              f"{b['pr_dbm']:.2f}, margin {b['margin_db']:+.2f}, closes "
              f"up to {th if th is None else round(th, 1)} deg")
        return b, th

    def field(tab, name, value):
        getattr(tab, name).value = value

    print("\nfor the Part 4 text:")
    default, th0 = budget_case("default", lambda a: None)
    far, th_far = budget_case("RX at (36, 44, 11)", lambda a: (
        field(a.tab_rx, "f_x", "36"), field(a.tab_rx, "f_y", "44"),
        field(a.tab_rx, "f_z", "11"), a.tab_rx._apply()))
    budget_case("2.4 GHz", lambda a: (field(a.tab_rl, "f_freq", "2.4"),
                                      a.tab_rl._apply()))
    budget_case("TX power 16 dBm", lambda a: (
        field(a.tab_tx, "f_rf", "16"), a.tab_tx._apply()))
    budget_case("sensitivity -40 dBm", lambda a: (
        field(a.tab_rx, "f_rf", "-40"), a.tab_rx._apply()))
    budget_case("sensitivity -20 dBm", lambda a: (
        field(a.tab_rx, "f_rf", "-20"), a.tab_rx._apply()))
    sweep = {}
    for h in (10, 15, 20, 25, 30, 35):
        b, th = budget_case(f"RX HPBW {h}", lambda a, h=h: (
            field(a.tab_rx, "f_hpbw", str(h)), a.tab_rx._apply()))
        sweep[h] = (b["margin_db"], th)

    # how much gain the RX loses as it turns away, against the margin
    err = np.linspace(0, 25, 251)
    loss = np.array([gain_at(15, 0) - gain_at(15, e) for e in err])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(err, loss, color="tab:orange", label="RX gain lost (15° beam)")
    for m, th, c, lab in ((default["margin_db"], th0, "tab:green",
                           "default, 28.6 m"),
                          (far["margin_db"], th_far, "tab:red",
                           "RX twice as far, 57.2 m")):
        ax.axhline(m, ls="--", color=c)
        ax.axvline(th, ls=":", color=c)
        ax.text(0.5, m + 0.4, f"margin {m:.1f} dB ({lab})", color=c,
                fontsize=9)
        ax.text(th + 0.3, 13.5, f"{th:.1f}°", color=c, fontsize=9)
    ax.set_ylim(0, 15)
    ax.set_xlabel("RX pointing error (deg)")
    ax.set_ylabel("gain lost (dB)")
    ax.legend(loc="center right")
    fig.savefig(os.path.join(HERE, "04-closing-angle.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 04-closing-angle.png")

    # the beamwidth trade-off: margin falls, closing angle peaks
    hs = np.linspace(6, 40, 200)
    m = default["margin_db"] - 20 * np.log10(hs / 15)
    th = np.where(m > 0, hs * np.sqrt(np.clip(m, 0, None) / 12), np.nan)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(hs, th, color="tab:purple", label="closing angle (formula)")
    ax1.plot(list(sweep), [v[1] for v in sweep.values()], "o",
             color="tab:purple", label="closing angle (simulator)")
    ax1.set_xlabel("RX beamwidth, HPBW (deg)")
    ax1.set_ylabel("closing angle (deg)", color="tab:purple")
    ax2 = ax1.twinx()
    ax2.plot(hs, m, color="tab:gray", ls="--")
    ax2.set_ylabel("margin when aligned (dB)", color="tab:gray")
    ax1.plot([], [], color="tab:gray", ls="--", label="margin (right axis)")
    ax1.legend(loc="lower center")
    fig.savefig(os.path.join(HERE, "04-beamwidth-tradeoff.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 04-beamwidth-tradeoff.png")


# ---------------- Part 5 ----------------

SAMPLE_CSV = os.path.join(SIM, "tests", "data", "sample_pattern.csv")


def load_sample(app, key):
    """What Load TX/RX CSV does with the chosen file."""
    with open(SAMPLE_CSV, "rb") as f:
        app.load_pattern_from(key, f.read(), "sample_pattern.csv")


def margin_grid(app, pan_span, tilt_span, step=1.0):
    """Margin (dB) with the TX aimed and the RX off by each pan/tilt."""
    import numpy as np
    env = app.env
    env.reset()
    p0, t0 = env.rx_ctl._required_angles()
    pans = np.arange(-pan_span, pan_span + step / 2, step)
    tilts = np.arange(-tilt_span, tilt_span + step / 2, step)
    M = np.empty((len(tilts), len(pans)))
    for i, dt in enumerate(tilts):
        for j, dp in enumerate(pans):
            env.rx.pan, env.rx.tilt = p0 + dp, t0 + dt
            M[i, j] = env.received_power_dbm() - env.rx.sensitivity_dbm
    return pans, tilts, M


def part5():
    import numpy as np
    from ui.polar import render_pattern_png

    cone, pat = make_app(), make_app()
    load_sample(pat, "tx")
    load_sample(pat, "rx")
    b = pat.env.best_aligned_budget(include_tx_offset=True)
    print("\nfor the Part 5 text:")
    print(f"  both patterns: Gt {b['tx_gain_dbi']:.2f}, Gr "
          f"{b['rx_gain_dbi']:.2f}, Pr {b['pr_dbm']:.2f}, sensitivity "
          f"{pat.rx.sensitivity_dbm}, margin {b['margin_db']:+.2f}")
    print("  pattern:", pat.rx.pattern.summary(), "peak at theta/phi",
          pat.rx.pattern.peak_theta, pat.rx.pattern.peak_phi)

    # what the Patterns tab shows after loading the RX pattern
    save("05-polar-sample.png", render_pattern_png(
        pat.rx.pattern, "RX", color="tab:orange", width_px=640,
        height_px=330))

    # where the link is up, around the TX direction (tilt is limited
    # to +-45 deg, so tilt offsets past that can't happen in training)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (label, app) in zip(axes, (("15° cone", cone),
                                        ("sample pattern", pat))):
        pans, tilts, M = margin_grid(app, 90, 40)
        im = ax.imshow(M, origin="lower", aspect="auto", cmap="RdYlGn",
                       vmin=-12, vmax=12,
                       extent=[pans[0], pans[-1], tilts[0], tilts[-1]])
        ax.contour(pans, tilts, M, levels=[0], colors="black")
        up = M >= 0
        area = int(up.sum())
        print(f"  {label}: link up over {area} square degrees, pan "
              f"{pans[up.any(0)].min():.0f}..{pans[up.any(0)].max():.0f}")
        ax.set_title(f"{label}: link up inside the black line",
                     fontsize=10)
        ax.set_xlabel("RX pan error (deg)")
    axes[0].set_ylabel("RX tilt error (deg)")
    fig.colorbar(im, ax=axes, label="margin (dB)")
    fig.savefig(os.path.join(HERE, "05-margin-map.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 05-margin-map.png")

    # all the way round in pan, tilt on target
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for label, app, c in (("15° cone", cone, "tab:blue"),
                          ("sample pattern", pat, "tab:orange")):
        pans, _, M = margin_grid(app, 180, 0)
        ax.plot(pans, M[0], color=c, label=label)
        if app is pat:
            back = M[0][np.abs(pans) >= 170].max()
            print(f"  pattern margin behind (|pan| >= 170): max "
                  f"{back:+.1f}; at -135: {M[0][pans == -135][0]:+.1f}; "
                  f"at +165: {M[0][pans == 165][0]:+.1f}; at +-180: "
                  f"{M[0][pans == 180][0]:+.1f}")
    ax.axhline(0, ls="--", color="gray")
    ax.set_xlabel("RX pan error (deg), tilt on target")
    ax.set_ylabel("margin (dB)")
    ax.legend()
    fig.savefig(os.path.join(HERE, "05-margin-profile.png"), dpi=110,
                bbox_inches="tight")
    print("wrote 05-margin-profile.png")

    # the tutorial's training run: both patterns, pointing error, seed 1
    pat.tab_rl.f_seed.value = str(SEED)
    v = pat.tab_rl.values()
    pat._ensure_trainer(v)
    tr = pat.trainer
    tr.run(v["episodes"])
    tr.run(5, greedy=True)
    train = [r for r in tr.episode_log if r["mode"] == "train"]
    demo = [r for r in tr.episode_log if r["mode"] == "greedy"]
    print("  seed 1, patterns, pointing error, 400 episodes:")
    print("    training success, last 100:",
          sum(r["success"] for r in train[-100:]) / 100)
    print("    mean steps, last 50:",
          round(sum(r["steps"] for r in train[-50:]) / 50, 1))
    print("    demo (steps, success, final RX error):",
          [(r["steps"], r["success"], round(r["final_rx_error_deg"]))
           for r in demo])


# ---------------- Part 6 ----------------

def tutorial_scripts(md_name):
    """The Python blocks of a tutorial that start with '# save as: X',
    as {X: code}. Part 6 runs them exactly as printed."""
    import re
    with open(os.path.join(HERE, "..", md_name)) as f:
        text = f.read()
    out = {}
    for code in re.findall(r"```python\n(.*?)```", text, re.S):
        m = re.match(r"# save as: (\S+)", code)
        if m:
            out[m.group(1)] = code
    return out


def run_script(code, workdir, replace=()):
    """Run a tutorial script in workdir, as `python script.py` would from
    src/rl_antenna_sim/; return what it printed."""
    import contextlib
    import io
    for old, new in replace:
        assert old in code, old
        code = code.replace(old, new)
    here = os.getcwd()
    buf = io.StringIO()
    try:
        os.chdir(workdir)
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "tutorial", "exec"), {"__name__": "__main__"})
    finally:
        os.chdir(here)
        plt.close("all")
    return buf.getvalue()


def part6():
    import shutil
    scripts = tutorial_scripts("06-reproducible-experiments.md")
    work = tempfile.mkdtemp()
    exports = os.path.join(work, "exports")
    print("\nfor the Part 6 text:")

    # section 1: the same seed twice, through the GUI's own code path
    runs = []
    for _ in range(2):
        app = make_app()
        app.tab_rl.f_seed.value = "7"
        app.tab_rl.f_episodes.value = "100"
        v = app.tab_rl.values()
        app._ensure_trainer(v)
        app.run_settings = {"rl": dict(v), "exp": app.tab_exp.values()}
        app.trainer.run(v["episodes"])
        runs.append(export_run(app, base_dir=exports))
        import time
        time.sleep(1.1)                  # distinct export folder names
    rel = [os.path.relpath(r, work).replace(os.sep, "/") for r in runs]
    out = run_script(scripts["compare_runs.py"], work, replace=(
        ("exports/run_20261205_151822_search_error", rel[0]),
        ("exports/run_20261205_152040_search_error", rel[1])))
    print("  compare_runs.py ->", out.strip())

    # section 2
    out = run_script(scripts["show_config.py"], work, replace=(
        ("exports/run_20261205_151822_search_error", rel[0]),))
    print("  show_config.py ->\n" + out)

    # section 3: Save Q, Clear, Load Q, demo; then a mismatched load
    app = make_app()
    app.tab_rl.f_seed.value = str(SEED)
    app._ensure_trainer(app.tab_rl.values())
    app.trainer.run(400)
    data = app.trainer.to_bytes()
    app._do_clear()
    msgs = []
    orig = app.log
    app.log = lambda t, error=False: (msgs.append(t), orig(t, error))
    app.load_q_from(data, name="q_part1.npz")
    app.trainer.run(5, greedy=True)
    demo = [(r["steps"], r["success"]) for r in app.trainer.episode_log[-5:]]
    print("  after Load Q:", msgs[-1], "| demo:", demo)
    app.tab_exp.dd_sensing.value = "encoder"
    app.tab_exp._apply()
    app.load_q_from(data, name="q_part1.npz")
    print("  mismatched load:", msgs[-1])

    # section 4
    out = run_script(scripts["run_one.py"], work)
    print("  run_one.py ->\n" + out)

    # section 5: the sweep and its analysis, exactly as printed
    run_script(scripts["sweep.py"], work)
    out = run_script(scripts["analyze_sweep.py"], work)
    print("  analyze_sweep.py ->\n" + out)
    shutil.copy(os.path.join(work, "sweep_alpha.png"),
                os.path.join(HERE, "06-sweep-alpha.png"))
    print("wrote 06-sweep-alpha.png")

    # section 6: the epsilon-decay comparison, with sweep.py's run()
    code = scripts["sweep.py"].split("rows = []")[0]
    g = {"__name__": "sweep"}
    exec(compile(code, "sweep", "exec"), g)
    from statistics import mean
    for decay in (0.995, 0.999):
        def run_decay(seed, decay=decay):
            tr = g["Trainer"](g["make_env"](), alpha=0.3, gamma=0.9,
                              epsilon=0.3, epsilon_decay=decay,
                              max_steps=250, seed=seed)
            tr.run(400)
            tr.run(20, greedy=True)
            train = [r for r in tr.episode_log if r["mode"] == "train"]
            demo = [r for r in tr.episode_log if r["mode"] == "greedy"]
            return (mean(r["steps"] for r in train[-50:]),
                    mean(r["steps"] for r in demo), tr.rx_agent.epsilon)
        res = [run_decay(s) for s in range(1, 6)]
        print(f"  epsilon_decay {decay}: training steps last 50 "
              f"{mean(r[0] for r in res):.1f}, greedy demo steps "
              f"{mean(r[1] for r in res):.1f}, final epsilon "
              f"{res[0][2]:.3f}")


# ---------------- Part 7 ----------------

def part7():
    """Run Part 7 as a reader would: the movement-cost script on an
    unchanged copy, then the tutorial's diffs applied with git apply, the
    fast test suite, and the noise sweep on the changed copy."""
    import re
    import shutil
    import subprocess
    repo = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    with open(os.path.join(HERE, "..", "07-extending-the-simulator.md")) as f:
        text = f.read()
    scripts = tutorial_scripts("07-extending-the-simulator.md")
    diffs = re.findall(r"```diff\n(.*?)```", text, re.S)
    work = tempfile.mkdtemp()
    copy = os.path.join(work, "repo")
    shutil.copytree(repo, copy, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "exports", ".pytest_cache"))
    pkg = os.path.join(copy, "src", "rl_antenna_sim")
    print("\nfor the Part 7 text:")

    def pytest_fast():
        out = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-m", "not slow"],
            cwd=pkg, capture_output=True, text=True).stdout
        return out.strip().splitlines()[-1]

    def script(name):
        with open(os.path.join(pkg, name), "w") as f:
            f.write(scripts[name])
        # plain `python name`, as the tutorial says (the script's folder
        # must be on sys.path for its imports)
        r = subprocess.run([sys.executable, name], cwd=pkg,
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr)
        return r.stdout

    print("  tests before:", pytest_fast())
    print("  movement_cost.py ->\n" + script("movement_cost.py"))
    for i, d in enumerate(diffs):
        patch = os.path.join(work, f"part7_{i}.diff")
        with open(patch, "w") as f:
            f.write(d)
        subprocess.run(["git", "apply", patch], cwd=copy, check=True)
    print(f"  applied {len(diffs)} diff blocks")
    print("  tests after: ", pytest_fast())
    print("  noise_sweep.py ->\n" + script("noise_sweep.py"))
    print("  changed copy for the GUI screenshot:", copy)


if __name__ == "__main__":
    wanted = set(sys.argv[1:]) or {"0", "1", "2", "3", "4", "5", "6", "7"}
    if "0" in wanted:
        part0(make_app())
    if wanted & {"1", "2"}:
        p1 = part1(make_app())
        if "2" in wanted:
            part2(make_app(), p1)
    if "3" in wanted:
        part3()
    if "4" in wanted:
        part4()
    if "5" in wanted:
        part5()
    if "6" in wanted:
        part6()
    if "7" in wanted:
        part7()
