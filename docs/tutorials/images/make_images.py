"""Regenerate the simulator-drawn images used by the tutorials.

GUI screenshots (whole window, tabs) are taken by hand and are not made
here; this script makes the 3D-scene, polar and plot images, using the
app's own renderers so they look exactly like the GUI's.

It builds the real App with a stand-in Flet page (no window opens),
follows the tutorial steps with a fixed seed, exports the run like the
Export run button does, and plots the export with the same pandas code
the tutorials show.

Run from anywhere:
    python docs/tutorials/images/make_images.py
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


if __name__ == "__main__":
    part0(make_app())
    p1 = part1(make_app())
    part2(make_app(), p1)
