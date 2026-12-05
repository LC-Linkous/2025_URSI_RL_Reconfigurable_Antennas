# Part 1: Your first training run

**Goal:** train the RX to find the TX, replay what it learned, then export the
run and plot the results.
**Time:** about 20 minutes.
**You'll need:** Part 0 done, and `pandas` for the plotting step
(`pip install pandas`).

Previous: [Part 0, Install and tour](00-install-and-tour.md) · [Tutorial index](README.md)

---

## What the RX is learning

Each **episode** starts with the RX pointing in a random direction. At every
**step** it chooses one of five **actions**: pan left, pan right, tilt down,
tilt up, or hold. Each turn is 5°. The episode ends when the link closes, or
after 250 steps if it never does.

In this part the RX uses **pointing-error sensing**: at each step it is told
how far off it is in pan and in tilt. Think of it as a compass that says "38°
too far left, 6° too high". It still has to learn which actions shrink those
errors quickest. Part 2 takes the compass away.

The RX learns with **Q-learning**: it keeps a table of how good each action is
in each situation and updates it after every step, using a **reward** that
goes up when its beam gain and pointing improve and includes a large bonus
when the link closes.

## 1. Check the settings

Start the simulator (`python main.py` from `src/rl_antenna_sim/`) and leave
the **Experiment** tab at its defaults:

- **Scenario:** Search, TX fixed, RX must find it
- **RX sensing:** Pointing error, RX knows the bearing
- **TX pan offset:** 0

Then open **RL Options**. The defaults are fine for learning, but the screen
redraws every 4 steps with a 30 ms pause, so a full 400-episode run takes
several minutes. To make it faster, set:

- **draw every N:** 20
- **delay (ms):** 0

That takes it down to a minute or two. Training gives the same results either
way; only the animation changes.

**Optional:** type `1` into **seed (optional)**. With the same settings and the same seed,
every run is identical, so your numbers will match this page exactly. Leave it
blank and each new Q-table gets a random seed; your results will be close to
these but not the same.

## 2. Train

Press **Start**. The Status log shows two lines and the scene starts moving:

```text
New Q-table (72, 55, 1, 5), seed 1
Starting training: 400 episodes ...
```

The first line is the RX's new table: 72 × 55 pan/tilt error bins, 1 distance
bin (the RX can't move, only turn) and 5 actions. If you left **seed** blank,
you'll see a large random number instead. Either way it's recorded in the
export, so any run can be repeated exactly (Part 6).

![A frame from early training](images/01-scene-training.png)

*Early training (episode 3, step 40): the RX is still about 130° off and
exploring.*

What to look for:

- **The title:** `ep` and `step` count up, and `ε` (epsilon) slowly falls
  from 0.3. Epsilon is the chance the RX picks a random action instead of
  its best one. Random actions help it discover better moves early on; as it
  learns, it explores less. After 400 episodes ε is down to about 0.04.
- **The Status log:** a line per episode, such as
  `Episode 12: link up in 47 steps (ε=0.282)`. Watch the step counts: they
  start around 60 and drift down toward 25.
- **The end:** `Run complete.`

![The window after training, with the Status log ending in Run complete](images/01-gui-after-training.png)

*After training with seed 1, draw every 20 and no delay: the last five
episodes took 50, 13, 9, 20 and 26 steps.*

Notice that the RX finds the link in almost every episode, even the first
ones. With a compass and 250 steps, even a clumsy search gets there. What it
learns is to get there **faster**, and that's what the step counts show.

## 3. Watch what it learned

Now replay the learned behavior without any random exploration:

1. In **RL Options**, turn on **Greedy demo (no learning)**.
2. Set **episodes** to 5.
3. Press **Start**.

The Status log says `Starting greedy demo: 5 episodes ...` and logs every
episode. Each demo episode starts from a new random direction, so the step
counts vary: a start that is already close takes about 10 steps, one facing
away takes 35 or more. (With seed 1 the five demo episodes take 11, 32, 38, 10
and 36 steps.) Over many episodes the trained RX averages about 25 steps.

![The Status log after a five-episode greedy demo](images/01-gui-greedy-demo.png)

*The greedy demo with seed 1: five episodes, every one closing the link.*

How good is 25 steps? A "perfect pointer" that always turns whichever way
shrinks its error the most needs about 20 steps on average from the same
random starts. The RX has learned a nearly optimal search in a few hundred
episodes.

![The scene after a demo episode](images/01-scene-greedy-done.png)

*The end of a demo episode: the link is up (green line, +2.3 dB margin) with
the RX still 10.7° off. Its cone stays orange because "on target" means within
half the beamwidth, 7.5°, but the link only needs enough power.*

## 4. Export the run

Press **Export run** in **RL Options** (scroll down the tab to the **Data**
buttons). The Status log reports something like:

```text
Exported 405 episodes + 1230 step rows to exports/run_20261204_191649_search_error
(episodes.csv, steps.csv, run_config.json, learning_curve.png, final_scene.png)
```

The folder is created inside `exports/`, next to where you started
`main.py`. It holds:

| File | What's in it |
| ---- | ------------ |
| `episodes.csv` | One row per episode: steps taken, whether the link closed, final power and error, ε. |
| `steps.csv` | One row per step for the last 50 episodes: action, RX angles, error, power, reward. |
| `run_config.json` | Every setting used, plus the random seed, so you know exactly what produced this run. |
| `learning_curve.png` | A quick plot of success rate and steps per episode. |
| `final_scene.png` | The 3D scene when you exported. |

Open `learning_curve.png`:

![The exported learning curve](images/01-learning-curve.png)

The green success-rate line sits at 1.0 almost the whole time. That matches
what you saw in the log: the link closes nearly every episode. The real
learning is in the blue steps-per-episode line, which falls from more than 200
in the first few episodes to around 25.

## 5. Plot it yourself

The built-in plot is quick to read; to make your own, load the CSV files with
pandas. Save this as `plot_run.py` next to `main.py`, set `run` to your export
folder, and run `python plot_run.py`:

```python
import pandas as pd
import matplotlib.pyplot as plt

run = "exports/run_20261204_191649_search_error"   # your folder

ep = pd.read_csv(f"{run}/episodes.csv")
train = ep[ep["mode"] == "train"]          # leave out the greedy demo

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(train["episode"], train["steps"], alpha=0.3,
        label="steps per episode")
ax.plot(train["episode"], train["steps"].rolling(25).mean(),
        label="25-episode average")
ax.set_xlabel("episode")
ax.set_ylabel("steps to close the link")
ax.legend()
fig.savefig("steps_per_episode.png", dpi=110, bbox_inches="tight")
```

![Steps per episode with a 25-episode average](images/01-steps-per-episode.png)

The 25-episode average makes the trend easy to see: about 64 steps per
episode over the first 50 episodes, and about 25 over the last 50.

`steps.csv` lets you look inside a single episode. This plots the longest
demo episode, step by step:

```python
st = pd.read_csv(f"{run}/steps.csv")
demo = st[st["mode"] == "greedy"]
longest = demo["episode"].value_counts().idxmax()   # most steps
one = demo[demo["episode"] == longest]

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(one["step"], one["rx_error_deg"], marker="o", color="tab:orange")
ax1.set_xlabel("step")
ax1.set_ylabel("RX pointing error (deg)", color="tab:orange")
ax2 = ax1.twinx()
ax2.plot(one["step"], one["pr_dbm"], marker=".", color="tab:blue")
ax2.axhline(-30, ls="--", color="gray")             # RX sensitivity
ax2.set_ylabel("received power (dBm)", color="tab:blue")
fig.savefig("greedy_episode.png", dpi=110, bbox_inches="tight")
```

![One demo episode: pointing error and received power per step](images/01-greedy-episode.png)

*Orange: the RX error falls steadily from 125° as it turns toward the TX.
Blue: received power, with the −30 dBm sensitivity dashed.*

Two things stand out:

- **The power barely moves at first.** Far outside the beam, received power
  only creeps up, from about −57 to −52 dBm over 100° of turning. The beam
  model keeps a small slope there on purpose, so an RX without a compass
  (Part 2) still has something to climb.
- **Then it jumps.** Once the error drops below about 24°, the TX is inside
  the RX's main beam and the power rises fast. The link closes at about 10°
  error, well before perfect alignment, because of the 8.4 dB of margin from
  Part 0.

## Try this

Each of these takes a minute or two with the faster drawing settings. Press
**Clear** before each so the RX starts learning from scratch.

1. **Bigger steps.** Set **step (deg)** to 10 and train again. After training
   the RX needs about 12 to 15 steps instead of 25. Bigger turns cover the
   same angle in fewer moves; the price is coarser aim.
2. **Aim the TX off target.** In **Experiment**, set **TX pan offset** to 10
   and press **Apply**, then train. The best possible margin drops from 8.4 to
   3.2 dB, yet learning looks almost the same. With a compass, the RX still
   knows where the TX is, so the smaller target barely matters.
3. **Make the link impossible.** Set **TX pan offset** to 14 and press
   **Start**. The Status log warns that the link can't close even with
   perfect pointing (the margin would be about −1.9 dB). Every episode now
   runs the full 250 steps and fails; the log shows `no link` every 10th
   episode. Press **Stop** once you've seen a few. When training never
   succeeds, check the link budget first.

## Check your understanding

<details>
<summary>1. The success rate was close to 1.0 from the start. So what did the RX
learn in 400 episodes?</summary>

To find the link faster: from about 64 steps per episode at the start to
about 25 at the end. With pointing-error sensing, even the untrained RX
eventually stumbles into the beam within 250 steps; training makes it
efficient.
</details>

<details>
<summary>2. Why can the link close while the RX is still about 10° off?</summary>

The link only needs received power at or above the sensitivity. Perfect
alignment gives 8.4 dB to spare, and being 10° off costs less than that, so
the link is already up.
</details>

<details>
<summary>3. What does ε = 0.04 at the end of training mean?</summary>

The RX picks a random action 4% of the time and its best known action the
other 96%. Epsilon starts at 0.3 and is multiplied by 0.995 after each
episode, so 400 episodes bring it to about 0.04. Greedy demo sets it aside
completely.
</details>

## Troubleshooting

- **Training is very slow.** Raise **draw every N** and set **delay** to 0.
  Each redraw takes about a tenth of a second.
- **Every episode says `no link`.** The link budget can't close; the Status
  log will have warned you when you pressed **Start**. Check the TX pan
  offset, the TX power and the RX sensitivity.
- **"Q-table will reset on next Start", or a new `New Q-table` line.** You
  changed a setting that changes what the RX's table means (such as step size
  or sensing). That's expected: the next **Start** trains a new table from
  scratch.
- **Can't find the export.** It is under `exports/` in the folder you started
  `main.py` from, normally `src/rl_antenna_sim/exports/`.

## Next

In [Part 2](02-going-blind.md) you take away the compass: the RX will know
only its own pan and tilt, and must find the TX from received power alone.

For the details behind this part, see
[the RL method](../../src/README.md#the-reinforcement-learning-method) and
[exporting a run](../../src/README.md#exporting-a-run) in `src/README.md`.
