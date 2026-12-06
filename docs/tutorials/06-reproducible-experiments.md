# Part 6: Experiments you can reproduce

**Goal:** make runs you can repeat exactly, keep and reload what the RX
learned, and run a small parameter sweep from a script, with enough seeds to
tell a real effect from noise.
**Time:** about 40 minutes.
**You'll need:** Part 1 done, and `pandas` (`pip install pandas`).

Previous: [Part 5, Real antenna patterns](05-real-antenna-patterns.md) · [Tutorial index](README.md)

---

## Why this matters

Every number in these tutorials came from a run you can repeat. That's not
luck: the simulator is **deterministic**. Given the same settings and the same
**seed**, it makes exactly the same random choices (starting orientations,
exploration, TX drift) and produces exactly the same results, in the GUI or
from a script.

This part shows you how to use that: repeat a run, keep a trained Q-table, and
compare settings fairly.

## 1. Repeat a run exactly

1. In **RL Options**, set **seed** to 7, **episodes** to 100, **draw every N**
   to 100 and **delay** to 0. Press **Start**.
2. When it finishes, press **Export run** (scroll down to **Data**).
3. Press **Clear**, then **Start** and **Export run** again.

You now have two export folders. Compare them:

```python
# save as: compare_runs.py
import pandas as pd

a = pd.read_csv("exports/run_20261205_151822_search_error/episodes.csv")
b = pd.read_csv("exports/run_20261205_152040_search_error/episodes.csv")
cols = ["episode", "steps", "success", "final_rx_error_deg"]
print("identical" if a[cols].equals(b[cols]) else "different")
```

Set the two folder names to yours, save the script next to `main.py`, and run
`python compare_runs.py`. It prints `identical`. Every episode took the same
number of steps and ended in the same place.

**Forgot to set a seed?** You can still repeat the run. With **seed** blank,
the simulator picks one at random and records it: in the Status log
(`New Q-table (72, 55, 1, 5), seed 2918736451`) and in the export. Type that
number into **seed** to get the same run again.

## 2. Read the run's record

Each export's `run_config.json` holds everything needed to repeat the run:

```python
# save as: show_config.py
import json

run = "exports/run_20261205_151822_search_error"   # your folder
cfg = json.load(open(f"{run}/run_config.json"))

print("seed:          ", cfg["training"]["seed"])
print("experiment:    ", cfg["experiment"]["scenario"], "/",
      cfg["experiment"]["sensing"])
print("alpha, gamma:  ", cfg["hyperparameters"]["alpha"],
      cfg["hyperparameters"]["gamma"])
print("episodes run:  ", cfg["training"]["episodes_completed"])
print("settings from: ", cfg["settings_source"])
```

```text
seed:           7
experiment:     search / error
alpha, gamma:   0.3 0.9
episodes run:   100
settings from:  last Start
```

Two details worth knowing:

- **`settings_source` is `last Start`:** the file records the settings the run
  actually used, even if you edited fields afterwards.
- **`constants`** records the fixed design values (reward weights, the Track
  success threshold, the beam model), so a run stays explainable even if
  someone changes them in the code later.

## 3. Keep what the RX learned

Training is the slow part; a trained Q-table is worth keeping.

1. Train with seed 1 and 400 episodes (Part 1's run).
2. Press **Save Q** and save it as `q_part1.npz`.
3. Press **Clear**. The RX has forgotten everything.
4. Press **Load Q** and choose `q_part1.npz`. The Status log reports
   `Q-table loaded from q_part1.npz (episode 400, ε=0.040)`.
5. Run a 5-episode greedy demo. The RX finds the link straight away, with no
   retraining.

A Q-table only makes sense for the settings it was trained with: in Part 2,
the same pan/tilt bin meant different things to the pointing-error and blind
RX. So the file records its settings, and **Load Q** refuses a mismatch.
Switch **RX sensing** to *Encoder only*, press **Apply**, then **Load Q** the
same file:

![Load Q refusing a table trained with different settings](images/06-gui-load-mismatch.png)

*The Status log names exactly what differs:
`sensing was 'error', now 'encoder'`.*

## 4. From the GUI to a script

Running 15 experiments by clicking would take an afternoon. The simulator's
engine doesn't need the window, so you can drive it from a short Python
script. This one sets up exactly what the GUI starts with and repeats Part 1:

```python
# save as: run_one.py
from sim.antenna import Antenna
from sim.environment import AlignmentEnv
from rl.trainer import Trainer


def make_env():
    """The same setup the GUI starts with."""
    tx = Antenna("TX", (0.0, 0.0, 5.0), hpbw=15, tilt_limits=(-45, 45))
    rx = Antenna("RX", (18.0, 22.0, 8.0), hpbw=15, tilt_limits=(-45, 45))
    return AlignmentEnv(tx, rx, step_deg=5)


env = make_env()
tr = Trainer(env, alpha=0.3, gamma=0.9, epsilon=0.3, epsilon_decay=0.995,
             max_steps=250, seed=1)
tr.run(400)
tr.run(5, greedy=True)

train = [r for r in tr.episode_log if r["mode"] == "train"]
demo = [r for r in tr.episode_log if r["mode"] == "greedy"]
print("mean steps, episodes 1-50:  ", sum(r["steps"] for r in train[:50]) / 50)
print("mean steps, episodes 351-400:", sum(r["steps"] for r in train[-50:]) / 50)
print("last five training episodes:", [r["steps"] for r in train[-5:]])
print("greedy demo:                ", [r["steps"] for r in demo])
```

Save it in `src/rl_antenna_sim/` (next to `main.py`, so the imports work) and
run `python run_one.py`:

```text
mean steps, episodes 1-50:   64.52
mean steps, episodes 351-400: 24.84
last five training episodes: [50, 13, 9, 20, 26]
greedy demo:                 [11, 32, 38, 10, 36]
```

These are exactly Part 1's numbers with seed 1: the same last five episodes
as its screenshot, the same five demo episodes. The script and the GUI run the
same experiment.

## 5. A small sweep

Does the learning rate **alpha** matter? Try three values, each with five
seeds, and measure the trained RX with a 20-episode greedy demo:

```python
# save as: sweep.py
import csv
from statistics import mean

from sim.antenna import Antenna
from sim.environment import AlignmentEnv
from rl.trainer import Trainer


def make_env():
    """The same setup the GUI starts with."""
    tx = Antenna("TX", (0.0, 0.0, 5.0), hpbw=15, tilt_limits=(-45, 45))
    rx = Antenna("RX", (18.0, 22.0, 8.0), hpbw=15, tilt_limits=(-45, 45))
    return AlignmentEnv(tx, rx, step_deg=5)


def run(alpha, seed):
    tr = Trainer(make_env(), alpha=alpha, gamma=0.9, epsilon=0.3,
                 epsilon_decay=0.995, max_steps=250, seed=seed)
    tr.run(400)                        # train
    tr.run(20, greedy=True)            # then a 20-episode greedy demo
    train = [r for r in tr.episode_log if r["mode"] == "train"]
    demo = [r for r in tr.episode_log if r["mode"] == "greedy"]
    return {"alpha": alpha, "seed": seed,
            "train_steps_last50": mean(r["steps"] for r in train[-50:]),
            "demo_success": mean(r["success"] for r in demo),
            "demo_steps": mean(r["steps"] for r in demo)}


rows = []
for alpha in (0.1, 0.3, 0.9):
    for seed in range(1, 6):
        rows.append(run(alpha, seed))
        print(rows[-1])

with open("sweep_alpha.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
```

It takes a few minutes. Then summarize and plot:

```python
# save as: analyze_sweep.py
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("sweep_alpha.csv")
summary = df.groupby("alpha")[["demo_success", "demo_steps"]].agg(["mean", "std"])
print(summary.round(2))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for ax, col, label in ((axes[0], "demo_steps", "steps per demo episode"),
                       (axes[1], "demo_success", "demo success rate")):
    for i, (alpha, g) in enumerate(df.groupby("alpha")):
        ax.scatter([i] * len(g), g[col], color="tab:blue", alpha=0.6)
        ax.plot([i - 0.2, i + 0.2], [g[col].mean()] * 2, color="black")
    ax.set_xticks(range(3), [f"α = {a}" for a in sorted(df["alpha"].unique())])
    ax.set_ylabel(label)
fig.tight_layout()
fig.savefig("sweep_alpha.png", dpi=110)
```

```text
      demo_success       demo_steps
              mean   std       mean    std
alpha
0.1           1.00  0.00      24.08   1.87
0.3           1.00  0.00      24.89   2.30
0.9           0.88  0.14      51.81  30.84
```

![The alpha sweep, one dot per seed](images/06-sweep-alpha.png)

*Each dot is one seed; each black line is the mean of five.*

How to read it:

- **α = 0.1 and α = 0.3 are indistinguishable.** Their means differ by about a
  step, but the five seeds of each spread over several steps. With one seed
  each you could have "found" that either one was better.
- **α = 0.9 is genuinely worse.** Some seeds' trained policies fail demo
  episodes outright, and the spread is huge. Too high a learning rate lets each
  new experience overwrite what the table had learned, so some states end up
  with the wrong best action.

The general rule: **run several seeds and look at the spread before trusting a
difference.** Five is a reasonable minimum for a quick comparison like this.

## 6. Measure the right thing

The sweep measured the trained RX with a greedy demo, not with the training
episodes. That choice matters. Change `epsilon_decay` in `sweep.py` instead of
alpha and compare 0.995 (the default) with 0.999 (slower decay):

| ε decay | Training steps, last 50 episodes | Greedy demo steps |
| ------- | --------------------------------- | ----------------- |
| 0.995 | 25.8 | 24.9 |
| 0.999 | 30.9 | 24.3 |

(5 seeds each.)

Judged by the training episodes, slow decay looks clearly worse. But after 400
episodes it's still exploring: ε is about 0.2, so one action in five is
random. The policy it has learned is just as good. Training numbers mix what
the RX knows with how much it's still exploring; a greedy demo measures only
what it knows.

## Try this

1. **More seeds.** Change `range(1, 6)` to `range(1, 11)` in `sweep.py`. Do
   the means for α = 0.1 and 0.3 move closer together or further apart?
2. **Test an earlier claim.** Part 4 found the trained RX fastest at a 25°
   beamwidth, but only by about 1.5 steps. Sweep the RX's `hpbw=` in
   `make_env` (10, 25, 35) instead of alpha. Is that difference bigger than
   the seed-to-seed spread?
3. **Blind sweep.** Add `env.set_sensing("encoder")` in `make_env` and train
   2000 episodes. Is the blind RX more sensitive to alpha?

## Check your understanding

<details>
<summary>1. You ran an experiment last week with the seed field blank. How do you
repeat it exactly?</summary>

Open its export's `run_config.json` (or the Status log) and read the seed
under `training.seed`. Type it into **seed**, set the same experiment settings
(also in `run_config.json`), and run again.
</details>

<details>
<summary>2. One run with α = 0.1 needs 23 steps per demo episode, one with
α = 0.3 needs 26. Is α = 0.1 better?</summary>

You can't tell from one seed each: seed-to-seed spread at the same setting is
several steps. Run five or more seeds of each and compare the spread with the
difference.
</details>

<details>
<summary>3. Why measure with a greedy demo instead of the last training
episodes?</summary>

Training episodes still include random exploration, and how much depends on
ε. A greedy demo turns exploration off, so it measures only the learned
policy.
</details>

## Troubleshooting

- **`compare_runs.py` prints `different`.** Check that both runs had the same
  seed and every setting the same; `run_config.json` shows them side by side.
  A different number of episodes also counts.
- **`ModuleNotFoundError: No module named 'sim'`.** Save the scripts in
  `src/rl_antenna_sim/` and run them from there.
- **Load Q says the settings differ.** That's the protection from section 3.
  Change the named settings back to what the table was trained with.

## Next

[Part 7, Extending the simulator](07-extending-the-simulator.md) is for
developers: trying a new reward term and adding a sensing mode.

For the details behind this part, see
[the Q-learning update](../../src/README.md#q-learning-update),
[when a Q-table is reused](../../src/README.md#when-a-q-table-is-reused) and
[exporting a run](../../src/README.md#exporting-a-run) in `src/README.md`.
