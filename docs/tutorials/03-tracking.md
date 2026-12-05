# Part 3: Tracking a moving transmitter

**Goal:** keep a link up while the TX drifts, see which kinds of drift the RX
can fix, and find out what each sensing mode needs to follow a moving target.
**Time:** about 30 minutes.
**You'll need:** Parts 1 and 2 done.

Previous: [Part 2, Going blind](02-going-blind.md) · [Tutorial index](README.md)

---

## What changes in Track

In **Search** an episode ends as soon as the link closes. **Track** asks a
different question: once you have the link, can you keep it?

- The RX starts close to aligned: within ± the **drift size** of pointing
  straight at the TX.
- Every **drift every N steps** (30 by default) the TX drifts. The RX isn't
  told.
- Episodes always run the full **max steps/ep** (250), and what counts is
  **link uptime**: the share of steps with the link up. An episode is a
  success if the link was up for at least 70% of it.

There are two kinds of drift:

- **Beam:** the TX rotates in place, so its beam points a little away from the
  RX. The direction the RX should point **doesn't change**.
- **Position:** the TX moves around the RX (at the same distance) and keeps
  aiming at it. The direction the RX should point **does change**, so the RX
  has to follow.

## 1. Beam drift

1. In **Experiment**, set **Scenario** to *Track* and leave **Track drift** at
   *Beam* and **drift size** at 6. Press **Apply**.
2. In **RL Options**, set **seed** to 1, **episodes** to 300, **draw every N**
   to 100 and **delay** to 0. Leave **RX sensing** at *Pointing error*.
3. Press **Start**.

The Status log now reports uptime instead of steps:

```text
Episode 52: link held, up 96% of 250 steps (ε=0.231)
```

Over the last 100 training episodes the link is up about 96% of the time.
That sounds like good tracking, but compare it with an RX that never moves
at all: it keeps the link up 95% of the time.

The RX has nothing to track. Its best direction never changes, so the best
it can do is point at the TX and stay there. When the link drops, it's because
the TX's beam has swung away, and no amount of RX pointing fixes that. (At a
12° drift size, even a perfect pointer keeps the link up only 67% of the time,
for the same reason.)

## 2. Position drift

1. In **Experiment**, set **Track drift** to *Position* and **drift size** to
   12, and press **Apply**. (At the default 6°, an RX that holds still still
   keeps the link 93% of the time; 12° makes tracking matter.)
2. Press **Start** (still 300 episodes, pointing-error sensing).

![The scene just after a drift](images/03-scene-track-drift.png)

*Just after a drift: the TX has moved, the RX is now 14.6° off, and the link is
down. The RX's cone points along where the TX used to be.*

With pointing error, the RX handles this easily: link uptime is about 99%.
Each drift knocks it off target for a few steps, then it turns back on.

![The window after training with position drift](images/03-gui-position-error.png)

*Track, position drift, 12°, pointing error, seed 1: the last few training
episodes hold the link 94–100% of the time.*

For scale, an RX that never moves keeps the link only 54% of the time here,
and a perfect pointer 100%.

## 3. Blind tracking

1. Switch **RX sensing** to *Encoder only* and press **Apply**.
2. Set **episodes** to 600 and press **Start**.

With seed 1, uptime over the last 100 training episodes falls to about 63%,
and in a 5-episode greedy demo only 1 episode holds the link.

Think about what the blind RX sees after a drift: its own pan and tilt,
which haven't changed. Same state, same action. It has no way to notice that
anything happened. Its policy can only learn one spot to hold (the average
best spot), which is why it does barely better than not moving.

## 4. Give it the signal

1. Switch **RX sensing** to *Encoder + signal* and press **Apply**.
2. Train 600 episodes again, then run a 5-episode greedy demo.

Now the state includes a coarse link-margin reading. After a drift, the RX is
in the same pose but sees a different margin level, which is a different
state, so it can learn to search when the margin drops.

With seed 1, uptime over the last 100 training episodes rises to about 80%,
and 3 of the 5 demo episodes hold the link.

![The greedy demo with encoder + signal](images/03-gui-signal-demo.png)

*Encoder + signal on position drift: some demo episodes hold the link almost
all the time, others lose it after a drift and don't get it back.*

Better, but still well short of pointing error's 99%. The margin tells the RX
**that** it has lost the TX, not **where** the TX went, so after a drift it
has to search, and sometimes it searches the wrong way. Training longer
doesn't close the gap: across 3 seeds, uptime stayed between about 63% and
71% from 600 to 2000 episodes. The limit is what the RX can sense, not how
long it trains.

## 5. See it step by step

Export each of the four runs (**Export run** after each demo). This function
plots received power through a typical demo episode, the one with the median
uptime, and marks every TX drift with a red line:

```python
import pandas as pd
import matplotlib.pyplot as plt

def plot_episode(run, ax, title):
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

# your four export folders, in the order you ran them
runs = {"Beam drift 6°, pointing error": "exports/run_..._track_error",
        "Position drift 12°, pointing error": "exports/run_..._track_error",
        "Position drift 12°, encoder only": "exports/run_..._track_encoder",
        "Position drift 12°, encoder + signal":
            "exports/run_..._track_encoder_signal"}

fig, axes = plt.subplots(4, 1, figsize=(8, 9.5), sharex=True)
for ax, (label, run) in zip(axes, runs.items()):
    plot_episode(run, ax, label)
axes[-1].set_xlabel("step")
fig.tight_layout()
fig.savefig("power_traces.png", dpi=110)
```

![Received power through one demo episode for each experiment](images/03-power-traces.png)

Read it top to bottom:

1. **Beam drift.** Each drift moves the power to a new level, up or down,
   and the RX can't change that. The fast zigzag is the RX stepping back and
   forth between two neighbouring poses 5° apart, both close to the best.
2. **Position drift, pointing error.** Each drift causes a dip that recovers
   within a few steps.
3. **Encoder only.** The power falls at a drift and **stays** there. The RX
   doesn't move: as far as it can tell, nothing happened.
4. **Encoder + signal.** After the first drift the RX searches and recovers.
   Later, a drift pushes the power down again and the RX settles too early.

And over the whole of training:

```python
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
fig.savefig("uptime_compare.png", dpi=110, bbox_inches="tight")
```

![Link uptime during training for the three sensing modes](images/03-uptime-compare.png)

*Pointing error is near 100% almost at once. The two blind modes start above
"holding still" and level off; the margin reading keeps encoder + signal about
15 points higher.*

## What you found

Link uptime in the greedy demo, averaged over 3 seeds (so a little different
from seed 1's training numbers above):

| | Hold still | Pointing error | Encoder only | Encoder + signal | Perfect pointer |
| --- | --- | --- | --- | --- | --- |
| Beam drift, 6° | 95% | 92% | 93% | 94% | 98% |
| Position drift, 12° | 54% | 99% | 54% | 71% | 100% |

- **Beam drift isn't a tracking problem.** The RX can't do better than holding
  still, because what moved is the TX's aim.
- **Position drift is.** An RX that knows its pointing error tracks it almost
  perfectly.
- **A blind RX can't track** with only its own pose: it can't notice a drift.
- **A link-margin reading helps** it notice, but not find the TX again
  reliably.

"Hold still" and "Perfect pointer" are fixed reference policies, not things
you can train in the GUI; `images/make_images.py` computes them.

## Try this

1. **Small position drift.** Set **drift size** back to 6 with *Position*
   drift. Holding still now keeps the link 93% of the time, and the blind
   modes do no better (88–92%). When drift is small, tracking barely matters.
2. **Big beam drift.** Set *Beam* drift with **drift size** 12. Uptime drops to
   about 50–60% whatever the RX senses, and even a perfect pointer gets only
   67%. When the TX's beam swings that far, there isn't enough margin left for
   any RX pointing to save the link: that's a link-budget problem, the subject
   of Part 4.

## Check your understanding

<details>
<summary>1. With beam drift, why can't the RX do much better than holding still?</summary>

The TX's beam swings away, but the TX itself doesn't move, so the direction
the RX should point never changes. Once the RX is pointing at the TX, there's
nothing left for it to do; the link drops only when the TX's own aim is off.
</details>

<details>
<summary>2. Why can't an encoder-only RX notice a position drift?</summary>

Its state is its own pan and tilt, and a drift doesn't change those. Before
and after the drift it's in the same state, so it takes the same action.
</details>

<details>
<summary>3. The margin reading lets the RX notice a drift. Why doesn't it reach
pointing error's 99%?</summary>

It knows the link got worse, but not which way the TX moved. It has to search,
and with only a coarse margin level to go on, it sometimes searches the wrong
way or settles too early. More training doesn't fix missing information.
</details>

## Troubleshooting

- **The log still says `link up in 250 steps`.** That's the Search format;
  check that **Scenario** is *Track* and you pressed **Apply**.
- **Uptime is about 95% whatever I do.** You're probably on beam drift or a
  6° drift size, where tracking barely matters. Use *Position* and 12°.
- **Training is slow.** Track episodes always run all 250 steps. Use **draw
  every N** of 100 or more.

## Next

In [Part 4](04-link-budget.md) you open up the link budget: distance, power,
frequency, sensitivity and beamwidth, and how to work out the margin by hand.

For the details behind this part, see
[scenarios and TX drift](../../src/README.md#scenarios-and-tx-drift) and
[sensing modes](../../src/README.md#sensing-modes-privileged-vs-blind) in
`src/README.md`.
