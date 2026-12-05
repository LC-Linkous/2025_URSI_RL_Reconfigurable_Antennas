# Part 2: Going blind

**Goal:** take away the RX's compass, train it from received power alone, and
find out what a "blind" policy really learns, and where it breaks.
**Time:** about 25 minutes.
**You'll need:** Part 1 done, and its export folder for the comparison step.

Previous: [Part 1, Your first training run](01-first-training-run.md) · [Tutorial index](README.md)

---

## What changes

In Part 1 the RX was told its pointing error at every step: "38° too far left,
6° too high". A real receiver doesn't get that. It knows where its own motors
are (from their encoders) and how strong the signal is, and that's all.

**Encoder only** sensing gives the RX exactly that:

- **What it sees:** its own pan and tilt, nothing about where the TX is.
- **What it's rewarded for:** a rise in received power, a small penalty per
  step, and the large bonus when the link closes. Nothing in the reward hints
  at the TX's direction either.

So the RX has to discover, by trial and error, which way to turn from each
pose. Can it?

## 1. Set up

1. In **Experiment**, set **RX sensing** to *Encoder only, RX discovers it
   blind* and press **Apply**. The Status log says
   `Experiment changed — Q-table will reset on next Start.`
2. In **RL Options**, set:
   - **episodes:** 2000 (blind learning needs more episodes; see step 4)
   - **draw every N:** 50, **delay (ms):** 0
   - **seed (optional):** 1, to match the numbers on this page

## 2. Train

Press **Start**. The Status log shows:

```text
New Q-table (72, 19, 1, 5), seed 1
Starting training: 2000 episodes ...
```

The table is smaller than Part 1's. Its states are the RX's own pan, in 5°
steps all the way round (72), and its own tilt from −45° to +45° (19): 1,368
poses, against 3,960 pointing-error bins in Part 1. The title now says
`[search · blind (encoder)]`.

![A frame from blind training](images/02-scene-blind-training.png)

*Early blind training (episode 5, step 40). The scene looks the same as in
Part 1; only what the RX is told has changed.*

With these settings the run takes a few minutes. As before, watch the step
counts in the Status log: they start around 60 and fall to the low 20s. With
seed 1 the RX closes the link in every one of the 2000 episodes.

## 3. Watch what it learned

Turn on **Greedy demo**, set **episodes** to 5 and press **Start**. With
seed 1 the demo episodes take 15, 17, 37, 9 and 13 steps, all with the link
up.

![The greedy demo after blind training](images/02-gui-blind-demo.png)

*The blind RX's greedy demo: five episodes, all closing the link.*

That's as good as Part 1. Without a compass.

## 4. Compare with Part 1

Press **Export run** (in the **Data** section of RL Options), then plot both
runs together. Set the two folder names to your Part 1 and Part 2 exports:

```python
import pandas as pd
import matplotlib.pyplot as plt

runs = {"pointing error (Part 1)": "exports/run_20261204_191649_search_error",
        "encoder only (Part 2)": "exports/run_20261204_201530_search_encoder"}

fig, ax = plt.subplots(figsize=(7, 4))
for label, folder in runs.items():
    ep = pd.read_csv(f"{folder}/episodes.csv")
    train = ep[ep["mode"] == "train"]
    ax.plot(train["episode"], train["steps"].rolling(50).mean(),
            label=label)
ax.set_xlabel("episode")
ax.set_ylabel("steps to close the link\n(50-episode average)")
ax.legend()
fig.savefig("compare_steps.png", dpi=110, bbox_inches="tight")
```

![Steps per episode, pointing error vs encoder only](images/02-compare-steps.png)

*Part 1 stops at 400 episodes. Over those 400 the two curves are almost on
top of each other.*

Blind learning keeps up for two reasons:

- **Received power still points the way.** Part 1 showed power creeping up
  as the RX turns toward the TX, then jumping inside the main beam. "Turn
  whichever way the power rises" is nearly as good as a compass.
- **The blind table is smaller.** 1,368 poses to learn against 3,960
  pointing-error bins.

Where blind learning does cost something is **reliability**. Across 5 seeds,
after 100 training episodes the pointing-error RX closed the link in 100% of
demo episodes and the blind RX in 98%. The blind RX's occasional failure is a
pose it hasn't learned well, where it turns back and forth until the 250 steps
run out. It takes about 2000 episodes before every demo episode succeeds,
which is why this part trains for 2000.

## 5. Look inside the table

What did the blind RX actually learn? Press **Save Q**, save the table as
`q_encoder.npz` next to `main.py`, and draw its best action at every pose:

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

Q = np.load("q_encoder.npz")["rx_Q"]       # (72, 19, 1, 5)
q = Q[:, :, 0, :]                           # drop the distance bin
best = q.argmax(axis=-1)                    # best action per pose
unseen = (q == 0).all(axis=-1)              # never visited
pans = -180 + 5 * np.arange(q.shape[0])
tilts = -45 + 5 * np.arange(q.shape[1])
names = ["pan −", "pan +", "tilt −", "tilt +", "hold"]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "black"]

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.imshow(np.ma.masked_where(unseen, best).T, origin="lower",
          aspect="auto", cmap=ListedColormap(colors), vmin=-0.5, vmax=4.5,
          interpolation="nearest",
          extent=[pans[0] - 2.5, pans[-1] + 2.5,
                  tilts[0] - 2.5, tilts[-1] + 2.5])
ax.plot(140.7, -6.0, marker="*", ms=16, color="gold",
        markeredgecolor="black")            # direction of the TX
for n, c in zip(names, colors):
    ax.plot([], [], "s", color=c, label=n)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
ax.set_xlabel("RX pan (deg)")
ax.set_ylabel("RX tilt (deg)")
fig.savefig("policy_map.png", dpi=110, bbox_inches="tight")
```

![The blind RX's best action at every pan and tilt](images/02-policy-map.png)

*Each square is one pose the RX can be in; its colour is the action the RX
would take there. The star is the direction of the TX (pan 141°, tilt −6°).
White squares were never visited.*

The map is easy to read:

- **The big split is at about −40° pan.** Left of it, the RX pans one way;
  right of it, the other. −40° is directly opposite the TX (141° − 180°), so
  from every pose the RX turns the **shorter way round** to the TX. Nobody told
  it that; it fell out of the reward for closing the link in fewer steps.
- **Near the star, tilt and hold take over.** Once the pan is about right, the
  RX fixes its tilt and stops.
- **Mostly-uniform regions are speckled.** Poses far from the TX that were
  visited rarely have noisier choices. They matter little, because the RX
  passes through them only briefly.

Look at the star again. This map is about **one place**: "the TX is at 141°,
−6°". Which leads to the catch.

## 6. The catch: move the RX

1. In **RX Node**, change **x** from 18 to −18, scroll down and press
   **Apply**. The RX now sits on the other side of the TX. Moving a node keeps
   the Q-table, so the RX still has everything it learned.
2. In **RL Options**, keep **Greedy demo** on and **episodes** at 5, and press
   **Start**.

Every demo episode now ends with `no link in 250 steps`.

![The greedy demo after moving the RX](images/02-gui-moved-demo.png)

*The same trained table, after moving the RX: five episodes, no link.*

![Where the moved RX ends up](images/02-scene-moved.png)

*The RX has gone to pan 142°, tilt −11°, where the TX **used** to be. The TX
is now at pan −141°.*

The blind RX didn't learn "find the TX". It learned "go to 141°, −6°", the
only thing its state and reward could teach it about this layout. Move either
antenna and the map is wrong.

The pointing-error RX from Part 1 doesn't have this problem. Its state is
"how far off am I", which means the same thing wherever the antennas are. In
the same move test it still closed the link in every demo episode, for all 5
seeds.

## Try this

Press **Clear** and set **x** back to 18 (and **Apply**) before each, unless
the exercise says otherwise.

1. **Check the contrast yourself.** Switch **RX sensing** back to *Pointing
   error*, train 400 episodes, then move the RX to x = −18 and run a 5-episode
   greedy demo. It still finds the link.
2. **Encoder + signal.** Switch **RX sensing** to *Encoder + signal* and
   train 2000 episodes. The table gains a fifth dimension,
   `(72, 19, 1, 5, 5)`, for five link-margin levels. In Search it learns a
   little more slowly at first (more to fill in) and ends up in the same
   place. The margin reading earns its place when the TX moves (Part 3),
   though it only gets the blind RX part of the way.
3. **Stop early.** Train only 200 episodes blind, then run a 20-episode greedy
   demo. About 19 in 20 succeed. If one runs to 250 steps, set **draw every N**
   to 1 and replay it: you'll see the back-and-forth on a pose the table
   hasn't learned yet.

## Check your understanding

<details>
<summary>1. The blind RX is never told where the TX is. How does it still learn
to turn toward it?</summary>

Through the reward. Turning toward the TX raises received power, which is
rewarded, and closing the link earns a large bonus. Over many episodes the
table records which turn, from each pose, led to those rewards.
</details>

<details>
<summary>2. Why does the blind RX turn the shorter way round?</summary>

Every step costs a small penalty, and the link bonus comes sooner on the
shorter route. Poses on each side of the point opposite the TX (−40° pan)
learned whichever direction reached the link in fewer steps.
</details>

<details>
<summary>3. After moving the RX, the pointing-error RX still works and the blind RX
doesn't. Why?</summary>

The pointing-error state is relative ("I'm 38° off"), so it means the same
thing in any layout. The blind state is absolute ("I'm at pan 100°"), and the
best action at pan 100° depends on where the TX is. The blind table encodes
one layout.
</details>

<details>
<summary>4. If blind learning is this good, why use 2000 episodes instead of
400?</summary>

For reliability. After a few hundred episodes a few poses are still poorly
learned, and a demo that starts near one can fail. Around 2000 episodes every
demo episode succeeds.
</details>

## Troubleshooting

- **No `Experiment changed` message.** Press **Apply** in the Experiment tab
  after changing **RX sensing**.
- **Training takes too long.** Raise **draw every N** further (100 is fine);
  the early, long episodes are most of the time.
- **The policy map is all one colour or mostly white.** Check that you saved
  the table **after** training, and that `Q.shape` is `(72, 19, 1, 5)`. A
  table from Part 1 has shape `(72, 55, 1, 5)` and means something else.
- **The move test still finds the link.** Make sure **RX sensing** is still
  *Encoder only*, and that you pressed **Apply** in the RX Node tab after
  changing **x**.

## Next

In [Part 3](03-tracking.md) the TX moves during an episode: Track, with beam
and position drift, and what each sensing mode needs to follow it.

For the details behind this part, see
[sensing modes](../../src/README.md#sensing-modes-privileged-vs-blind) and
[the state](../../src/README.md#state) in `src/README.md`.
