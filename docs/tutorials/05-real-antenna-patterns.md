# Part 5: Real antenna patterns

**Goal:** replace the ideal cone with a measured or simulated antenna pattern,
read what it does to the link, and see why a real beam can trap the learning
RX.
**Time:** about 30 minutes.
**You'll need:** Parts 1 and 4 done. NumPy for the last exercise.

Previous: [Part 4, The link budget](04-link-budget.md) · [Tutorial index](README.md)

---

## Pattern files

So far each antenna has been an ideal 15° cone: a smooth beam that falls off
evenly in every direction. Real antennas aren't like that. A **radiation
pattern** lists an antenna's gain in every direction, usually exported from an
electromagnetic simulator such as HFSS or from a measurement chamber.

The simulator reads patterns as CSV files with three columns:

```csv
Phi[deg],Theta[deg],dB(GainTotal)
-180,0,3.28018
-178,0,3.28018
...
```

- **phi** and **theta** are the direction (degrees), on a complete grid: every
  phi with every theta.
- **gain** is in dBi.
- Column names containing `phi`, `theta` or `gain` are found automatically;
  otherwise the first three columns are used in that order. HFSS exports work
  as they are.

The repository includes one: `src/rl_antenna_sim/tests/data/sample_pattern.csv`,
a patch antenna.

When you load a pattern, the simulator turns it so its **strongest direction
points along the antenna's boresight**, and then uses the full 3-D pattern for
the gain toward the other antenna.

## 1. Load the sample pattern

1. Open the **Patterns** tab and press **Load TX CSV**. Choose
   `sample_pattern.csv`.
2. Scroll down and press **Load RX CSV**. Choose the same file.

![The Patterns tab with the sample pattern on both antennas](images/05-gui-patterns-loaded.png)

*Both antennas now use the sample pattern. In the 3D scene, the cones have
widened to match its beam.*

The Status log tells the story in three lines per antenna:

```text
RX pattern loaded — sample_pattern.csv: peak 3.53 dBi, HPBW 96° (el) x 78° (az)
RX sensitivity auto-set to -65.8 dBm (6 dB below best-aligned Pr -59.8 dBm)
Link budget, RX perfectly aligned: Pt 10.0 + Gt 3.5 + Gr 3.5 − FSPL 76.8 (28.6 m, 5.8 GHz) = Pr -59.8 dBm, margin +6.0 dB
```

- **Peak gain 3.5 dBi**, against 22.6 dBi for the 15° cone: a small patch has
  a broad, weak beam.
- With so much less gain on both ends, the best received power falls from
  −21.6 to −59.8 dBm. At the default −30 dBm sensitivity the link could never
  close, so loading a pattern **recalibrates** the RX sensitivity to sit
  **calibration margin** dB (6 by default) below the best-aligned power. That's
  why the margin is now exactly +6.0 dB.

The polar plots show the pattern's two principal cuts, with 0° at the peak:

![Polar cuts of the sample pattern](images/05-polar-sample.png)

*About 96° wide in elevation and 78° in azimuth, with ripples and a weak lobe
toward the back.*

## 2. Where the link closes now

In Part 4 the link closed within about 12.5° of the TX. With the pattern, the
picture is very different:

![Margin around the TX direction for the cone and the pattern](images/05-margin-map.png)

*Margin at each RX pan and tilt error, TX aimed. The link is up inside the
black line: a small ellipse for the cone, a broad band for the pattern.*

- The link-up region is about **18 times larger**: roughly 9,100 square degrees
  against 500.
- It's **lopsided**: from 63° off on one side to 56° on the other. A real
  pattern isn't symmetric.
- It spans the whole tilt range shown, so it's mainly the pan error that
  decides whether the link is up.

That suggests learning should be easy. It isn't.

## 3. Train with the patterns

In **RL Options** set **seed** to 1, **draw every N** to 100 and **delay** to
0, and press **Start** (400 episodes, pointing-error sensing). The run is
slower than with the cone: the 3-D pattern lookup takes more work per step.

With seed 1, training succeeds in only 80% of the last 100 episodes, compared
with 100% for the cone. Run a 5-episode greedy demo:

![The greedy demo with patterns](images/05-gui-pattern-demo.png)

*Seed 1: two demo episodes succeed in 1 step, one in 17, and two run out of
steps with the RX stuck 120° away from the TX.*

Two things are going on:

- **Some episodes are over at once.** The link-up region is so wide that the RX
  sometimes starts inside it (44° and 53° off, in two of these episodes).
- **Others never finish.** The RX turns to a spot about 120° from the TX and
  stays there until the 250 steps run out.

Across 5 seeds the trained RX closes the link in **75%** of demo episodes,
against 100% with the cone. The blind RX (Encoder only, 2000 episodes) does no
better: **69%**.

Nearly all failures (49 of 51) end with the RX parked 114–172° off target.
`05-margin-profile.png`, below, shows why: behind the antenna, the real pattern
has bumps several dB high. The reward pays for any rise in the RX's own gain,
and that outweighs the small reward for reducing pointing error, so the RX
learns to climb the nearest bump and stay there.

## 4. Why: bumps behind the antenna

Here is the margin all the way round in pan:

![Margin around a full circle of pan, cone and pattern](images/05-margin-profile.png)

*The cone falls smoothly in every direction. The pattern has a broad peak in
front, then ripples behind: nulls near −135° and +165°, and small local peaks,
including straight behind at ±180°.*

Recall the reward from Part 1. Besides the bonus for closing the link and a
small reward for reducing pointing error, it rewards any **rise in the RX's own
gain** toward the TX. With the cone, a rise in gain always means the RX turned
the right way. With the pattern, each bump behind the antenna is worth several
dB, more than the pointing-error reward for a step, so the RX climbs the
nearest bump and stays there, exactly where the failed episodes end.

The blind RX is rewarded for rises in received power, so the same bumps trap
it too.

This isn't a bug in the pattern code. A smooth pattern with no bumps trains as
well as the cone (see "Make your own pattern" below). It's a reminder that a
reward which looks sensible for an ideal beam can mislead a learner when the
antenna is real.

The simulator keeps this reward on purpose. Tuning the reward around one
pattern's bumps would only move the problem to the next pattern; a real antenna
calls for a learner that can get past a local maximum, which tabular Q-learning
with a greedy policy can't. That's an open problem for more capable algorithms,
and the sample pattern is a ready-made test case for them.

## 5. Does a bigger margin help?

In the **Patterns** tab, set **calibration margin** to 12 and press
**Recalibrate now**, then retrain. More of the sphere now closes the link:

| Calibration margin | Demo success (pointing error, 5 seeds) | Steps per demo episode |
| ------------------ | -------------------------------------- | ---------------------- |
| 6 dB (default) | 75% | 71 |
| 12 dB | 89% | 33 |
| 20 dB | 99% | 4 |

At 20 dB the problem seems to vanish, but look at the steps: 4. The link
closes almost everywhere, so the RX hardly has to move. A bigger margin hides
the trap; it doesn't teach the RX to avoid it. (The blind RX gains too: 69% →
86% at 12 dB.)

## Make your own pattern

Writing a pattern file is a good way to see how the simulator reads one. This
script makes an elliptical beam, 40° wide in pan and 20° in tilt, with a 10 dBi
peak:

```python
import numpy as np

# An elliptical beam: 40° wide in pan, 20° in tilt, 10 dBi at the peak.
# The peak points along the pattern's +z axis (theta = 0), which the
# simulator puts on the antenna's boresight.
rows = ["phi,theta,gain"]
for phi in range(-180, 181, 2):
    for theta in range(0, 181, 2):
        p = np.radians(phi)
        gain = 10 - 12 * ((theta * np.cos(p) / 40) ** 2 +
                          (theta * np.sin(p) / 20) ** 2)
        rows.append(f"{phi},{theta},{max(gain, -30):.2f}")

with open("my_pattern.csv", "w") as f:
    f.write("\n".join(rows) + "\n")
print(f"wrote my_pattern.csv ({len(rows) - 1} rows)")
```

Load it with **Load RX CSV** (press **Revert TX to cone** first if you want
only the RX to change). The Status log should report exactly what you built:

```text
RX pattern loaded — my_pattern.csv: peak 10.00 dBi, HPBW 20° (el) x 40° (az)
```

Train 400 episodes with pointing-error sensing. This smooth pattern has no
bumps behind it, and the RX learns it as well as the cone: 100% demo success
in about 23 steps (5 seeds).

## Try this

1. **One pattern only.** Revert the TX to the cone and keep the pattern on the
   RX. The link budget line shows Gt back at 22.6 dBi. Does the RX still get
   trapped? (Yes: over 5 seeds, 72% demo success, with the failures stuck
   behind the antenna. The RX's own pattern is what shapes its reward.)
2. **Revert both.** Press both **Revert … to cone** buttons. The RX
   sensitivity goes back to −30 dBm by itself, and the budget line shows the
   familiar +8.4 dB.
3. **Add bumps.** In the script above, add a ripple after the `max(...)`,
   for example `gain = max(gain, -30) + 3 * np.cos(np.radians(4 * theta))`,
   and train again. Demo success falls from 100% to about 78% (5 seeds), with
   the failed episodes stuck around 80° and 170° from the TX, on the bumps you
   added.

## Check your understanding

<details>
<summary>1. Why does loading a pattern change the RX sensitivity?</summary>

The pattern's peak gain is much lower than the cone's, so the best received
power drops by tens of dB. Without recalibration the link could never close.
The simulator sets the sensitivity **calibration margin** dB below the best
achievable power so the experiment stays possible.
</details>

<details>
<summary>2. The link-up region is 18 times larger with the pattern. Why does
the RX fail more often?</summary>

The region in front is larger, but behind the antenna the pattern has bumps.
The reward pays for rises in the RX's own gain, so the RX can learn to climb
a bump behind it and stay there, out of the link-up region.
</details>

<details>
<summary>3. A 20 dB calibration margin gives 99% success. Is the problem solved?</summary>

No. At 20 dB the link closes from almost any direction, so the RX barely has to
move (about 4 steps). The trap is still there; the experiment just stopped
testing for it.
</details>

## Troubleshooting

- **"CSV is not a complete phi x theta grid".** Every phi needs every theta.
  Check for a missing row or a stray value.
- **"No numeric rows found in CSV".** The file isn't comma-separated, or the
  numbers are quoted. Save it as plain CSV.
- **The link can't close after loading.** The log says so in red. Increase the
  **calibration margin** and press **Recalibrate now**, or check the geometry
  and TX power.
- **Training is much slower.** That's the 3-D pattern lookup. Raise **draw
  every N**.

## Next

[Part 6, Experiments you can reproduce](06-reproducible-experiments.md):
seeds, saved Q-tables, exports and a small parameter sweep.

For the details behind this part, see
[radiation patterns](../../src/README.md#radiation-patterns) and
[the reward](../../src/README.md#reward) in `src/README.md`.
