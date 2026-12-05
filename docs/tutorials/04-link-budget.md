# Part 4: The link budget

**Goal:** work out the link budget by hand, see how distance, power,
frequency, sensitivity and beamwidth change it, and learn what the margin
means for an RX trying to point.
**Time:** about 30 minutes.
**You'll need:** Part 1 done. A calculator, or Python, for the hand
calculation.

Previous: [Part 3, Tracking a moving transmitter](03-tracking.md) · [Tutorial index](README.md)

---

## The budget in one line

Whether the link closes comes down to one sum, in decibels:

```text
Pr = Pt + Gt + Gr − FSPL        received power, dBm
margin = Pr − sensitivity       the link is up when margin ≥ 0
```

- **Pt:** transmit power (TX Node tab), 10 dBm by default.
- **Gt, Gr:** each antenna's gain toward the other, in dBi. A narrower beam
  has more gain when it's pointed right.
- **FSPL:** free-space path loss, which grows with distance and frequency.
- **sensitivity:** the weakest signal the RX can use (RX Node tab), −30 dBm
  by default.

The simulator now writes this sum to the Status log every time something in
it changes. Start the simulator and look at the second line:

```text
Link budget, RX perfectly aligned: Pt 10.0 + Gt 22.6 + Gr 22.6 − FSPL 76.8 (28.6 m, 5.8 GHz) = Pr -21.6 dBm, margin +8.4 dB
```

That's the best this setup can do, with both antennas pointed exactly at each
other: 8.4 dB to spare, the same number you met in Part 0.

## 1. Work it out by hand

Every term comes from a short formula:

| Term | Formula | Default |
| ---- | ------- | ------- |
| Distance | straight line between the antennas | √(18² + 22² + 3²) = 28.58 m |
| Wavelength | λ = c / f | 3×10⁸ / 5.8×10⁹ = 5.17 cm |
| Path loss | FSPL = 20·log₁₀(4πd / λ) | 76.8 dB |
| Peak gain | G₀ = 10·log₁₀(41253 / HPBW²) | 41253 / 15² → 22.6 dBi |
| Received power | Pt + Gt + Gr − FSPL | 10 + 22.6 + 22.6 − 76.8 = −21.6 dBm |
| Margin | Pr − sensitivity | −21.6 − (−30) = +8.4 dB |

The peak-gain formula spreads the power over a beam HPBW degrees wide: 41253
is the number of square degrees in a full sphere.

Or in Python:

```python
import math

c = 299_792_458                      # speed of light, m/s
f = 5.8e9                            # frequency, Hz
d = math.dist((0, 0, 5), (18, 22, 8))   # TX and RX positions, m
lam = c / f                          # wavelength, m
fspl = 20 * math.log10(4 * math.pi * d / lam)
g0 = 10 * math.log10(41253 / 15**2)  # 15° beam, each antenna
pr = 10 + g0 + g0 - fspl             # Pt + Gt + Gr - FSPL
margin = pr - (-30)                  # minus the RX sensitivity
theta = 15 * math.sqrt(margin / 12)  # closing angle (next section)

print(f"d {d:.2f} m, wavelength {lam*100:.2f} cm, FSPL {fspl:.1f} dB")
print(f"G0 {g0:.1f} dBi, Pr {pr:.1f} dBm, margin {margin:+.1f} dB")
print(f"closes up to {theta:.1f} deg of RX error")
```

```text
d 28.58 m, wavelength 5.17 cm, FSPL 76.8 dB
G0 22.6 dBi, Pr -21.6 dBm, margin +8.4 dB
closes up to 12.6 deg of RX error
```

## 2. What the margin buys: the closing angle

The margin is how much gain the RX can afford to lose by pointing badly. The
beam model loses gain as **12·(θ / HPBW)²** dB at θ degrees off target (−3 dB
at half the beamwidth, by definition). So the link stays up while

```text
12·(θ / HPBW)² ≤ margin    →    θ ≤ HPBW · √(margin / 12)
```

With the defaults that's 15 · √(8.4 / 12), about **12.5°**. Call it the
**closing angle**: point within it and the link is up.

![Gain lost against pointing error, with two margins](images/04-closing-angle.png)

*The orange curve is the gain the RX loses as it turns away from the TX. The
link stays up until that loss reaches the margin: 12.5° with the default
8.4 dB, only 6.7° with 2.4 dB.*

This is why the demo in Part 1 closed the link with the RX still about 10° off:
inside 12.5°, the link is already up.

## 3. Turn the knobs

Try each change below, read the new **Link budget** line, then put the value
back before the next one. Node changes need **Apply** at the bottom of the
RX Node or TX Node tab (scroll down); frequency needs **Apply** in RL Options.

| Change | What it does | Pr | Margin | Closes up to |
| ------ | ------------ | -- | ------ | ------------ |
| Defaults | | −21.6 dBm | +8.4 dB | 12.5° |
| RX twice as far: x, y, z = 36, 44, 11 | FSPL +6.0 dB | −27.6 dBm | +2.4 dB | 6.7° |
| Frequency 2.4 GHz | FSPL −7.7 dB | −13.9 dBm | +16.1 dB | 17.3° |
| TX power 16 dBm | Pt +6 dB | −15.6 dBm | +14.4 dB | 16.4° |
| RX sensitivity −40 dBm | threshold 10 dB lower | −21.6 dBm | +18.4 dB | 18.5° |
| RX sensitivity −20 dBm | threshold 10 dB higher | −21.6 dBm | −1.6 dB | never |

![The RX Node tab and Status log after two budget changes](images/04-gui-budget-log.png)

*After moving the RX twice as far away (margin +2.4 dB), then raising its
sensitivity to −20 dBm: the line turns red and says the link can't close.*

Three rules of thumb fall out of the table:

- **Doubling the distance costs 6 dB** (20·log₁₀ 2). The RX position above is
  exactly twice as far from the TX.
- **Path loss scales with frequency the same way:** 5.8 → 2.4 GHz saves
  20·log₁₀(5.8 / 2.4) = 7.7 dB.
- **Every dB in Pt or sensitivity is a dB of margin**, one for one.

One caution about frequency: in this simulator an antenna's gain depends only
on its beamwidth, so lowering the frequency only lowers the path loss. A real
antenna of fixed size gets a wider beam and less gain at a lower frequency,
which gives some of that saving back.

## 4. Does the margin change learning?

Less than you might expect. Training each setup with pointing-error sensing
(400 episodes, 5 seeds), the trained RX needs, per episode:

| Setup | Closes up to | Steps per episode, last 50 |
| ----- | ------------ | --------------------------- |
| RX twice as far | 6.7° | about 27 |
| Defaults | 12.5° | about 26 |
| 2.4 GHz | 17.3° | about 25 |
| Sensitivity −40 dBm | 18.5° | about 24 |

A wider closing angle saves the RX roughly one 5° step, because it can stop
turning a little sooner. The blind RX from Part 2 behaves the same way: at the
thin 2.4 dB margin it needs about 2 steps more, and still succeeds in every
demo episode after 2000 training episodes.

So the margin decides **whether** the link can close and **how precisely** the
RX must point. As long as the link can close, the RX learns to find it at
about the same speed.

## 5. The beamwidth trade-off

A narrower beam has more gain, so more margin, but it also loses gain faster
as the RX turns away. Which wins? Change the RX's **HPBW° (cone)** (RX Node
tab) and watch:

| RX beamwidth | Gr | Margin | Closes up to |
| ------------ | -- | ------ | ------------ |
| 10° | 26.2 dBi | +12.0 dB | 9.9° |
| 15° (default) | 22.6 dBi | +8.4 dB | 12.5° |
| 20° | 20.1 dBi | +5.9 dB | 14.0° |
| 25° | 18.2 dBi | +4.0 dB | 14.3° |
| 30° | 16.6 dBi | +2.4 dB | 13.4° |
| 35° | 15.3 dBi | +1.1 dB | 10.3° |

![Closing angle and margin against RX beamwidth](images/04-beamwidth-tradeoff.png)

*The margin (dashed) falls steadily as the beam widens, but the closing angle
(purple) peaks near 24°. The dots are the simulator; the curve is the formula
from section 2.*

There's a sweet spot. Below it, the beam is so narrow that even a big margin
only covers a few degrees. Above it, the beam is so weak that there's almost no
margin left. Here it sits around 24°; for your own link it depends on the
margin you start with.

Learning follows the same curve, just faintly. Over 5 seeds, the trained RX
needed the fewest steps at 25° (about 24.9) and the most at 10° and 35° (about
26.4).

## Check your understanding

<details>
<summary>1. You move the RX three times as far away. How much margin do you
lose?</summary>

20·log₁₀(3) ≈ 9.5 dB. With the default 8.4 dB to start with, the margin goes
negative and the link can never close.
</details>

<details>
<summary>2. The margin is 3 dB with a 15° RX beam. Roughly how far off can the
RX point?</summary>

15 · √(3 / 12) = 7.5°. (TX perfectly aimed.)
</details>

<details>
<summary>3. Why does a wider beam help the RX at first, then hurt?</summary>

A wider beam loses gain more slowly as the RX turns away, so a given margin
covers more angle. But a wider beam also has less peak gain, which eats into
the margin itself. Past the sweet spot, the lost margin matters more than the
gentler slope.
</details>

<details>
<summary>4. Sensitivity −20 dBm makes the link impossible. Would better pointing
or more training help?</summary>

No. The best possible received power, with perfect pointing, is −21.6 dBm,
below −20 dBm. Only a budget change helps: more TX power, less distance, a
lower frequency or a more sensitive receiver. **Start** warns about this before
training.
</details>

## Troubleshooting

- **No `Link budget` line after a change.** It appears when you press
  **Apply**. Changes typed into a field don't count until then.
- **The numbers differ slightly from mine.** Make sure every value you changed
  earlier is back to its default (positions 0, 0, 5 and 18, 22, 8; TX power 10;
  sensitivity −30; 5.8 GHz; HPBW 15).
- **The red line says the link can't close.** That's the point of the −20 dBm
  example. Put the sensitivity back to −30 and press **Apply**.

## Next

In [Part 5](05-real-antenna-patterns.md) you replace the ideal cone with a real
antenna pattern loaded from a CSV file.

For the details behind this part, see
[the link budget](../../src/README.md#link-budget) and
[the gain model](../../src/README.md#gain-model-and-the-off-lobe-taper) in
`src/README.md`.
