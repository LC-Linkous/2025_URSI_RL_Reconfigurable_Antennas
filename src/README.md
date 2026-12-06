# Reconfigurable Antenna RL Simulator

[![Tests](https://github.com/LC-Linkous/2025_URSI_RL_Reconfigurable_Antennas/actions/workflows/tests.yml/badge.svg)](https://github.com/LC-Linkous/2025_URSI_RL_Reconfigurable_Antennas/actions/workflows/tests.yml)

An in-depth software simulator for antenna alignment with reinforcement
learning. A learning receiver (RX) on a pan/tilt (and optionally linear)
positioner aligns to a transmitter (TX) under a Friis link budget, using
either an analytic beam or measured/simulated radiation patterns. It runs
entirely in software. No external equipment is required.

This README is the deep reference: it walks through every tab, the RL
algorithm, the underlying calculations, the architecture, and the tests. For a
high-level overview of the wider project, see the repository root README.

## Contents

- [Quick start](#quick-start)
- [Requirements](#requirements)
- [The GUI, tab by tab](#the-gui-tab-by-tab)
  - [Main window & run controls](#main-window--run-controls)
  - [Experiment tab](#experiment-tab)
  - [RX Node / TX Node tabs](#rx-node--tx-node-tabs)
  - [Patterns tab](#patterns-tab)
  - [RL Options tab](#rl-options-tab)
- [The reinforcement learning method](#the-reinforcement-learning-method)
  - [State](#state)
  - [Actions](#actions)
  - [Reward](#reward)
  - [Q-learning update](#q-learning-update)
  - [Sensing modes: privileged vs. blind](#sensing-modes-privileged-vs-blind)
  - [Scenarios and TX drift](#scenarios-and-tx-drift)
  - [When a Q-table is reused](#when-a-q-table-is-reused)
- [The calculations](#the-calculations)
  - [Geometry and pointing](#geometry-and-pointing)
  - [Link budget](#link-budget)
  - [Gain model and the off-lobe taper](#gain-model-and-the-off-lobe-taper)
  - [Radiation patterns](#radiation-patterns)
- [Exporting a run](#exporting-a-run)
- [Architecture](#architecture)
- [Tests](#tests)
- [Extending the simulator](#extending-the-simulator)

## Quick start

From this folder (`src/`):

```bash
pip install -r requirements.txt pytest   # pytest only for the tests
cd rl_antenna_sim
python main.py                   # launch the GUI (desktop window)
python main.py --web             # or open it in a web browser (--port N)
python -m pytest -m "not slow"   # run the fast test suite
```

`main.py` must be run from inside `rl_antenna_sim/`, because it imports the
`sim`, `rl` and `ui` packages relative to that folder.

The GUI shows a 3D scene of the two antennas (panels, boresights, HPBW cones,
line-of-sight) on the left, and configuration tabs, a status log, and
Start / Stop / Clear controls on the right. Press **Start** to train; the scene
animates live as the RX searches.

<p align="center">
        <img src="media/main_screen.png" height="400">
</p>
   <p align="center">The main GUI with the RX and TX antennas</p>

## Requirements

- Python 3.10+
- `flet >= 0.85, < 2` (GUI; tested on 0.85 and 1.x), `numpy`, `matplotlib`
- `pytest`, only to run the tests; `pandas`, only for the tutorials' analysis
  scripts

The GUI runs as a desktop window or, with `--web`, in a web browser (the first
`--web` launch downloads Flet's web component, so it needs internet once). The
file dialogs (pattern loading, Save Q, Load Q) pass file contents rather than
paths, so they work the same in both; in a browser, **Save Q** downloads the
file. Training runs on a background thread so the window stays responsive; the
scene repaints as frames are produced.

Files the simulator writes:

- Q-table `.npz` files, wherever you choose (only when you use **Save Q**;
  the default name is `q_tables.npz`)
- `exports/` in the working directory: timestamped run-export folders (only
  when you use **Export run**)

## The GUI, tab by tab

Each settings tab has an **Apply** button; settings are also read when you
press **Start**. Values are validated before anything changes (see
`sim/validation.py`). An invalid entry is reported in red in the status log
and nothing is applied. While a run is in progress, settings, patterns and
Q-tables can't be changed; press **Stop** first.

### Main window & run controls

| Control | Action |
| ------- | ------ |
| **Start** | Begin training (or a greedy demo) with the current settings. The scene animates as the RX searches. |
| **Stop** | Interrupt the current run. The learned Q-table is kept. |
| **Clear** | Discard the Q-table and re-randomize the RX orientation. The next **Start** builds a new table from the current settings, with a new seed. Pressing **Clear** during a run stops the run first. |
| Status log | Timestamped messages: episode results, settings applied, new Q-tables and their seeds, warnings, and a **Link budget** line (the best-aligned Pt + Gt + Gr − FSPL = Pr and margin, from `AlignmentEnv.best_aligned_budget()`) at startup and after any change that affects it. |

The 3D scene draws each antenna's panel, boresight line, and HPBW cone (or the
loaded pattern's main lobe), plus the line-of-sight. The cones turn green when a
node is on-target; the link line is green when the link is up. The title shows
the scenario (and Track drift type), the sensing mode, received power, margin,
pointing errors, distance, episode/step, and epsilon.

### Experiment tab

Selects which experiment runs and what the RX is allowed to observe.

| Option | Choices | Default | Meaning |
| ------ | ------- | ------- | ------- |
| **Scenario** | Search / Track | Search | *Search*: the TX is fixed and the RX starts at a random orientation. *Track*: the RX starts within a few degrees of alignment and the TX drifts every N steps; the RX is not told when. See [Scenarios and TX drift](#scenarios-and-tx-drift). |
| **RX sensing** | Pointing error / Encoder only / Encoder + signal | Pointing error | What the RX state contains. See [Sensing modes](#sensing-modes-privileged-vs-blind). |
| **TX pan offset** | −90 to 90° | 0 | How far the TX is aimed off the RX, in pan; 0 aims it straight at the RX. An offset lowers the link margin, so the RX has to point more precisely (6° is a good "slightly off" value). With the defaults the link stops closing between 12° and 13°; **Start** warns when the link can't close even with the RX perfectly aligned. |
| **Track drift** | Beam / Position | Beam | Track only. *Beam*: the TX rotates in place. *Position*: the TX moves around the RX and keeps aiming at it. |
| **drift every N steps** | integer ≥ 0 | 30 | Track only: how often the TX drifts. 0 turns drift off. |
| **drift size (deg)** | 0–90 | 6 | Track only: maximum change per drift event in azimuth (half this in elevation). Total drift is capped at twice this value in azimuth and once this value in elevation. |

> Changing scenario, sensing, Track drift type, step size, pan/tilt limits, or
> unlocked axes starts a fresh Q-table (see
> [When a Q-table is reused](#when-a-q-table-is-reused)).

<p align="center">
        <img src="media/experiment_tab.PNG" height="250">
</p>
   <p align="center">Experiment Tab Features</p>

### RX Node / TX Node tabs

Per-antenna geometry, beam, movement limits, and RF settings. Both tabs share
the same fields; the only difference is the RF field (RX has sensitivity, TX has
transmit power). **Apply** checks all fields together and commits them only if
every one is valid.

| Field | Units | Default (RX / TX) | Meaning |
| ----- | ----- | ----------------- | ------- |
| **x, y, z** | m | 18,22,8 / 0,0,5 | Node home position. Distances feed the Friis path loss, so coordinates are in meters. |
| **pan° (now)** | degrees | (live) | Read-only: the node's current azimuth (rotation about the vertical axis), updated with each frame shown. Not a setting: every episode start sets the orientation (Search: random RX within its limits; the TX aimed at the RX). |
| **tilt° (now)** | degrees | (live) | Read-only: the current elevation, as above. |
| **HPBW° (cone)** | degrees, 0–180 | 15 | Half-power beamwidth of the analytic beam. While a pattern is loaded the pattern's own beamwidth is used; a value entered here takes effect when the pattern is reverted. |
| **pan min / pan max** | degrees, −180 to 180 | −180 / 180 | Rotational limits in pan. A full 360° span wraps; a narrower span clamps. |
| **tilt min / tilt max** | degrees, −90 to 90 | −45 / 45 | Rotational limits in tilt (clamped). |
| **±x, ±y, ±z** | m, ≥ 0 | 0 / 0 / 0 | Linear travel from home per axis; **0 locks that axis**. Unlocking an RX axis adds movement actions and distance bins. The nodes can't be placed so their travel brings them within 0.5 m of each other. |
| **Sensitivity (dBm)** (RX) | dBm | −30 | Minimum received power for the link to be "up". |
| **TX power (dBm)** (TX) | dBm | 10 | Transmit power. |

### Patterns tab

Load a measured/simulated radiation pattern for either node, or revert to the
analytic cone. Each node's two principal cuts through the beam peak are drawn
here.

| Control | Action |
| ------- | ------ |
| **Load TX CSV / Load RX CSV** | Load a pattern from a CSV of `phi, theta, gain(dBi)` over the sphere (e.g. an HFSS export). The link budget and RL reward then use the real pattern in 3-D, sidelobes and asymmetry included. |
| **Revert TX to cone / Revert RX to cone** | Discard the loaded pattern and return to the analytic HPBW cone. |
| **calibration margin (dB)** | 0–40 dB, default 6: how far below the best-aligned received power the RX sensitivity is set when calibrating. Larger = easier link. |
| **Recalibrate now** | Apply the margin again to the current antennas (patterns or cones), e.g. after changing the margin, geometry or TX power. |

Column names containing `phi` / `theta` / `gain` are auto-detected (else the
first three columns are used in order). On load, the RX sensitivity is
auto-calibrated to the pattern's achievable budget (using the calibration
margin), with a warning if the link is infeasible. An invalid margin leaves the
sensitivity unchanged and says so in the log. Reverting both nodes to the cone restores the sensitivity you had
before any pattern was loaded; reverting one while the other still has a pattern
re-calibrates. Loading or reverting resets the Q-table on the next Start.

The polar plots show two great-circle cuts through the beam peak, with 0° at
the peak (the same orientation as the analytic-cone plots): the **elevation
cut**, the plane the beam sweeps when the mount tilts, and the **azimuth cut**,
the plane it sweeps when the mount pans. Each title gives that cut's HPBW. A
near-omni cut auto-zooms its radial scale so a small ripple is still visible.

<p align="center">
        <img src="media/load_data_1.PNG" height="250">
</p>
   <p align="center">The Default Radiation Pattern</p>

<p align="center">
        <img src="media/load_data_2.PNG" height="250">
</p>
   <p align="center">The Radiation Pattern with Imported Simulation Data</p>

### RL Options tab

Q-learning hyperparameters, link/motion settings, visualization rate, and the
data buttons.

| Field | Default | Meaning |
| ----- | ------- | ------- |
| **alpha** | 0.3 | Learning rate, in (0, 1]. |
| **gamma** | 0.9 | Discount factor, in [0, 1). |
| **epsilon** | 0.3 | Starting exploration rate (ε-greedy) for a new Q-table. Changing it later resets the current table's exploration to the new value. |
| **eps decay** | 0.995 | Per-episode multiplicative decay of epsilon (floor 0.02). |
| **freq (GHz)** | 5.8 | Carrier frequency for the Friis path loss. |
| **step (deg)** | 5 | Pan/tilt increment per action (0–90°); also sets the angular state-bin size. |
| **move step (m)** | 1.0 | Linear movement increment per action (when a node axis is unlocked). |
| **max steps/ep** | 250 | Step cap per episode. |
| **episodes** | 400 | Episodes per Start. (The encoder modes want ~2000 for a fully reliable greedy policy.) |
| **seed (optional)** | blank | Blank: each new Q-table gets a random seed (logged). A whole number (0 to 2³²−1) makes the run repeatable: same settings + same seed = identical results, in the GUI or headless. Changing it starts a new Q-table. |
| **draw every N** | 4 | Render the scene every N steps (lower = smoother, slower). |
| **delay (ms)** | 30 | Pause between rendered frames, to slow the animation for viewing. |
| **Greedy demo (no learning)** | off | Replay the current policy with no exploration or Q updates. |

| Button | Action |
| ------ | ------ |
| **Save Q** | Save the learned Q-table to a `.npz` file you choose (default `q_tables.npz`); in a browser it downloads. The file also stores the table's settings and seed. |
| **Load Q** | Load a saved Q-table. It must have been trained under the same settings (see [When a Q-table is reused](#when-a-q-table-is-reused)); otherwise the log names the settings that differ. Files from older versions are checked on table shape only. |
| **Export run** | Write a timestamped folder under `exports/` (see [Exporting a run](#exporting-a-run)). |

## The reinforcement learning method

There is one learner, the RX node. The TX is a non-learning source whose
behavior is set by the scenario. The problem is framed as a small tabular
Markov decision process and solved with Q-learning.

### State

The state is a tuple of discrete bins:

| Sensing | State |
| ------- | ----- |
| Pointing error | `(pan_error_bin, tilt_error_bin, dist_bin)` |
| Encoder only | `(pan_bin, tilt_bin, dist_bin)` |
| Encoder + signal | `(pan_bin, tilt_bin, dist_bin, margin_bin)` |

Angle bins are **step (deg)** wide and sized to the range each quantity can
actually take:

- **Pan** is periodic whenever it can wrap: always for the pan *error*, and for
  the absolute pan when the pan limits span 360°. It then has
  `round(360/step)` bins, and −180° and +180° fall in the same bin. A limited
  pan span `[lo, hi]` has `round((hi − lo)/step) + 1` bins.
- **Absolute tilt** spans the tilt limits: `round((hi − lo)/step) + 1` bins.
- **Tilt error** spans the reachable error range, the tilt limits widened by
  ±90° (the required tilt lies in [−90°, 90°]), capped at ±180°.

At the defaults (5° step, full-circle pan, tilt ±45°) that gives 72 × 55 for
pointing error and 72 × 19 for the encoder modes.

The distance bin is only used when the RX has an unlocked linear axis (8 bins
across the reachable range); otherwise it is a single bin.

The margin bin (Encoder + signal only) is the received power relative to RX
sensitivity, in five levels: below −20, −20 to −10, −10 to −3, −3 to 0, and
≥ 0 dB (link up). The edges are `MARGIN_EDGES_DB` in `sim/environment.py`.

### Actions

Five base actions (pan −, pan +, tilt −, tilt +, hold), plus two more per
unlocked linear axis (move −, move +). So 5 actions with rotation only, 7 with
one linear axis unlocked, and so on. Pan rotation wraps when the limits span a
full circle and clamps otherwise; tilt and linear motion clamp to their limits.

### Reward

Reward is shaped from the RF link, and differs by sensing mode.

**Pointing-error mode** (the agent can use angle information):

```
r =  (gain_now − gain_prev)                      # own-beam gain toward TX (dB)
   + (fspl_prev − fspl_now)                       # path-loss improvement (dB)
   + 0.5 · (err_prev − err_now) / step_deg        # pointing-error shaping
   − 0.05                                          # per-step time penalty
   + 10  if the link is up                         # link bonus
```

**Encoder modes** (Encoder only and Encoder + signal; only received power is
perceivable, so nothing that reveals the bearing is allowed into the reward):

```
r =  0.5 · (power_now − power_prev)               # received-power change (dB)
   − 0.05                                          # time penalty
   + 10  if the link is up                         # link bonus
```

The shaping terms (`GEOM_SHAPING = 0.5`, `TIME_PENALTY = 0.05`,
`LINK_BONUS = 10.0`) live in `sim/environment.py`.

### Q-learning update

Standard tabular update over the tuple state:

```
Q[s, a] ← Q[s, a] + alpha · ( r + gamma · max_a' Q[s', a'] − Q[s, a] )
```

On a terminal transition (a Search episode ending because the link closed) the
target is just `r`, with no bootstrapped future value.

Action selection is ε-greedy with random tie-breaking; ε decays each episode by
**eps decay** down to a floor of 0.02. In **Greedy demo** mode no exploration or
updates happen; the current policy is replayed.

Every trainer has a random seed, given or generated, that drives both the agent
and the environment (episode starts and TX drift). The seed is shown in the
status log when a table is created, stored by **Save Q**, and recorded in run
exports. Set it with the **seed (optional)** field in RL Options to repeat a
run exactly.

In *search*, an episode ends when the link closes. In *track*, episodes run the
full length and success is "link held ≥70% of the steps" despite the TX drifts
(`Trainer.TRACK_SUCCESS_UPTIME`; `episodes.csv` keeps each episode's raw link
uptime, so a different threshold can be applied afterwards).

### Sensing modes: privileged vs. blind

The same MDP is solved three ways, differing only in what the state reveals:

- **Pointing error**: the pan/tilt bins hold the signed error toward the TX.
  This is privileged: the observation already encodes where the TX is, so the
  agent only learns to descend the error. With the defaults its greedy policy
  closes the link every time after ~50 episodes and settles at ~25 steps
  (a perfect pointer needs ~20) within ~200. Because the state is relative, a
  trained table keeps working if the antennas move.
- **Encoder only (blind)**: the pan/tilt bins hold the RX's own absolute
  pan/tilt (what a servo positioner reads from its encoders). The target
  direction is never exposed; the agent must climb the received-power reward.
  This is model-free discovery of one fixed geometry. It learns nearly as
  fast as pointing error here (received power still points the way, and the
  72 × 19 pose table is smaller than the 72 × 55 error table): ~27 steps after
  800 episodes, but the greedy policy needs ~2000 episodes before it never
  fails. The encoder state does not depend on the TX position (a regression
  test asserts this), so what it learns is one layout: after moving the RX,
  the trained table's greedy demo almost never closes the link. Measured over
  5 seeds; see tutorial Part 2.
- **Encoder + signal (blind)**: the encoder pose plus the coarse link-margin
  bin. The pose part still carries no target information; the margin lets the
  agent tell "lost the link" from "have it" at the same pose, which matters
  when the TX moves. The table is five times larger, so it learns more slowly
  at first; in Search it reaches the same ~23 steps after ~2000 episodes.

Measured on Track with 12° position drift (greedy link uptime, 3 seeds):
pointing error ~99%, Encoder + signal ~71%, Encoder only ~54%, the same as an
RX that never moves. Encoder only can't notice a drift (its state doesn't
change); the margin bin lets Encoder + signal notice but not tell where the TX
went, and training longer (to 2000 episodes) doesn't close the gap. With beam
drift, or 6° position drift, holding still already keeps the link 93–95% of
the time, so the sensing mode barely matters. See tutorial Part 3.

### Scenarios and TX drift

- **Search**: the TX is fixed (aimed at the RX, or off by **TX pan offset**);
  the RX starts at a random orientation within its limits.
- **Track**: the RX starts within ±**drift size** of alignment. Every
  **drift every N steps** the TX drifts by up to **drift size** in azimuth
  (half in elevation), with the total capped at 2 × drift size in azimuth and
  1 × drift size in elevation so episodes stay recoverable. What drifts depends
  on **Track drift**:
  - **Beam**: the TX rotates in place. The RX's best pointing direction never
    changes; only the TX gain toward the RX falls. This tests holding
    alignment while the margin fluctuates.
  - **Position**: the TX moves on a sphere centred on the RX home, at its
    original distance (so link budgets stay comparable), and re-aims at the
    RX. The bearing the RX must point along moves, so the RX has to re-point.
    `reset()` returns the TX home.

### When a Q-table is reused

A Q-table is only meaningful for the settings it was trained under. The trainer
records the environment's `config_signature()` (sensing mode, scenario, Track
drift type, step size, linear step, unlocked axes, and pan/tilt limits) and
reuses a table only if both its shape and its signature match. This matters
because some changes keep the shape but change what each bin means. For
example, shifting the tilt limits from ±45° to −30°…60° keeps 19 tilt bins but
moves every one of them. The GUI rebuilds the table on the next **Start**
whenever the signature changes; **Load Q** refuses a file with a different
signature and names each setting that differs (for example
`sensing was 'error', now 'encoder'`).

## The calculations

### Geometry and pointing

The antenna panel lies in its local XZ plane with the boresight along local +Y.
World orientation is `R = Rz(pan) · Rx(tilt)`, and the boresight unit vector is
`R · [0, 1, 0]ᵀ`. The pointing error to a target is the angle between the
boresight and the line to the target:

```
error = arccos( boresight · d ),   d = (target − position) / |target − position|
```

The pan/tilt that point exactly at a target (used for the error state and for
auto-calibration) invert the boresight relation:

```
tilt* = asin(d_z)
pan*  = atan2(−d_x, d_y)
```

### Link budget

Received power is the Friis equation in dB:

```
Pr = Pt + Gt + Gr − FSPL(d, f)
FSPL = 20·log10( 4π·d / λ ),   λ = c / f
```

`Pt` is the TX power, `Gt` / `Gr` are each node's gain toward the other node
(`antenna_gain_toward()` in `sim/link_budget.py`), and `d` is the inter-node
distance. With the analytic cone the gain depends only on that node's pointing
error; with a loaded pattern it depends on the full 3-D direction (see
[Radiation patterns](#radiation-patterns)). The link is **up** when
`Pr ≥ RX sensitivity`.

### Gain model and the off-lobe taper

With no loaded pattern, gain comes from an analytic cone. Boresight gain uses
the standard symmetric-beam directivity estimate:

```
G0 = 10·log10( 41253 / HPBW² )   dBi
```

Inside the main lobe the rolloff is parabolic in dB, giving exactly −3 dB at the
half-power edge:

```
G(θ) = G0 − 12·(θ / HPBW)²    for the main lobe
```

Past the point where that would hit a sidelobe floor (30 dB below peak,
`SIDELOBE_FLOOR_DB`), the gain keeps falling on a gentle linear taper
(0.05 dB/deg, `OFF_LOBE_TAPER_DB_PER_DEG`, both in `sim/link_budget.py`) rather than going
flat. The taper matters for learning: a perfectly flat off-lobe region gives a
blind agent no gradient to climb, so it would stall far from the beam. The taper
guarantees a weak but non-zero gradient everywhere that points back toward the
main lobe.

### Radiation patterns

A loaded pattern replaces the analytic gain with a 3-D lookup: bilinear
interpolation over the `(phi, theta)` grid, with phi wrapping (grids that
include both −180° and 180° are handled).

**Orientation.** To look up the gain toward a target, the direction is
expressed in the antenna's local frame (`Rᵀ · (target − position)`) and mapped
into the pattern's frame by a fixed rotation:

1. local `(x, y, z)` → pattern `(x, −z, y)`, which sends the boresight (local
   +Y) to pattern +z, the natural panel normal for a patch modelled in the XY
   plane;
2. the shortest rotation from pattern +z onto the pattern's peak direction.

So the peak always lies on the boresight, and for a patch whose peak is near
θ = 0 the pattern keeps its natural orientation. There is no setting for a
pattern exported with the panel in another plane or rolled about the boresight.

**Principal cuts and HPBW.** The two cuts are great circles through the peak,
defined by the mount: the elevation cut is the plane swept by tilting (local
+Z), the azimuth cut the plane swept by panning (local +X). Each cut's HPBW is
the width of the contiguous region around the peak that stays within 3 dB, with
the −3 dB crossings linearly interpolated (360° if the cut never drops 3 dB).
The node's fallback cone, used for the 3D drawing and the "on target" coloring,
uses the narrower of the two. Defining the cuts by the mount keeps them
meaningful when the peak sits at θ = 0, where the pattern's own φ direction is
arbitrary.

For `tests/data/sample_pattern.csv` (a patch, peak 3.53 dBi at θ = 8°) this
gives an HPBW of about 96° (elevation) × 78° (azimuth). Gain now differs by
direction for the same off-axis angle: 30° up gives 0.9 dBi and 30° down 3.2 dBi.

**Sensitivity.** Because the gain level of a real pattern rarely matches the
default sensitivity, loading one **auto-calibrates** the RX sensitivity to the
**calibration margin** (default 6 dB, set in the Patterns tab) below the
best-aligned received power, and warns if even perfect alignment can't close
the link.

**Patterns and the reward.** A real pattern can mislead the learner. The
pointing-error reward includes the change in the RX's own gain toward the TX,
and the sample pattern has bumps of several dB behind the antenna, more than
the pointing-error shaping for a step. With `sample_pattern.csv` on both nodes
(5 seeds), the trained RX closes the link in 75% of greedy demo episodes
(pointing error, 400 episodes) and 69% blind (2000 episodes), against 100%
with the cone. Nearly all failures end with the RX parked 114–172° off target.
`docs/tutorials/images/05-margin-profile.png` shows why: behind the antenna,
the real pattern has bumps several dB high. The reward pays for any rise in the
RX's own gain, and that outweighs the small reward for reducing pointing error,
so the RX learns to climb the nearest bump and stay there. Training longer
doesn't help. A larger calibration margin (12 dB: 89%; 20 dB: 99% in ~4 steps)
hides the trap by letting the link close almost everywhere. A smooth pattern
with no bumps trains like the cone.

The reward is deliberately left as it is: reshaping it around one pattern's
bumps would not generalize. Escaping a local maximum like this is future work
for more capable learning algorithms than tabular Q-learning, and the sample
pattern is a test case for them. See tutorial Part 5.

## Exporting a run

**Export run** writes a timestamped folder under `exports/`:

| File | Contents |
| ---- | -------- |
| `run_config.json` | Full provenance: scenario, sensing, Track drift type, TX pan offset, hyperparameters, geometry, per-node RF settings, effective and cone HPBW, loaded pattern files, calibration margin, frequency, random seed, Q-table signature, timestamp, and a `constants` section with the fixed design values (reward weights, Track success threshold, margin-bin edges, distance bins, ε floor, gain-model floor and taper, step-log cap). Settings are those captured at the most recent **Start** (`settings_source` says so), not the fields at export time. |
| `episodes.csv` | One row per episode: the learning-curve data (steps, success, link-uptime, final Pr/margin/error, epsilon). |
| `steps.csv` | Per-step trajectory (action, RX pan/tilt, pointing error, received power, reward, link state, TX drift) for the 50 most recent episodes (capped to bound memory). Move actions are named by axis, e.g. `move_z+`. |
| `learning_curve.png` | Rolling success rate and steps-to-align vs episode. |
| `final_scene.png` | The 3D scene at export time. |

Drop `episodes.csv` into Excel, pandas, or Origin for the learning-curve figure;
pair it with `run_config.json` so you always know what produced a given curve.

## Architecture

```
rl_antenna_sim/
  main.py              entry point (Flet GUI)
  sim/
    antenna.py         antenna node: pose, cone/pattern HPBW, limits, RF
    link_budget.py     Friis FSPL + analytic beam; 3-D pattern-aware gain
    pattern.py         CSV radiation-pattern loader, 3-D lookup, principal cuts
    environment.py     single-RX-learner MDP; scenarios, drift, sensing modes
    validation.py      settings validators (UI-free)
  rl/
    q_agent.py         tabular Q-learning over tuple states
    trainer.py         episode loop; seeding; config signature; Q save/load
    export.py          run export (CSVs, config JSON, plots)
  ui/
    app.py             Flet UI (scene, tabs, log, controls, file dialogs)
    plot3d.py          3D scene -> PNG frames
    polar.py           principal-cut polar plots
  tests/               pytest suite (see tests/README.md)
```

The simulation core (`sim/`, `rl/`) is UI-agnostic: the trainer reports progress
through callbacks, so the same code drives both the GUI and the headless tests.
The UI layer renders matplotlib figures to PNG bytes streamed into Flet image
controls (with `gapless_playback`, so the old frame stays up while the next one
decodes), and marshals updates from the training thread onto the page's event
loop. If the window falls behind, only the newest scene frame is shown rather
than a backlog.

## Tests

```bash
python -m pytest -m "not slow"   # fast: everything but convergence (a minute or two)
python -m pytest                 # everything, including training convergence (about 5 min)
```

Run these from `src/` or `src/rl_antenna_sim/`. GitHub Actions
(`.github/workflows/tests.yml`) runs them on every push: the fast tests on
Python 3.10 with Flet 0.85 and on Windows, and the full suite on Python 3.13
with the latest Flet 1.x. The suite is split by module:

| File | Covers |
| ---- | ------ |
| `test_antenna.py` | geometry: boresight, pointing error, pan/move limits |
| `test_link_budget.py` | Friis FSPL, gain model, off-lobe gradient |
| `test_environment.py` | state binning, sensing modes, actions, both drift modes, feasibility |
| `test_pattern.py` | CSV parsing, 3-D lookup, principal cuts and HPBW, cone/pattern HPBW |
| `test_qtable_config.py` | config signatures, terminal updates, seeding, action labels |
| `test_validation.py` | settings validators |
| `test_rendering.py` | 3D scene + polar PNG smoke tests |
| `test_app_frames.py` | GUI frame handling: gapless PNG images, frame coalescing, closing mid-run |
| `test_file_dialogs.py` | pattern / Q-table files via the picker as bytes, desktop and browser modes |
| `test_settings.py` | TX pan offset, calibration margin, seed field, recorded constants |
| `test_export.py` | history logging, step-log cap, run export, provenance |
| `test_training.py` | convergence for each scenario, sensing and drift combination, Q I/O (`slow`) |

Shared fixtures live in `tests/conftest.py`, including a `sample_pattern`
fixture that loads the real CSV under `tests/data/`. The convergence tests are
marked `slow` so day-to-day runs stay fast. Most of `ui/app.py` needs a live
Flet page and is checked by running the app; `test_app_frames.py`,
`test_file_dialogs.py` and `test_settings.py` cover its frame handling, file
dialogs and settings with a stand-in page. See `tests/README.md` for how to add tests.

## Extending the simulator

- **New RL algorithm**: `rl/q_agent.py` is a self-contained tabular learner
  behind a small interface (`choose`, `update(..., done)`, `decay_epsilon`).
  Swap it for a different method and keep `rl/trainer.py`'s episode loop.
- **New reward**: edit `_reward` in `sim/environment.py`; the per-mode shaping
  is isolated there.
- **New scenario or sensing mode**: extend `AlignmentEnv.reset`/`step` and
  `AntennaControl.state` (and `state_shape`), add the mode to `SENSING_MODES`
  (and `BLIND_SENSING` if it must not see the target), and add anything that
  changes what a state means to `AlignmentEnv.config_signature()`. The Q-table
  reset logic then follows automatically.
- **New pattern formats**: `sim/pattern.py` isolates parsing from
  interpolation; add a loader that produces the same `(phi, theta, gain)`
  grid.
- **New settings**: add a check to `sim/validation.py` and a test in
  `tests/test_validation.py`.

[Tutorial Part 7](../docs/tutorials/07-extending-the-simulator.md) walks
through two of these: a reward term tried from a script, and a new sensing
mode added and tested.
