# Reconfigurable Antenna RL Simulator

An in-depth software simulator for antenna-alignment with reinforcement
learning. A learning receiver (RX) aligns a cone-beam link to a transmitter
(TX) under a real Friis link budget, with optional measured or simulated
radiation patterns. It runs entirely in software — no external equipment
required.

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

```bash
pip install -r requirements.txt
python main.py                   # launch the GUI
python -m pytest -m "not slow"   # run the fast test suite
```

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
- `flet >= 0.85` (GUI), `numpy`, `matplotlib`

Running the GUI as a desktop app is recommended (the Patterns tab uses the
native file picker). Training runs on a background thread so the window stays
responsive; the scene repaints as frames are produced.

Files the simulator writes to the working directory:

- `q_tables.npz` — saved Q-table (only when you use **Save Q**)
- `exports/` — timestamped run-export folders (only when you use **Export run**)

## The GUI, tab by tab

### Main window & run controls

| Control | Action |
| ------- | ------ |
| **Start** | Begin training (or a greedy demo) with the current settings. The scene animates as the RX searches. |
| **Stop** | Interrupt the current run. The learned Q-table is kept. |
| **Clear** | Reset the Q-table and re-randomize the RX orientation. |
| Status log | Timestamped messages: episode results, settings applied, warnings. |

The 3D scene draws each antenna's panel, boresight line, and HPBW cone (or the
loaded pattern's main lobe), plus the line-of-sight. The cones turn green when a
node is on-target; the link line is green when the link is up. The title shows
received power, margin, pointing errors, distance, episode/step, and epsilon.

### Experiment tab

Selects which experiment runs and what the RX is allowed to observe.

| Option | Choices | Default | Meaning |
| ------ | ------- | ------- | ------- |
| **Scenario** | Search / Track | Search | *Search*: TX fixed, RX starts random and must find it. *Track*: both start aligned, the TX drifts periodically, and the RX must re-align (it is not told the TX moved). |
| **RX sensing** | Pointing error / Encoder + signal | Pointing error | *Pointing error*: RX state is its true error to the TX — fast, but the agent effectively knows the bearing. *Encoder + signal*: RX sees only its own pan/tilt and learns from received-signal power alone — genuine blind discovery. |
| **TX aim** | Straight at RX / Slightly off | Straight at RX | Whether the fixed TX points exactly at the RX, or a fixed offset that makes alignment tighter. |
| **drift every N steps** | integer | 30 | (Track only) how often the TX drifts. |
| **drift size (deg)** | float | 6 | (Track only) maximum drift step magnitude. |

> Changing scenario, sensing, or step size changes the Q-table shape and starts
> a fresh table.

<p align="center">
        <img src="media/experiment_tab.PNG" height="250">
</p>
   <p align="center">Experiment Tab Features</p>

### RX Node / TX Node tabs

Per-antenna geometry, beam, movement limits, and RF settings. Both tabs share
the same fields; the only difference is the RF field (RX has sensitivity, TX has
transmit power). **Apply** commits the values.

| Field | Units | Default (RX / TX) | Meaning |
| ----- | ----- | ----------------- | ------- |
| **x, y, z** | model units | 18,22,8 / 0,0,5 | Node home position. |
| **pan°** | degrees | 0 | Azimuth orientation (rotation about the vertical axis). |
| **tilt°** | degrees | 0 | Elevation orientation. |
| **HPBW°** | degrees | 15 | Half-power beamwidth of the cone (overridden when a pattern is loaded). |
| **pan min / pan max** | degrees | −180 / 180 | Rotational limits in pan. A full ±180 span wraps; a narrower span clamps. |
| **tilt min / tilt max** | degrees | −45 / 45 | Rotational limits in tilt. |
| **±x, ±y, ±z** | model units | 0 / 0 / 0 | Linear travel from home per axis; **0 locks that axis**. Unlocking an axis adds movement actions to the RX. |
| **Sensitivity (dBm)** (RX) | dBm | −30 | Minimum received power for the link to be "up". |
| **TX power (dBm)** (TX) | dBm | 10 | Transmit power. |

### Patterns tab

Load a measured/simulated radiation pattern for either node, or revert to the
analytic cone. Each node's two principal-plane polar cuts are drawn here.

| Control | Action |
| ------- | ------ |
| **Load TX CSV / Load RX CSV** | Load a pattern from a CSV of `phi, theta, gain(dBi)` over the sphere (e.g. an HFSS export). The link budget and RL reward then use the interpolated real pattern, sidelobes included. |
| **Revert TX to cone / Revert RX to cone** | Discard the loaded pattern and return to the analytic HPBW cone. |

Column names containing `phi` / `theta` / `gain` are auto-detected (else the
first three columns are used in order). On load, the RX sensitivity is
auto-calibrated to the pattern's achievable budget, with a warning if the link
is infeasible. Loading or reverting resets the Q-table on the next Start.

The polar plots show two principal planes: an **elevation cut** (the full
vertical plane, stitched from the peak-φ and opposite-φ half-spheres since θ
only spans 0–180°) and an **azimuth cut**. A near-omni pattern auto-zooms its
radial scale so a small ripple is still visible.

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
| **alpha** | 0.3 | Learning rate. |
| **gamma** | 0.9 | Discount factor. |
| **epsilon** | 0.3 | Initial exploration rate (ε-greedy). |
| **eps decay** | 0.995 | Per-episode multiplicative decay of epsilon (floor 0.02). |
| **freq (GHz)** | 5.8 | Carrier frequency for the Friis path loss. |
| **step (deg)** | 5 | Pan/tilt increment per action; also sets the angular state-bin resolution. |
| **move step (m)** | 1.0 | Linear movement increment per action (when a node axis is unlocked). |
| **max steps/ep** | 250 | Step cap per episode. |
| **episodes** | 400 | Episodes per Start. (Encoder/blind mode wants ~1500–2500 — raise this.) |
| **draw every N** | 4 | Render the scene every N steps (lower = smoother, slower). |
| **delay (ms)** | 30 | Pause between rendered frames, to slow the animation for viewing. |
| **Greedy demo (no learning)** | off | Replay the current policy with no exploration or Q updates. |

| Button | Action |
| ------ | ------ |
| **Save Q** | Save the learned Q-table to `q_tables.npz`. |
| **Load Q** | Load `q_tables.npz` from the working directory. It must have been saved with the same sensing mode, scenario, step sizes and unlocked axes. |
| **Export run** | Write a timestamped folder under `exports/` (see [Exporting a run](#exporting-a-run)). |

## The reinforcement learning method

There is one learner — the RX node. The TX is a non-learning source whose
behavior is set by the scenario. The problem is framed as a small tabular
Markov decision process and solved with Q-learning.

### State

The state is a tuple of three discrete bins: `(pan_bin, tilt_bin, dist_bin)`.

- The angular bins span ±180° at the **step (deg)** resolution, giving
  `2·round(180/step) + 1` bins per angle (73 each at the default 5°).
- The distance bin is only used when the RX has an unlocked linear axis (8 bins
  across the reachable range); otherwise it is a single bin.

What the pan/tilt bins *encode* depends on the sensing mode (below): either the
signed pointing **error** to the TX, or the RX's own **absolute angle**.

### Actions

Five base actions — pan −, pan +, tilt −, tilt +, hold — plus two more per
unlocked linear axis (move −, move +). So 5 actions with rotation only, 7 with
one linear axis unlocked, and so on. Pan rotation wraps when the limits span a
full circle and clamps otherwise; tilt and linear motion clamp to their limits.

### Reward

Reward is shaped from the RF link, and differs by sensing mode.

**Pointing-error mode** (the agent can use angle information):

```
r =  (gain_now − gain_prev)                      # own-beam gain change (dB)
   + (fspl_prev − fspl_now)                       # path-loss improvement (dB)
   + 0.5 · (err_prev − err_now) / step_deg        # pointing-error shaping
   − 0.05                                          # per-step time penalty
   + 10  if the link is up                         # link bonus
```

**Encoder/blind mode** (only received power is perceivable — nothing that
reveals the bearing is allowed into the reward):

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

Action selection is ε-greedy with random tie-breaking; ε decays each episode by
**eps decay** down to a floor of 0.02. In **Greedy demo** mode no exploration or
updates happen — the current policy is replayed.

In *search*, an episode ends when the link closes. In *track*, episodes run the
full length and success is "link held ≥70% of the steps" despite the TX drifts.

### Sensing modes: privileged vs. blind

The same MDP is solved two ways, differing only in what the state reveals:

- **Pointing error** — the pan/tilt bins hold the signed error toward the TX.
  This is privileged: the observation already encodes where the TX is, so the
  agent only learns to descend the error. Converges in ~300 episodes.
- **Encoder + signal (blind)** — the pan/tilt bins hold the RX's own absolute
  pan/tilt (what a servo positioner reads from its encoders). The target
  direction is never exposed; the agent must climb the received-power reward.
  This is true model-free discovery of the geometry, and converges in
  ~1500–2500 episodes to the same result. The encoder state provably does not
  depend on the TX position (a regression test asserts this).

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
Pr = Pt + Gt(θt) + Gr(θr) − FSPL(d, f)
FSPL = 20·log10( 4π·d / λ ),   λ = c / f
```

`Pt` is the TX power, `Gt`/`Gr` are the transmit/receive gains at each node's
pointing error toward the other, and `d` is the inter-node distance. The link
is **up** when `Pr ≥ RX sensitivity`.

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

Past the point where that would hit a sidelobe floor (30 dB below peak), the
gain keeps falling on a gentle linear taper (~0.05 dB/deg) rather than going
flat. The taper matters for learning: a perfectly flat off-lobe region gives a
blind agent no gradient to climb, so it would stall far from the beam. The taper
guarantees a weak but non-zero gradient everywhere that points back toward the
main lobe.

### Radiation patterns

A loaded pattern replaces the analytic gain with bilinear interpolation over the
`(phi, theta)` grid. Peak gain and principal-plane HPBW are parsed from the
data; the node's fallback cone uses the tighter of the two principal HPBWs.
Because the gain level of a real pattern rarely matches the default sensitivity,
loading one **auto-calibrates** the RX sensitivity to 6 dB below the
best-aligned received power, and warns if even perfect alignment can't close the
link.

## Exporting a run

**Export run** writes a timestamped folder under `exports/`:

| File | Contents |
| ---- | -------- |
| `run_config.json` | Full provenance: scenario, sensing, hyperparameters, geometry, per-node RF settings, loaded pattern files, frequency, timestamp. |
| `episodes.csv` | One row per episode — the learning-curve data (steps, success, link-uptime, final Pr/margin/error, epsilon). |
| `steps.csv` | Per-step trajectory (action, RX pan/tilt, pointing error, received power, reward, link state) for the most recent episodes (capped to bound memory). |
| `learning_curve.png` | Rolling success rate and steps-to-align vs episode. |
| `final_scene.png` | The 3D scene at export time. |

Drop `episodes.csv` into Excel, pandas, or Origin for the learning-curve figure;
pair it with `run_config.json` so you always know what produced a given curve.

## Architecture

```
rl_antenna_sim/
  main.py              entry point (Flet GUI)
  sim/
    antenna.py         antenna node: pose, HPBW cone, optional pattern, RF
    link_budget.py     Friis FSPL + beam rolloff; pattern-aware gain
    pattern.py         CSV radiation-pattern loader + interpolation + cuts
    environment.py     single-RX-learner MDP; scenarios + sensing modes
  rl/
    q_agent.py         tabular Q-learning over tuple states
    trainer.py         episode loop; history recording; Q save/load
    export.py          run export (CSVs, config JSON, plots)
  ui/
    app.py             Flet UI (scene, tabs, log, controls)
    plot3d.py          3D scene -> PNG frames
    polar.py           principal-plane polar plots
  tests/               pytest suite (see tests/README.md)
```

The simulation core (`sim/`, `rl/`) is UI-agnostic: the trainer reports progress
through callbacks, so the same code drives both the GUI and the headless tests.
The UI layer renders matplotlib figures to base64 PNGs streamed into Flet image
controls.

## Tests

```bash
python -m pytest -m "not slow"   # fast: geometry, link budget, patterns, export (~seconds)
python -m pytest                 # everything, including training convergence (~4 min)
```

The suite is split by module (`test_antenna`, `test_link_budget`,
`test_environment`, `test_pattern`, `test_rendering`, `test_export`, and the
slow `test_training`). Shared fixtures live in `tests/conftest.py`, including a
`sample_pattern` fixture that loads the real CSV under `tests/data/`. The
convergence tests are marked `slow` so day-to-day runs stay fast. See
`tests/README.md` for the full layout and how to add tests.

## Extending the simulator

- **New RL algorithm** — `rl/q_agent.py` is a self-contained tabular learner
  behind a small interface (`choose`, `update`, `decay_epsilon`). Swap it for a
  different method and keep `rl/trainer.py`'s episode loop.
- **New reward** — edit `_reward` in `sim/environment.py`; the per-mode shaping
  is isolated there.
- **New scenario or sensing mode** — extend `AlignmentEnv.reset`/`step` and
  `AntennaControl.state`; the Q-table shape and UI reset logic follow
  automatically.
- **New pattern formats** — `sim/pattern.py` isolates parsing from
  interpolation; add a loader that produces the same grid.

Requires `flet >= 0.85`.