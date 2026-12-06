# 2025_URSI_RL_Reconfigurable_Antennas

[![Tests](https://github.com/LC-Linkous/2025_URSI_RL_Reconfigurable_Antennas/actions/workflows/tests.yml/badge.svg)](https://github.com/LC-Linkous/2025_URSI_RL_Reconfigurable_Antennas/actions/workflows/tests.yml)
[![License: GPL v2](https://img.shields.io/badge/License-GPL_v2-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.23919%2FUSNC--URSINRSM66067.2025.10907084-1f57b6.svg)](https://doi.org/10.23919/USNC-URSINRSM66067.2025.10907084)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org)
[![Built with Flet](https://img.shields.io/badge/Built%20with-Flet-blue.svg)](https://flet.dev)

Reinforcement-learning control of a mechanically reconfigurable antenna, developed in an open-source Python simulator. A receiving antenna (RX) on a pan/tilt (and optionally linear) positioner learns, with tabular Q-learning, to point at a transmitting antenna (TX) until a Friis link budget closes. Everything runs in software. No hardware is needed.

This repository accompanies the paper *"Reinforcement Learning Controlled Mechanically Reconfigurable Antennas"* (2025 USNC-URSI NRSM, Boulder, CO). See [Citation](#citation).

> **Updated since the conference presentation.** The simulator has been rewritten
> and extended: a Flet GUI, a Friis link budget, blind vs. privileged sensing
> modes, measured-pattern loading, and run export. The hardware build and
> tutorials from the original presentation are being revised and are
> temporarily removed (see [Roadmap](#roadmap)); a new
> [simulator tutorial series](docs/tutorials/README.md) covers the software.

<p align="center">
  <img src="media/main_screen.png" width="850" alt="Main simulator window: 3D scene with TX and RX antennas on the left, configuration tabs and status log on the right">
</p>
<p align="center"><em>The main window. The 3D scene shows both antennas, their beam cones and the line-of-sight link; the title reports received power, link margin, pointing errors and distance.</em></p>

## Contents

- [Features](#features)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [A first experiment](#a-first-experiment)
- [GUI reference](#gui-reference)
  - [Main window and run controls](#main-window-and-run-controls)
  - [Experiment tab](#experiment-tab)
  - [RX Node / TX Node tabs](#rx-node--tx-node-tabs)
  - [Patterns tab](#patterns-tab)
  - [RL Options tab](#rl-options-tab)
  - [Exported files](#exported-files)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Resources](#resources)
- [Citation](#citation)

## Features

- **Two scenarios:** *Search* (RX starts at a random orientation and must find the TX) and *Track* (RX starts near alignment and must keep the link while the TX drifts). In Track, either the TX beam rotates in place or the TX itself moves around the RX.
- **Three sensing modes:** *Pointing error*, where the RX observes its true error to the TX (fast and privileged); *Encoder only*, where the RX observes only its own pan/tilt and learns from received power alone (blind); and *Encoder + signal*, which adds a coarse link-margin reading to the encoder pose.
- **Friis link budget:** received power from TX power, both antennas' gains toward each other and free-space path loss at a chosen frequency.
- **Analytic or loaded radiation patterns:** an analytic HPBW beam by default, or a `phi, theta, gain` CSV such as an HFSS export, looked up in full 3-D.
- **Configurable motion:** per-axis pan/tilt limits, optional linear travel per axis, and adjustable step sizes.
- **Live 3D visualization** while training, plus a greedy-policy demo mode. Runs as a desktop app or in a web browser.
- **Reproducible runs:** every run has a recorded random seed.
- **Run export:** configuration JSON, per-episode and per-step CSVs, a learning-curve plot and a scene snapshot.

## Repository layout

```
2025_URSI_RL_Reconfigurable_Antennas/
  README.md              this file: overview and GUI reference
  CITATION.cff           how to cite this work
  media/                 screenshots used in this README
  docs/tutorials/        step-by-step simulator tutorials, Parts 0-7
  src/
    README.md            simulator internals: RL method, equations, architecture, tests
    requirements.txt     Python dependencies
    pytest.ini
    rl_antenna_sim/      the simulator package
      main.py            GUI entry point
      sim/               antennas, link budget, patterns, environment
      rl/                Q-learning agent, trainer, run export
      ui/                Flet app, 3D scene, polar plots
      tests/             pytest suite (+ tests/data/sample_pattern.csv)
```

For the RL formulation, the link-budget and gain equations, the code architecture and the test suite, see **[`src/README.md`](src/README.md)**.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/LC-Linkous/2025_URSI_RL_Reconfigurable_Antennas.git
cd 2025_URSI_RL_Reconfigurable_Antennas/src
pip install -r requirements.txt

cd rl_antenna_sim
python main.py
```

`main.py` must be run from inside `src/rl_antenna_sim/` because it imports the `sim`, `rl` and `ui` packages relative to that folder. The first launch takes a little longer while Flet sets up its desktop client.

To use it in a web browser instead of a desktop window:

```bash
python main.py --web             # add --port 8550 to choose the port
```

The first `--web` launch downloads Flet's web component, so it needs an internet connection once.

Run the tests from the same folder (they need `pytest`, which isn't in `requirements.txt`):

```bash
pip install pytest
python -m pytest -m "not slow"   # unit tests (a minute or two)
python -m pytest                 # everything, including training-convergence runs (about 5 min)
```

The same tests run automatically on every push to GitHub (Python 3.10 with Flet 0.85, Python 3.13 with the latest Flet 1.x, and Windows); the **Tests** badge above shows the latest result.

## A first experiment

1. Launch the app and press **Start** with the defaults (Search, Pointing error, 400 episodes). The RX should learn to find the TX within a few hundred episodes; watch the status log for `link up` episodes.
2. Turn on **Greedy demo** in the RL Options tab and press **Start** again to replay the learned policy without exploration.
3. Switch **RX sensing** to *Encoder only* and press **Apply** (this starts a fresh Q-table). Raise **episodes** to about 2000 and press **Start**. The blind RX learns from received power alone; it needs more episodes before every greedy-demo episode succeeds, and what it learns only works for this antenna layout ([tutorial Part 2](docs/tutorials/02-going-blind.md)).
4. Switch **Scenario** to *Track* and **Track drift** to *Position*, press **Apply**, and train again. The TX now moves around the RX every 30 steps and the RX has to re-point to keep the link.
5. Press **Export run** to save the learning curve and trajectory data under `exports/`.

For a guided version of these steps and more (the link budget, measured patterns, reproducible sweeps, and extending the code), work through the **[simulator tutorials](docs/tutorials/README.md)**.

## GUI reference

The window has the 3D scene on the left, and configuration tabs, a status log and run controls on the right. Each settings tab has an **Apply** button; settings are also read when you press **Start**.

Values are checked before anything changes. An invalid entry is reported in red in the status log and nothing is applied. Settings, patterns and Q-tables can't be changed while a run is in progress; press **Stop** first.

The app keeps the current Q-table only while it still fits the experiment. Changing the scenario, sensing mode, Track drift type, step sizes, pan/tilt limits or unlocked linear axes starts a fresh Q-table on the next **Start**, and the status log says so.

### Main window and run controls

| Control | Action |
| ------- | ------ |
| **Start** | Begin training (or a greedy demo) with the current settings. The scene animates as the RX searches. |
| **Stop** | Interrupt the current run. The learned Q-table is kept. |
| **Clear** | Discard the Q-table and re-randomize the RX orientation. The next **Start** builds a new table from the current settings, with a new seed. Pressing **Clear** during a run stops the run first. |
| Status log | Timestamped messages: episode results, settings applied, warnings, and a **Link budget** line (Pt + Gt + Gr − FSPL = Pr, and the margin, with the RX perfectly aligned) at startup and whenever a setting that affects it is applied. |

The scene title shows the run state, scenario (and Track drift type) and sensing mode; received power `Pr`, RX sensitivity and link margin; TX and RX pointing errors; and the TX–RX distance `d`. Cones turn green when a node is on target, and the link line turns green when the link is up.

### Experiment tab

<p align="center">
  <img src="media/experiment_tab.PNG" width="420" alt="Experiment tab with Scenario and RX sensing dropdowns, the TX pan offset field and Track drift settings">
</p>

| Option | Choices | Default | Meaning |
| ------ | ------- | ------- | ------- |
| **Scenario** | Search / Track | Search | *Search*: the TX is fixed and the RX starts at a random orientation. *Track*: the RX starts within a few degrees of alignment, and every N steps the TX drifts (see **Track drift**). The RX is not told when this happens. |
| **RX sensing** | Pointing error / Encoder only / Encoder + signal | Pointing error | *Pointing error*: the RX state is its signed pan/tilt error to the TX, so it effectively knows the bearing. *Encoder only*: the RX state is only its own absolute pan/tilt; the target direction comes only through the received-power reward. *Encoder + signal*: the encoder pose plus the link margin in five coarse levels (below −20, −20 to −10, −10 to −3, −3 to 0, and ≥ 0 dB), so the RX can tell a lost link from a good one at the same pose. |
| **TX pan offset** | −90 to 90° | 0 | How far the TX is aimed off the RX, in pan. 0 aims it straight at the RX. An offset lowers the link margin, so the RX has to point more precisely (6° is a good "slightly off" setting). With the defaults the link stops closing between 12° and 13°; **Start** warns when the link can't close even with the RX perfectly aligned. |
| **Track drift** | Beam / Position | Beam | Track only. *Beam*: the TX rotates in place. The RX's best pointing never changes; only the received power drops, so this tests holding alignment. *Position*: the TX moves around the RX at a fixed distance and keeps aiming at it, so the RX's best pointing moves and the RX has to re-point. |
| **drift every N steps** | integer | 30 | Track only: how often the TX drifts. 0 turns drift off. |
| **drift size (deg)** | 0–90 | 6 | Track only: maximum change per drift event in azimuth (half this in elevation). In *Beam* mode it is the TX's rotation; in *Position* mode it is how far the TX's bearing, seen from the RX, moves. Total drift is capped at twice this value in azimuth and once this value in elevation. |

### RX Node / TX Node tabs

<p align="center">
  <img src="media/RX_node_1.PNG" width="420" alt="RX Node tab with position, orientation, rotational limits and linear movement limit fields">
</p>

Per-antenna geometry, beam, motion limits and RF setting. Both tabs have the same fields except the RF field (sensitivity on RX, transmit power on TX). Press **Apply** to commit. All fields are checked together, and if any is invalid nothing changes.

| Field | Units | Default (RX / TX) | Meaning |
| ----- | ----- | ----------------- | ------- |
| **x, y, z** | m | 18, 22, 8 / 0, 0, 5 | Home position. Distances feed the Friis path loss, so coordinates are in meters. |
| **pan° (now)** | deg | (live) | Read-only readout of the current azimuth (rotation about the vertical axis), updated as the scene redraws. Episode starts set the orientation: a random RX in Search, the TX aimed at the RX. |
| **tilt° (now)** | deg | (live) | Read-only readout of the current elevation. |
| **HPBW° (cone)** | deg, 0–180 | 15 | Half-power beamwidth of the analytic beam. While a pattern is loaded, the pattern's own beamwidth is used; a value entered here takes effect when the pattern is reverted. |
| **pan min / pan max** | deg, −180 to 180 | −180 / 180 | Pan limits. A full 360° span wraps around; a narrower span clamps. pan° must lie within them. |
| **tilt min / tilt max** | deg, −90 to 90 | −45 / 45 | Tilt limits (clamped). tilt° must lie within them. |
| **±x, ±y, ±z** | m, ≥ 0 | 0 / 0 / 0 | Linear travel from home per axis. **0 locks the axis.** Unlocking an RX axis adds two move actions and distance bins to the state. The two nodes can't be placed so that their travel brings them within 0.5 m of each other. |
| **Sensitivity (dBm)** | dBm | −30 | RX only. The link is up when received power ≥ this value. |
| **TX power (dBm)** | dBm | 10 | TX only. |

With the defaults (5.8 GHz, 15° beams, 28.6 m separation) the perfectly aligned link gives about −21.6 dBm, an 8.4 dB margin over the −30 dBm sensitivity.

### Patterns tab

Load a measured or simulated radiation pattern for either node, or revert to the analytic beam. Each node's two principal cuts through the beam peak are drawn as polar plots with 0° at the peak: the **elevation** cut is the plane the beam sweeps when the mount tilts, and the **azimuth** cut the plane it sweeps when the mount pans.

<table align="center">
  <tr>
    <td align="center"><img src="media/load_data_1.PNG" width="380" alt="Patterns tab showing the default analytic cone"><br><em>Default analytic beam (HPBW 15°)</em></td>
    <td align="center"><img src="media/load_data_2.PNG" width="380" alt="Patterns tab after loading sample_pattern.csv"><br><em>After loading <code>sample_pattern.csv</code></em></td>
  </tr>
</table>

| Control | Action |
| ------- | ------ |
| **Load TX CSV / Load RX CSV** | Load a pattern for that node. |
| **Revert TX to cone / Revert RX to cone** | Discard the loaded pattern and return to the analytic beam. |
| **calibration margin (dB)** | 0–40 dB, default 6. How far below the best-aligned received power RX sensitivity is set when a pattern is loaded. |
| **Recalibrate now** | Set RX sensitivity from the margin again, for the current antennas. |

**CSV format:** three columns, `phi`, `theta`, `gain` in dBi, forming a complete phi × theta grid (one row per pair). A header is optional; columns whose names contain `phi`, `theta` or `gain` are detected automatically, and otherwise the first three columns are used in that order. HFSS gain exports work as-is, for example:

```csv
Phi[deg],Theta[deg],dB(GainTotal)
-180,0,3.28018
-178,0,3.28018
...
```

An example file is included at [`src/rl_antenna_sim/tests/data/sample_pattern.csv`](src/rl_antenna_sim/tests/data/sample_pattern.csv).

When a pattern is loaded:

- The pattern's peak direction is placed on the antenna's boresight. The pattern's +z axis is treated as the panel normal, then rotated the shortest way onto the peak, so for a patch modelled in the XY plane the pattern keeps its natural orientation.
- Gain toward the other node is looked up in full 3-D, so a beam that is wider in one plane than the other, or has uneven sidelobes, gives different gains for the same off-axis angle in different directions.
- Each cut's HPBW is the width of the region around the peak that stays within 3 dB. The node's beam cone in the 3D scene uses the narrower of the two.
- RX sensitivity is automatically set **calibration margin** dB (default 6) below the best-aligned received power, and the log warns if the link cannot close. A larger margin makes the link easier to close. Reverting both nodes to the analytic beam restores the sensitivity you had before.
- **Recalibrate now** re-applies the margin to the antennas as they are (patterns or cones), for example after changing the margin, the geometry or the TX power.
- The current Q-table is discarded and a new one is created on the next **Start**.

Pattern files are read through the file picker, which works the same in the desktop app and in a browser.

### RL Options tab

| Field | Default | Meaning |
| ----- | ------- | ------- |
| **alpha** | 0.3 | Learning rate. |
| **gamma** | 0.9 | Discount factor. |
| **epsilon** | 0.3 | Starting exploration rate (ε-greedy) for a new Q-table. Changing it later resets the current table's exploration to the new value. |
| **eps decay** | 0.995 | Per-episode multiplicative decay of ε, with a floor of 0.02. |
| **freq (GHz)** | 5.8 | Carrier frequency for free-space path loss. |
| **step (deg)** | 5 | Pan/tilt change per action (0–90°). Also sets the angular state-bin size; the number of bins follows the pan/tilt limits. |
| **move step (m)** | 1.0 | Linear move per action, when an RX axis is unlocked. |
| **max steps/ep** | 250 | Step cap per episode. |
| **episodes** | 400 | Episodes per **Start**. The encoder modes need more, about 2000, before every greedy-demo episode succeeds. |
| **seed (optional)** | blank | Blank: every new Q-table gets a random seed (shown in the Status log). A whole number makes the run repeatable: the same settings and seed give exactly the same results. Changing it starts a new Q-table. |
| **draw every N** | 4 | Redraw the scene every N steps. Lower is smoother but slower. |
| **delay (ms)** | 30 | Pause after each redraw, to slow the animation. |
| **Greedy demo (no learning)** | off | Replay the current policy with no exploration and no Q updates. |

| Button | Action |
| ------ | ------ |
| **Save Q** | Save the Q-table to a `.npz` file you choose (default name `q_tables.npz`); in a browser it downloads. The file records the settings the table was trained under. |
| **Load Q** | Load a saved `.npz` Q-table. It must have been trained with the same scenario, sensing mode, Track drift type, step sizes, pan/tilt limits and unlocked axes; otherwise the log says which settings differ. Files saved by older versions are checked on table shape only. |
| **Export run** | Write a timestamped folder under `exports/` (below). |

### Exported files

**Export run** writes `exports/run_<timestamp>_<scenario>_<sensing>/` (with `_2`, `_3`, … added if you export more than once in the same second) containing:

| File | Contents |
| ---- | -------- |
| `run_config.json` | Scenario, sensing, Track drift type, TX pan offset, hyperparameters, node geometry and RF settings, loaded pattern files, calibration margin, frequency, random seed, the Q-table's settings, the fixed design constants (reward weights, Track success threshold, margin levels, gain-model constants) and a timestamp. Settings are those in effect at the most recent **Start**, not the fields at export time. |
| `episodes.csv` | One row per episode: steps, success, link uptime, final Pr / margin / RX error, ε. This is the learning-curve data. |
| `steps.csv` | Per-step trajectory (action, RX pan/tilt, pointing error, Pr, reward, link state, TX drift) for the 50 most recent episodes. Move actions are labelled by axis, e.g. `move_z+`. |
| `learning_curve.png` | Rolling success rate and steps per episode. |
| `final_scene.png` | The 3D scene at export time. |

## Known limitations

These are current behaviors worth knowing when interpreting results.

- **Encoder-mode policies are tied to one geometry.** In both encoder modes the learned table maps the RX's absolute pose to actions, so moving either node's home position requires retraining.
- **Pattern orientation is fixed by convention.** The pattern's +z is taken as the panel normal and rotated onto the peak; there is no setting for a pattern exported with the panel in a different plane, or rolled about the boresight.
- **A real pattern can trap the learning RX.** The reward pays for rises in the RX's own gain, and behind a real antenna the pattern has bumps worth several dB. With `sample_pattern.csv`, the trained RX parks on one in about a quarter of demo episodes (75% success with pointing error, 69% blind, against 100% with the cone; 5 seeds), and training longer doesn't help. A larger calibration margin hides it by letting the link close almost everywhere. Smooth patterns train as well as the cone. The reward is left unchanged on purpose; getting past local maxima like these is future work for more capable algorithms than tabular Q-learning. See [tutorial Part 5](docs/tutorials/05-real-antenna-patterns.md).

## Roadmap

- **Hardware tutorials:** the mechanical build from the original presentation (servo rail, LoRa link, spectrum-analyzer reader, patch antennas) is being revised with an updated parts list and will return after re-testing.
- **Beyond tabular Q-learning:** learners that can get past local maxima such as the pattern bumps under [Known limitations](#known-limitations); `sample_pattern.csv` is a ready-made test case.
- **Hardware-in-the-loop mode:** drive the same RL code from real servo positions and measured power instead of the simulated link budget. The simulator will remain runnable without hardware.

## Resources

- Paper (IEEE Xplore): https://ieeexplore.ieee.org/abstract/document/10907084

## Citation

If you use this work, please cite the paper. A [`CITATION.cff`](CITATION.cff) is provided, so GitHub shows a **Cite this repository** button.

> L. Linkous, E. Karincic, M. Suche and E. Topsakal, "Reinforcement Learning
> Controlled Mechanically Reconfigurable Antennas," 2025 United States National
> Committee of URSI National Radio Science Meeting (USNC-URSI NRSM), Boulder,
> CO, USA, 2025, pp. 61-62, doi: 10.23919/USNC-URSINRSM66067.2025.10907084.

```bibtex
@inproceedings{linkous2025rl,
  author    = {Linkous, Lauren and Karincic, Erwin and Suche, Michael and Topsakal, Erdem},
  title     = {Reinforcement Learning Controlled Mechanically Reconfigurable Antennas},
  booktitle = {2025 United States National Committee of URSI National Radio Science Meeting (USNC-URSI NRSM)},
  address   = {Boulder, CO, USA},
  pages     = {61--62},
  year      = {2025},
  doi       = {10.23919/USNC-URSINRSM66067.2025.10907084}
}
```