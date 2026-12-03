# 2025_URSI_RL_Reconfigurable_Antennas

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
> temporarily removed. See [Roadmap](#roadmap).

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

- **Two scenarios:** *Search* (RX starts at a random orientation and must find the TX) and *Track* (RX starts near alignment and must hold the link while the TX beam drifts).
- **Two sensing modes:** *Pointing error*, where the RX observes its true error to the TX (fast and privileged), and *Encoder*, where the RX observes only its own pan/tilt and learns from received power alone (blind).
- **Friis link budget:** received power from TX power, both antennas' gains toward each other and free-space path loss at a chosen frequency.
- **Analytic or loaded radiation patterns:** an analytic HPBW beam by default, or a `phi, theta, gain` CSV such as an HFSS export.
- **Configurable motion:** per-axis pan/tilt limits, optional linear travel per axis, and adjustable step sizes.
- **Live 3D visualization** while training, plus a greedy-policy demo mode.
- **Run export:** configuration JSON, per-episode and per-step CSVs, a learning-curve plot and a scene snapshot.

## Repository layout

```
2025_URSI_RL_Reconfigurable_Antennas/
  README.md              this file: overview and GUI reference
  CITATION.cff           how to cite this work
  media/                 screenshots used in this README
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

Run the tests from the same folder:

```bash
python -m pytest -m "not slow"   # unit tests
python -m pytest                 # everything, including training-convergence runs
```

## A first experiment

1. Launch the app and press **Start** with the defaults (Search, Pointing error, 400 episodes). The RX should learn to find the TX within a few hundred episodes; watch the status log for `link up` episodes.
2. Turn on **Greedy demo** in the RL Options tab and press **Start** again to replay the learned policy without exploration.
3. Press **Clear**, switch **RX sensing** to *Encoder*, press **Apply**, raise **episodes** to about 2000 and press **Start**. Blind learning takes several times as many episodes.
4. Press **Export run** to save the learning curve and trajectory data under `exports/`.

## GUI reference

The window has the 3D scene on the left, and configuration tabs, a status log and run controls on the right. Each settings tab has an **Apply** button; settings are also read when you press **Start**.

### Main window and run controls

| Control | Action |
| ------- | ------ |
| **Start** | Begin training (or a greedy demo) with the current settings. The scene animates as the RX searches. |
| **Stop** | Interrupt the current run. The learned Q-table is kept. |
| **Clear** | Reset the Q-table and re-randomize the RX orientation. |
| Status log | Timestamped messages: episode results, settings applied, warnings. |

The scene title shows the run state, scenario and sensing mode; received power `Pr`, RX sensitivity and link margin; TX and RX pointing errors; and the TX–RX distance `d`. Cones turn green when a node is on target, and the link line turns green when the link is up.

### Experiment tab

<p align="center">
  <img src="media/experiment_tab.PNG" width="420" alt="Experiment tab with Scenario, RX sensing and TX aim dropdowns and track drift settings">
</p>

| Option | Choices | Default | Meaning |
| ------ | ------- | ------- | ------- |
| **Scenario** | Search / Track | Search | *Search*: the TX is fixed and the RX starts at a random orientation. *Track*: the RX starts within a few degrees of alignment, and every N steps the TX beam rotates by a small random amount (bounded near its ideal aim), lowering received power. The RX is not told when this happens. |
| **RX sensing** | Pointing error / Encoder + signal | Pointing error | *Pointing error*: the RX state is its signed pan/tilt error to the TX, so it effectively knows the bearing. *Encoder*: the RX state is only its own absolute pan/tilt; the target direction comes only through the received-power reward. |
| **TX aim** | Straight at RX / Slightly off | Straight at RX | Aim the TX exactly at the RX, or 6° off in pan. The offset lowers the link margin, so the RX has to point more precisely. |
| **drift every N steps** | integer | 30 | Track only: how often the TX beam drifts. |
| **drift size (deg)** | float | 6 | Track only: maximum pan drift per event (tilt drift is half this). Total drift is capped at twice this value from ideal aim. |

### RX Node / TX Node tabs

<p align="center">
  <img src="media/RX_node_1.PNG" width="420" alt="RX Node tab with position, orientation, rotational limits and linear movement limit fields">
</p>

Per-antenna geometry, beam, motion limits and RF setting. Both tabs have the same fields except the RF field (sensitivity on RX, transmit power on TX). Press **Apply** to commit.

| Field | Units | Default (RX / TX) | Meaning |
| ----- | ----- | ----------------- | ------- |
| **x, y, z** | m | 18, 22, 8 / 0, 0, 5 | Home position. Distances feed the Friis path loss, so coordinates are in meters. |
| **pan°** | deg | 0 | Azimuth, rotation about the vertical (z) axis. |
| **tilt°** | deg | 0 | Elevation. |
| **HPBW°** | deg | 15 | Half-power beamwidth of the analytic beam. Ignored while a pattern is loaded. |
| **pan min / pan max** | deg | −180 / 180 | Pan limits. A full 360° span wraps around; a narrower span clamps. |
| **tilt min / tilt max** | deg | −45 / 45 | Tilt limits (clamped). |
| **±x, ±y, ±z** | m | 0 / 0 / 0 | Linear travel from home per axis. **0 locks the axis.** Unlocking an RX axis adds two move actions and distance bins to the state. |
| **Sensitivity (dBm)** | dBm | −30 | RX only. The link is up when received power ≥ this value. |
| **TX power (dBm)** | dBm | 10 | TX only. |

With the defaults (5.8 GHz, 15° beams, 28.6 m separation) the perfectly aligned link gives about −21.6 dBm, an 8.4 dB margin over the −30 dBm sensitivity.

### Patterns tab

Load a measured or simulated radiation pattern for either node, or revert to the analytic beam. Each node's two principal-plane cuts are drawn as polar plots.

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

**CSV format:** three columns, `phi`, `theta`, `gain` in dBi, forming a complete phi × theta grid (one row per pair). A header is optional; columns whose names contain `phi`, `theta` or `gain` are detected automatically, and otherwise the first three columns are used in that order. HFSS gain exports work as-is, for example:

```csv
Phi[deg],Theta[deg],dB(GainTotal)
-180,0,3.28018
-178,0,3.28018
...
```

An example file is included at [`src/rl_antenna_sim/tests/data/sample_pattern.csv`](src/rl_antenna_sim/tests/data/sample_pattern.csv).

When a pattern is loaded:

- The pattern's peak direction is treated as the antenna's boresight. Gain is looked up by the total off-boresight angle along the elevation cut through the peak (see [Known limitations](#known-limitations)).
- RX sensitivity is automatically set 6 dB below the best-aligned received power, and the log warns if the link cannot close.
- The current Q-table is discarded and a new one is created on the next **Start**.

The desktop app is recommended for this tab because it uses the native file picker.

### RL Options tab

| Field | Default | Meaning |
| ----- | ------- | ------- |
| **alpha** | 0.3 | Learning rate. |
| **gamma** | 0.9 | Discount factor. |
| **epsilon** | 0.3 | Initial exploration rate (ε-greedy). Used when a new Q-table is created. |
| **eps decay** | 0.995 | Per-episode multiplicative decay of ε, with a floor of 0.02. |
| **freq (GHz)** | 5.8 | Carrier frequency for free-space path loss. |
| **step (deg)** | 5 | Pan/tilt change per action. Also sets the angular state-bin size. |
| **move step (m)** | 1.0 | Linear move per action, when an RX axis is unlocked. |
| **max steps/ep** | 250 | Step cap per episode. |
| **episodes** | 400 | Episodes per **Start**. Encoder mode typically needs 1500–2500. |
| **draw every N** | 4 | Redraw the scene every N steps. Lower is smoother but slower. |
| **delay (ms)** | 30 | Pause after each redraw, to slow the animation. |
| **Greedy demo (no learning)** | off | Replay the current policy with no exploration and no Q updates. |

| Button | Action |
| ------ | ------ |
| **Save Q** | Save the Q-table to `q_tables.npz` in the working directory. |
| **Load Q** | Load `q_tables.npz` from the working directory. Its shape must match the current state/action space. |
| **Export run** | Write a timestamped folder under `exports/` (below). |

### Exported files

**Export run** writes `exports/run_<timestamp>_<scenario>_<sensing>/` containing:

| File | Contents |
| ---- | -------- |
| `run_config.json` | Scenario, sensing, hyperparameters, node geometry and RF settings, loaded pattern files, frequency, timestamp. |
| `episodes.csv` | One row per episode: steps, success, link uptime, final Pr / margin / RX error, ε. This is the learning-curve data. |
| `steps.csv` | Per-step trajectory (action, RX pan/tilt, pointing error, Pr, reward, link state, TX drift) for the 50 most recent episodes. |
| `learning_curve.png` | Rolling success rate and steps per episode. |
| `final_scene.png` | The 3D scene at export time. |

## Known limitations

These are current behaviors worth knowing when interpreting results.

- **Switching scenario or sensing mode keeps the old Q-table.** Both sensing modes use the same table shape, so the app does not detect the change. Press **Clear** after switching. Changing step size or linear limits does reset the table.
- **In Track, the drift moves the TX beam, not the TX position.** The RX's best pointing direction does not change when the TX drifts, so Track measures how well the RX settles and holds alignment while margin fluctuates, not how it follows a moving target.
- **Loaded patterns are used as a one-dimensional cut.** Gain depends only on off-boresight angle, taken along the elevation plane through the peak; azimuth asymmetry is ignored. Reported HPBW for patterns whose peak is near θ = 0 measures only one side of the beam.
- **Encoder-mode policies are tied to one geometry.** The learned table maps the RX's absolute pose to actions, so moving either node requires retraining.
- **Exports record the GUI values at export time**, not necessarily the values used during training, and no random seed is recorded.

## Roadmap

- **Hardware tutorials:** the mechanical build from the original presentation (servo rail, LoRa link, spectrum-analyzer reader, patch antennas) is being revised with an updated parts list and will return after re-testing.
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