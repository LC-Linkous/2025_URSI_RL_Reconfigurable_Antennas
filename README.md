# 2025_URSI_RL_Reconfigurable_Antennas

[![License: GPL v2](https://img.shields.io/badge/License-GPL_v2-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.23919%2FUSNC--URSINRSM66067.2025.10907084-1f57b6.svg)](https://doi.org/10.23919/USNC-URSINRSM66067.2025.10907084)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org)
[![Built with Flet](https://img.shields.io/badge/Built%20with-Flet-blue.svg)](https://flet.dev)

Reinforcement-learning control of a mechanically reconfigurable antenna, developed in an open-source Python simulation. This repository accompanies the paper *"Reinforcement Learning Controlled Mechanically Reconfigurable Antennas"* (2025 USNC-URSI NRSM, Boulder, CO) — see [Citation](#citation).

> **This repository has been updated since the conference presentation.** The
> simulator has been substantially extended and rewritten (Flet GUI, a real
> Friis link budget, blind vs. privileged sensing modes, measured-pattern
> loading, and a run-export system). The hardware build and tutorials from the
> original presentation are being revised and are temporarily removed; see
> [Roadmap](#roadmap).

<p align="center">
        <img src="media/main_screen.png" height="400">
</p>
   <p align="center">The main GUI with the RX and TX antennas</p>


## Contents

- [What's here](#whats-here)
- [Quick start](#quick-start)
- [Functionality & UI reference](#functionality--ui-reference)
  - [Main window & run controls](#main-window--run-controls)
  - [Experiment tab](#experiment-tab)
  - [RX Node / TX Node tabs](#rx-node--tx-node-tabs)
  - [Patterns tab](#patterns-tab)
  - [RL Options tab](#rl-options-tab)
  - [Exported files](#exported-files)
- [Roadmap](#roadmap)
- [Resources](#resources)
- [Citation](#citation)

## What's here

```
2025_URSI_RL_Reconfigurable_Antennas/
  src/
    rl_antenna_sim/      the simulator — a standalone Python project
                         (run it without any hardware; full docs in its README)
  media/                 project images
  docs/                  project notes and supplementary material
  CITATION.cff           how to cite this work
```

The simulator is a self-contained sub-project under `src/rl_antenna_sim/`. It
models two planar antennas (a transmitter (TX) and a receiver (RX)) and uses
reinforcement learning to drive the RX into alignment with the TX so the link
closes. It runs entirely in software.

**For run instructions, internals, and the test suite, see the simulator's own README: [`src/rl_antenna_sim/README.md`](src/rl_antenna_sim/README.md).** The sections below summarize the project and serve as a reference manual for the GUI's input options.

## Quick start

```bash
cd src/rl_antenna_sim
pip install -r requirements.txt
python main.py
```

The first run will take a few moments to setup with the Flet UI, but subsequent runs will be faster. 

Full instructions, the test suite, and developer notes are in [`src/rl_antenna_sim/README.md`](src/rl_antenna_sim/README.md).

## Functionality & UI reference

The GUI has a 3D scene on the left (the two antennas, their HPBW cones, and the
line-of-sight link) and a set of configuration tabs, a status log, and run
controls on the right. This section documents every input.


### Main window & run controls

| Control  | Action                                                                 |
| -------- | ---------------------------------------------------------------------- |
| **Start** | Begin training (or a greedy demo) with the current settings. The scene animates as the RX searches. |
| **Stop**  | Interrupt the current run. The learned Q-table is kept.                |
| **Clear** | Reset the Q-table and re-randomize the RX orientation.                 |
| Status log | Timestamped messages: episode results, settings applied, warnings.    |

### Experiment tab

Selects which experiment runs and what the RX is allowed to observe.

| Option | Choices | Default | Meaning |
| ------ | ------- | ------- | ------- |
| **Scenario** | Search / Track | Search | *Search*: TX fixed, RX starts random and must find it. *Track*: both start aligned, the TX drifts periodically, and the RX must re-align (it is not told the TX moved). |
| **RX sensing** | Pointing error / Encoder + signal | Pointing error | *Pointing error*: the RX state is its true error to the TX — fast, but the agent effectively knows the bearing. *Encoder + signal*: the RX sees only its own pan/tilt and learns from received-signal power alone — genuine blind discovery. |
| **TX aim** | Straight at RX / Slightly off | Straight at RX | Whether the fixed TX points exactly at the RX, or a fixed offset that makes alignment tighter. |
| **drift every N steps** | integer | 30 | (Track only) how often the TX drifts. |
| **drift size (deg)** | float | 6 | (Track only) maximum drift step magnitude. |

> Changing scenario, sensing, or step size changes the Q-table shape and starts
> a fresh table.

### RX Node / TX Node tabs

Per-antenna geometry, beam, movement limits, and RF settings. Both tabs share
the same fields; the only difference is the RF field (RX has sensitivity, TX
has transmit power). **Apply** commits the values.

| Field | Units | Default (RX / TX) | Meaning |
| ----- | ----- | ----------------- | ------- |
| **x, y, z** | model units | 18,22,8 / 0,0,5 | Node home position. |
| **pan°** | degrees | 0 | Azimuth orientation (about the vertical axis). |
| **tilt°** | degrees | 0 | Elevation orientation. |
| **HPBW°** | degrees | 15 | Half-power beamwidth of the cone (overridden when a pattern is loaded). |
| **pan min / pan max** | degrees | −180 / 180 | Rotational limits in pan. A full ±180 span wraps; a narrower span clamps. |
| **tilt min / tilt max** | degrees | −45 / 45 | Rotational limits in tilt. |
| **±x, ±y, ±z** | model units | 0 / 0 / 0 | Linear travel from the home position per axis; **0 locks that axis**. Unlocking an axis adds movement actions to the RX. |
| **Sensitivity (dBm)** (RX) | dBm | −30 | Minimum received power for the link to be "up". |
| **TX power (dBm)** (TX) | dBm | 10 | Transmit power. |

### Patterns tab

Load a measured/simulated radiation pattern for either node, or revert to the
analytic cone. Each node's two principal-plane polar cuts are drawn here.

| Control | Action |
| ------- | ------ |
| **Load TX CSV / Load RX CSV** | Load a pattern from a CSV of `phi, theta, gain(dBi)` over the sphere (e.g. an HFSS export). The link budget and RL reward then use the interpolated real pattern, sidelobes included. |
| **Revert TX to cone / Revert RX to cone** | Discard the loaded pattern and return to the analytic HPBW cone. |

Notes: column names containing `phi` / `theta` / `gain` are auto-detected (else
the first three columns are used in order). On load, the RX sensitivity is
auto-calibrated to the pattern's achievable budget, with a warning if the link
is infeasible. Loading or reverting resets the Q-table on the next Start.

<!-- media: patterns tab -->
<!-- ![Patterns tab](media/patterns_tab.png) -->

### RL Options tab

Q-learning hyperparameters, link/motion settings, visualization rate, and the
data buttons.

| Field | Default | Meaning |
| ----- | ------- | ------- |
| **alpha** | 0.3 | Learning rate. |
| **gamma** | 0.9 | Discount factor. |
| **epsilon** | 0.3 | Initial exploration rate. |
| **eps decay** | 0.995 | Per-episode multiplicative decay of epsilon. |
| **freq (GHz)** | 5.8 | Carrier frequency for the Friis path loss. |
| **step (deg)** | 5 | Pan/tilt increment per action (also sets the state-bin resolution). |
| **move step (m)** | 1.0 | Linear movement increment per action (when a node axis is unlocked). |
| **max steps/ep** | 250 | Step cap per episode. |
| **episodes** | 400 | Number of episodes per Start. |
| **draw every N** | 4 | Render the scene every N steps (lower = smoother, slower). |
| **delay (ms)** | 30 | Pause between rendered frames, to slow the animation for viewing. |
| **Greedy demo (no learning)** | off | Replay the current policy without exploration or Q updates. |

| Button | Action |
| ------ | ------ |
| **Save Q** | Save the learned Q-table to `q_tables.npz`. |
| **Load Q** | Load a Q-table (must match the current state/action shape). |
| **Export run** | Write a timestamped folder under `exports/` (see below). |

### Exported files

**Export run** writes a timestamped folder containing:

| File | Contents |
| ---- | -------- |
| `run_config.json` | Full provenance: scenario, sensing, hyperparameters, geometry, per-node RF settings, loaded pattern files, frequency, timestamp. |
| `episodes.csv` | One row per episode — the learning-curve data (steps, success, link-uptime, final Pr/margin/error, epsilon). |
| `steps.csv` | Per-step trajectory (action, RX pan/tilt, pointing error, received power, reward, link state) for the most recent episodes. |
| `learning_curve.png` | Rolling success rate and steps-to-align vs episode. |
| `final_scene.png` | The 3D scene at export time. |

## Roadmap

- **Hardware tutorials** — the mechanical build (servo rail, LoRa link, spectrum
  analyzer reader, patch antennas) from the original presentation is being
  revised with an updated parts list and will be re-added after re-testing.
- **Hardware-in-the-loop mode** — a future extension that drives the same RL
  code from real servo positions and measured power instead of the simulated
  link budget. The simulator will always remain runnable standalone, without
  hardware.

## Resources

- Paper (IEEE Xplore): https://ieeexplore.ieee.org/abstract/document/10907084
- Project blog: <!-- TODO: blog URL -->

## Citation

If you use this work, please cite the paper. A `CITATION.cff` is provided at the
repository root (GitHub will render a "Cite this repository" link).

> L. Linkous, E. Karincic, M. Suche and E. Topsakal, "Reinforcement Learning
> Controlled Mechanically Reconfigurable Antennas," 2025 United States National
> Committee of URSI National Radio Science Meeting (USNC-URSI NRSM), Boulder,
> CO, USA, 2025, pp. 61-62, doi: 10.23919/USNC-URSINRSM66067.2025.10907084.