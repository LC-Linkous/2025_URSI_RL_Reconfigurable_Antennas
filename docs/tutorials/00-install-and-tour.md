# Part 0: Install and tour

**Goal:** install the simulator, start it, and learn to read everything the
window shows you.
**Time:** about 10 minutes.
**You'll need:** Python 3.10 or newer, and Git (or a downloaded ZIP of the
repository).

[Tutorial index](README.md) · Next: [Part 1, Your first training run](01-first-training-run.md)

---

## 1. Get the code and install it

Clone the repository and create a virtual environment, so the simulator's
packages stay separate from the rest of your Python setup.

**Windows (PowerShell):**

```powershell
git clone https://github.com/LC-Linkous/2025_URSI_RL_Reconfigurable_Antennas.git
cd 2025_URSI_RL_Reconfigurable_Antennas
python -m venv .venv
.venv\Scripts\Activate.ps1
cd src
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
git clone https://github.com/LC-Linkous/2025_URSI_RL_Reconfigurable_Antennas.git
cd 2025_URSI_RL_Reconfigurable_Antennas
python3 -m venv .venv
source .venv/bin/activate
cd src
pip install -r requirements.txt
```

This installs three packages: Flet (the GUI), NumPy and Matplotlib.

## 2. Check the install

From `src/`, run the fast tests:

```bash
python -m pytest -m "not slow"
```

You should see every test pass, ending with a line like
`... passed, 7 deselected`. The deselected ones are the slow training tests,
which you don't need now. If pytest isn't found, install it with
`pip install pytest`.

## 3. Start the simulator

```bash
cd rl_antenna_sim
python main.py
```

`main.py` has to be run from inside `rl_antenna_sim/`. The first launch takes a
little longer while Flet sets up its desktop window.

Prefer your web browser? Run `python main.py --web` instead. The first time,
Flet downloads its web component, so you need an internet connection once.
Everything in these tutorials works the same either way.

![The simulator window just after launch, with the Experiment tab open](images/00-gui-window.png)

*The window right after launch: the 3D scene on the left, the settings tabs,
Status log and buttons on the right.*

The window has two halves:

- **Left:** a live 3D view of the two antennas.
- **Right:** five settings tabs at the top, a **Status** log in the middle, and
  the **Start**, **Stop** and **Clear** buttons at the bottom.

## 4. Read the 3D scene

![The 3D scene at the start of an episode](images/00-scene-start.png)

*An episode start: the TX is aimed at the RX, and the RX points in a random
direction.*

What you're looking at:

- **TX** (blue, at x = 0, y = 0, z = 5 m) is the transmitter. It doesn't learn;
  at the start of each episode it is aimed straight at the RX.
- **RX** (orange, at x = 18, y = 22, z = 8 m) is the receiver on a pan/tilt
  mount. It is the one that learns where to point.
- The **black line** on each antenna is its boresight, the direction it points.
- The **cone** around each boresight shows the beam: 15° wide at its half-power
  points (the HPBW). A cone turns **green** when that antenna is on target,
  which is why the TX cone is already green.
- The **dashed line** is the line of sight between them. It is **red** while
  the link is down and turns **green** when it's up.

The three lines of text above the scene are the most useful readout in the
simulator:

| Text | Meaning |
| ---- | ------- |
| `searching...` or `LINK UP` | Whether the link is currently closed. |
| `[search · pointing error]` | The scenario and sensing mode (Part 2 and Part 3 cover these). |
| `Pr -55.3 dBm` | Received power at the RX right now. |
| `sens -30` | RX sensitivity: the link is up when Pr is at least this. |
| `margin -25.3 dB` | Pr minus sensitivity. Negative means the link is down; the RX needs 25.3 dB more. |
| `TX err 0.0°`, `RX err 98.1°` | How far each antenna's boresight is from pointing straight at the other. |
| `d 28.6 m` | Distance between the antennas. |

While training runs, the title also shows the episode, step and ε (the
exploration rate, covered in Part 1).

Now compare the same scene with the RX pointed straight at the TX:

![The same scene with the link up](images/00-scene-link-up.png)

*Both antennas on target: 0° error each, and the link is up.*

With both antennas perfectly aligned, the received power is −21.6 dBm. That
is the best this setup can do, and it clears the −30 dBm sensitivity by
**8.4 dB**. That 8.4 dB is the room the RX has: it doesn't need to point
perfectly, just well enough to lose less than 8.4 dB of gain.

## 5. Tour the tabs

Click through the five tabs. You don't need to change anything yet.

| Tab | What it holds |
| --- | ------------- |
| **Experiment** | What the experiment is: the scenario (Search or Track), what the RX can sense, the TX pan offset and the drift settings for Track. |
| **RX Node** | The receiver: position, beamwidth, how far it can turn or move, and its sensitivity, plus a grey readout of where it's pointing right now. |
| **TX Node** | The same for the transmitter, with transmit power in place of sensitivity. |
| **Patterns** | Load a measured antenna pattern instead of the ideal cone (Part 5). |
| **RL Options** | The learning settings, how often the scene redraws, and the **Save Q**, **Load Q** and **Export run** buttons. |

![The RL Options tab with its default values](images/00-gui-rl-options.png)

*The RL Options tab with its default values. The **Data** buttons (Save Q,
Load Q, Export run) are just below; scroll the tab to reach them.*

The **Patterns** tab shows each antenna's beam as two polar plots. With no
pattern loaded, you see the ideal 15° cone:

![Polar plots of the ideal cone](images/00-polar-cone.png)

*The default beam in the elevation (tilt) and azimuth (pan) planes. 0° is
straight ahead.*

Each settings tab has an **Apply** button. If you type a value that doesn't
make sense, such as a tilt limit outside ±90°, nothing changes and the Status
log explains why in red.

## 6. Try the buttons

1. Press **Clear** a few times. Each press starts a new episode: the RX jumps
   to a new random orientation and the title numbers change. The TX error
   stays at 0.0° because the TX is always re-aimed at the RX.
2. Watch the **Status** log. It starts with
   `Ready. Configure the nodes, then press Start to train.`, followed by a
   `Link budget` line with the same 8.4 dB margin (Part 4 explains it), and
   records everything the simulator does, with a timestamp.

Leave **Start** for Part 1.

## Check your understanding

<details>
<summary>1. The title says <code>margin -12.0 dB</code>. Is the link up?</summary>

No. A negative margin means received power is below the sensitivity; the
link is up only when the margin is 0 dB or more.
</details>

<details>
<summary>2. Why is the TX error always 0.0° at the start of an episode?</summary>

The TX doesn't learn. At every episode start it is aimed straight at the RX
(unless you set a **TX pan offset** in the Experiment tab). Only the RX has to
find its way.
</details>

<details>
<summary>3. Perfect alignment gives 8.4 dB of margin. What would happen if the
RX sensitivity were −20 dBm instead of −30 dBm?</summary>

The best possible received power is −21.6 dBm, which is below −20 dBm, so the
link could never close, no matter how well the RX points. (When you press
**Start** in that situation, the Status log warns you.)
</details>

## Next

In [Part 1](01-first-training-run.md) you'll press **Start** and watch the RX
learn to find the TX.
