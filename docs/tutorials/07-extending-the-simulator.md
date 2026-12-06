# Part 7: Extending the simulator

**Goal:** find your way around the code, try a new reward term from your own
script, add a new sensing mode to the simulator itself, and test it.
**Time:** about an hour.
**You'll need:** Parts 1, 2 and 6 done, Git, and a little Python (classes and
inheritance).

Previous: [Part 6, Experiments you can reproduce](06-reproducible-experiments.md) · [Tutorial index](README.md)

---

## Why this matters

The simulator is built to be changed. Everything the earlier parts used (the
reward, what the RX senses, how the TX drifts) is a few dozen lines of plain
Python. This part shows you two ways to change it:

- **From your own script**, without touching the simulator: good for trying an
  idea quickly.
- **In the simulator's code**, with a test: good for something you want in the
  GUI and want to keep.

## 1. A map of the code

Everything lives in `src/rl_antenna_sim/`:

| File | What it does |
| ---- | ------------ |
| `main.py` | starts the GUI |
| `sim/antenna.py` | one node: position, pan/tilt, limits, beam, power or sensitivity |
| `sim/link_budget.py` | the Friis link budget and the cone beam model (Part 4) |
| `sim/pattern.py` | loading and looking up a measured pattern (Part 5) |
| `sim/validation.py` | checks on settings typed into the GUI |
| `sim/environment.py` | **the learning problem**: actions, sensing modes, scenarios, TX drift, reward |
| `rl/q_agent.py` | the Q-table, ε-greedy choice and the Q-learning update |
| `rl/trainer.py` | runs episodes, logs them, saves and loads Q-tables (Part 6) |
| `rl/export.py` | **Export run** |
| `ui/` | the GUI (`app.py`), 3-D scene (`plot3d.py`) and polar plot (`polar.py`) |
| `tests/` | the test suite |

One training step, start to finish:

1. `Trainer` asks `QAgent.choose(state)` for an action.
2. `AlignmentEnv.step(action)` turns the RX (`AntennaControl.apply`), drifts
   the TX if it's time (Track), and recomputes the link.
3. `AlignmentEnv._reward` scores the step; `AntennaControl.state` describes
   where the RX is now, in whatever way the sensing mode allows.
4. `Trainer` passes the reward and new state to `QAgent.update`.

So a new **reward** idea belongs in step 3's reward, and a new **sensing mode**
in step 3's state.

## 2. Run the tests first

Before changing anything, check that everything passes, so you'll know any
failure later is yours. From `src/rl_antenna_sim/`:

```bash
python -m pytest -m "not slow"
```

```text
168 passed, 7 deselected in 85.84s (0:01:25)
```

(The 7 deselected tests train the RX end to end and take a few minutes; run
plain `python -m pytest` to include them.)

## 3. Try a reward term from a script

In Part 3 the Track RX held the link well. But watch a demo closely and some
trained RXs never stop moving: they step back and forth across the beam,
link up the whole time. A real positioner that fidgets like that wastes power
and wears out its motors. So try charging the RX a small cost for every pan or
tilt step.

You don't need to edit the simulator for this. Make a **subclass** of
`AlignmentEnv` that calls the original `step` and then adjusts the reward:

```python
# save as: movement_cost.py
from statistics import mean

from sim.antenna import Antenna
from sim.environment import AlignmentEnv
from rl.trainer import Trainer


class MovementCostEnv(AlignmentEnv):
    """The standard environment, plus a cost for every pan or tilt step."""

    def __init__(self, *args, move_cost=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.move_cost = move_cost
        self.moves = self.steps = 0          # counted for the demo

    def step(self, rx_action):
        state, reward, done, info = super().step(rx_action)
        kind, _ = self.rx_ctl.actions()[rx_action]
        self.steps += 1
        if kind != "hold":
            self.moves += 1
            reward -= self.move_cost
        return state, reward, done, info


def run(scenario, move_cost, seed):
    tx = Antenna("TX", (0.0, 0.0, 5.0), hpbw=15, tilt_limits=(-45, 45))
    rx = Antenna("RX", (18.0, 22.0, 8.0), hpbw=15, tilt_limits=(-45, 45))
    env = MovementCostEnv(tx, rx, step_deg=5, scenario=scenario,
                          drift_period=30, drift_deg=6,   # the GUI's defaults
                          move_cost=move_cost)
    tr = Trainer(env, alpha=0.3, gamma=0.9, epsilon=0.3, epsilon_decay=0.995,
                 max_steps=250, seed=seed)
    tr.run(300 if scenario == "track" else 400)
    env.moves = env.steps = 0
    tr.run(20, greedy=True)
    demo = [r for r in tr.episode_log if r["mode"] == "greedy"]
    return {"success": mean(r["success"] for r in demo),
            "uptime": mean(r["link_uptime"] for r in demo),
            "steps": mean(r["steps"] for r in demo),
            "moving": env.moves / env.steps}


for scenario in ("track", "search"):
    for move_cost in (0.0, 0.5, 2.0):
        res = [run(scenario, move_cost, seed) for seed in range(1, 6)]
        avg = {k: mean(r[k] for r in res) for k in res[0]}
        print(f"{scenario:6s} cost {move_cost:3.1f}: "
              f"success {avg['success']:4.0%}  uptime {avg['uptime']:4.0%}  "
              f"steps {avg['steps']:5.1f}  moving {avg['moving']:4.0%} of steps")
```

Save it next to `main.py` and run it (5–10 minutes):

```text
track  cost 0.0: success  94%  uptime  94%  steps 250.0  moving  43% of steps
track  cost 0.5: success  95%  uptime  93%  steps 250.0  moving  26% of steps
track  cost 2.0: success  91%  uptime  91%  steps 250.0  moving   0% of steps
search cost 0.0: success 100%  uptime   8%  steps  24.9  moving 100% of steps
search cost 0.5: success  80%  uptime   9%  steps  64.8  moving  27% of steps
search cost 2.0: success   4%  uptime   3%  steps 240.1  moving   0% of steps
```

(A Search episode ends as soon as the link closes, so its uptime is always
low; look at success and steps there.)

**In Track** it does what you hoped. With no cost, the trained RX moves on
43% of its steps; with a cost of 2 it hardly moves at all, and
link uptime barely changes (94% → 91%). With beam
drift the RX's best pointing never changes, so standing still is the right
answer.

**In Search** the same term is a disaster. A cost of 0.5 already slows the RX
down, and at 2 it stops moving and almost never finds the link
(4% success). Each step toward the TX earns only a little
shaping reward, and now costs more than that; the +10 bonus for closing the
link is too many steps away to make up for it, so standing still looks best.

The lesson: a reward term interacts with every other term, and it can be right
for one scenario and wrong for another. If you add one to the simulator, make
it a setting (off by default) and check it in every scenario. This is also why
the simulator keeps the Part 5 reward as it is: tuning a reward around one
case tends to break another.

## 4. Add a sensing mode to the simulator

A real encoder isn't perfect: backlash, resolution and mounting errors all
make the reading differ from where the antenna actually points. Let's add an
**`encoder_noisy`** mode: the blind encoder of Part 2, but every reading is off
by a random error with a standard deviation of 3°.

This time the change goes in the simulator itself, so it appears in the GUI.
Work on a branch:

```bash
git switch -c encoder-noisy
```

The changes are shown as diffs: lines starting with `+` are added, lines with
`-` removed, and the rest are there to show you where. Make the same edits in
your copy.

**The mode itself,** in `sim/environment.py`. Four changes: register the name,
mark it blind (so it gets the blind reward, which can't leak the TX
direction), add the noise when the state is read, and share the environment's
random generator so that seeds still reproduce every run (Part 6):

```diff
--- a/src/rl_antenna_sim/sim/environment.py
+++ b/src/rl_antenna_sim/sim/environment.py
@@ -41,8 +41,11 @@ N_DIST_BINS = 8     # distance resolution (only used when RX can move)
 # multiplies the table size.
 MARGIN_EDGES_DB = (-20.0, -10.0, -3.0, 0.0)

-SENSING_MODES = ("error", "encoder", "encoder_signal")
-BLIND_SENSING = ("encoder", "encoder_signal")
+SENSING_MODES = ("error", "encoder", "encoder_signal", "encoder_noisy")
+BLIND_SENSING = ("encoder", "encoder_signal", "encoder_noisy")
+
+# "encoder_noisy": standard deviation of the encoder reading error (deg)
+ENCODER_NOISE_DEG = 3.0


 def _wrap180(deg):
@@ -81,6 +84,8 @@ class AntennaControl:
         # callable -> received power (dBm); set by the env. Used by
         # "encoder_signal" when state() is called without a reading.
         self.power_fn = None
+        # random generator for "encoder_noisy"; the env shares its own
+        self.rng = None

     # ---- action space ----

@@ -187,6 +192,9 @@ class AntennaControl:
         if self.sensing in BLIND_SENSING:
             # the antenna's own absolute pan/tilt — no target info
             pa, ta = self.antenna.pan, self.antenna.tilt
+            if self.sensing == "encoder_noisy":
+                pa += self.rng.normal(0.0, ENCODER_NOISE_DEG)
+                ta += self.rng.normal(0.0, ENCODER_NOISE_DEG)
         else:  # "error": signed error toward the (known) target
             pa, ta = self.errors()
         s = (self._ang_bin(pa, "pan"), self._ang_bin(ta, "tilt"),
@@ -228,6 +236,7 @@ class AlignmentEnv:
         self.rx_ctl.target_pos = self.tx.position
         self.rx_ctl.power_fn = self.received_power_dbm
         self.rng = np.random.default_rng(seed)
+        self.rx_ctl.rng = self.rng
         self._step_in_episode = 0
         self._refresh_ranges()

@@ -247,6 +256,7 @@ class AlignmentEnv:
     def reseed(self, seed):
         """Restart the env's RNG (episode starts, TX drift) from seed."""
         self.rng = np.random.default_rng(seed)
+        self.rx_ctl.rng = self.rng

     def config_signature(self):
         """Everything that changes what a Q-table's states and actions
```

**The GUI,** in `ui/app.py` (the **RX sensing** list) and `ui/plot3d.py` (the
label above the 3-D scene):

```diff
--- a/src/rl_antenna_sim/ui/app.py
+++ b/src/rl_antenna_sim/ui/app.py
@@ -277,7 +277,8 @@ class ExperimentTab(ft.Column):
             [("error", "Pointing error — RX knows the bearing (fast)"),
              ("encoder", "Encoder only — RX discovers it blind"),
              ("encoder_signal",
-              "Encoder + signal — blind, sees link margin")])
+              "Encoder + signal — blind, sees link margin"),
+             ("encoder_noisy", "Noisy encoder — blind, 3° reading noise")])
         # 0 = TX points straight at the RX; a pan offset lowers the link
         # margin so the RX has to align more precisely
         self.f_tx_offset = _num_field("TX pan offset (deg, 0 = at RX)", 0,
```

```diff
--- a/src/rl_antenna_sim/ui/plot3d.py
+++ b/src/rl_antenna_sim/ui/plot3d.py
@@ -91,7 +91,8 @@ class SceneRenderer:
         sns = st.get("sensing", "error")
         sns_label = {"error": "pointing error",
                      "encoder": "blind (encoder)",
-                     "encoder_signal": "blind (encoder + signal)"
+                     "encoder_signal": "blind (encoder + signal)",
+                     "encoder_noisy": "blind (noisy encoder)"
                      }.get(sns, sns)
         head = "LINK UP" if st["link_up"] else "searching..."
         title = f"{head}    [{scn} · {sns_label}]"
```

That's all. Some things come for free: the Q-table's recorded settings
include the sensing mode, so **Load Q** won't mix a noisy table with a clean
one, and exports record the mode too.

Start the GUI. **RX sensing** now offers the new mode:

![The new mode in the RX sensing list](images/07-gui-noisy-option.png)

## 5. Test it

Add three tests to the end of `tests/test_environment.py`, the file that
already tests the other sensing modes. They use the `env_factory` fixture from
`tests/conftest.py`, which builds the default setup:

```diff
--- a/src/rl_antenna_sim/tests/test_environment.py
+++ b/src/rl_antenna_sim/tests/test_environment.py
@@ -202,3 +202,24 @@ def test_drift_mode_is_part_of_signature(env_factory):
     a = env.config_signature()
     env.drift_mode = "beam"
     assert env.config_signature() == a
+
+
+def test_noisy_encoder_has_the_encoder_shape(env_factory):
+    noisy = env_factory(sensing="encoder_noisy")
+    plain = env_factory(sensing="encoder")
+    assert noisy.rx_ctl.state_shape == plain.rx_ctl.state_shape
+
+
+def test_noisy_readings_scatter_around_the_true_pose(env_factory):
+    e = env_factory(sensing="encoder_noisy")
+    e.reset()
+    e.rx.pan, e.rx.tilt = 0.0, 0.0
+    pans = {e.rx_ctl.state()[0] for _ in range(200)}
+    assert len(pans) > 1                  # the reading moves...
+    assert max(pans) - min(pans) <= 6     # ...but only by a few 5° bins
+
+
+def test_same_seed_same_noisy_readings(env_factory):
+    a = env_factory(sensing="encoder_noisy", seed=4)
+    b = env_factory(sensing="encoder_noisy", seed=4)
+    assert [a.reset() for _ in range(20)] == [b.reset() for _ in range(20)]
```

The first checks the new mode's Q-table has the same layout as the plain
encoder's; the second, that readings vary, but only by a few bins; the third,
that a seed still reproduces the noise. Run the suite again:

```bash
python -m pytest -m "not slow"
```

```text
171 passed, 7 deselected in 115.16s (0:01:55)
```

Three more than before, and nothing else broke.

## 6. Does noise hurt?

Now use the new mode. This script trains the blind RX for 2000 episodes (as in
Part 2) at several noise levels, setting `ENCODER_NOISE_DEG` from the script.
It takes 5–10 minutes:

```python
# save as: noise_sweep.py
from statistics import mean

import sim.environment
from sim.antenna import Antenna
from sim.environment import AlignmentEnv
from rl.trainer import Trainer


def run(sensing, seed):
    tx = Antenna("TX", (0.0, 0.0, 5.0), hpbw=15, tilt_limits=(-45, 45))
    rx = Antenna("RX", (18.0, 22.0, 8.0), hpbw=15, tilt_limits=(-45, 45))
    env = AlignmentEnv(tx, rx, step_deg=5, sensing=sensing)
    tr = Trainer(env, alpha=0.3, gamma=0.9, epsilon=0.3, epsilon_decay=0.995,
                 max_steps=250, seed=seed)
    tr.run(2000)
    tr.run(20, greedy=True)
    demo = [r for r in tr.episode_log if r["mode"] == "greedy"]
    return mean(r["success"] for r in demo), mean(r["steps"] for r in demo)


for sensing, noise in (("encoder", 0), ("encoder_noisy", 3),
                       ("encoder_noisy", 6), ("encoder_noisy", 10)):
    sim.environment.ENCODER_NOISE_DEG = noise
    res = [run(sensing, seed) for seed in range(1, 6)]
    print(f"{sensing:13s} noise {noise:2d}°: "
          f"demo success {mean(r[0] for r in res):4.0%}, "
          f"steps {mean(r[1] for r in res):4.1f}")
```

```text
encoder       noise  0°: demo success 100%, steps 23.0
encoder_noisy noise  3°: demo success 100%, steps 25.2
encoder_noisy noise  6°: demo success 100%, steps 25.4
encoder_noisy noise 10°: demo success 100%, steps 30.9
```

Even 10° of noise, twice the 5° step, costs only a few steps per episode, and
every demo episode still succeeds. Why so little? The link closes anywhere
within about 12.5° of the TX (Part 4), so the RX only needs a rough idea of
where it's pointing; a reading a bin or two off still sends it the right way.

## 7. A checklist for your own changes

When you add a sensing mode, a scenario or a setting:

- **Where it's defined:** `SENSING_MODES`, and `BLIND_SENSING` if the RX
  shouldn't know where the TX is.
- **Randomness:** draw from the environment's generator (`env.rng`), never
  from `random` or a new generator, or seeds stop reproducing runs.
- **Q-table meaning:** if your change alters what a state or action *means*,
  make sure it's in `config_signature()` (the sensing mode already is).
- **GUI:** the dropdown in `ui/app.py` and the label in `ui/plot3d.py`.
- **Tests:** in the matching `tests/test_*.py` (see `tests/README.md`); mark
  anything that trains to convergence `@pytest.mark.slow`.
- **Docs:** the sensing modes section of `src/README.md`.

When you push, GitHub Actions runs the same tests on two Flet versions; the
badge on the README turns red if anything fails.

## Try this

1. **Tighter link.** In `noise_sweep.py`, give the RX `sensitivity_dbm=-23`.
   That leaves 1.4 dB of margin, so the link closes only within about 5° of
   the TX (Part 4's formula). Does noise cost more steps now?
2. **Noise in the GUI label.** The dropdown says "3° reading noise" even if
   you change `ENCODER_NOISE_DEG`. Build the label from the constant instead.
3. **A tilt-only cost.** Tilt motors are often slower than pan motors. Change
   `MovementCostEnv` to charge only for tilt steps. Does the Track RX learn to
   correct with pan instead?

## Check your understanding

<details>
<summary>1. Why does <code>encoder_noisy</code> draw its noise from the
environment's generator instead of calling <code>np.random.normal</code>?</summary>

So a seed still reproduces every run. The environment's generator is reset
from the seed at the start of training; NumPy's global generator isn't, so
noise drawn from it would differ every run.
</details>

<details>
<summary>2. Why is <code>encoder_noisy</code> in <code>BLIND_SENSING</code>?</summary>

Blind modes get the blind reward, which scores only changes in received
power. The pointing-error reward uses the true angle to the TX, which a blind
RX isn't supposed to know.
</details>

<details>
<summary>3. The movement cost worked in Track. Why not make it part of the
default reward?</summary>

In Search it stops the RX from moving at all. A reward term has to be checked
in every scenario, and should be an opt-in setting if it only helps some.
</details>

## Troubleshooting

- **`ValueError: unknown sensing mode 'encoder_noisy'`.** The name isn't in
  `SENSING_MODES`, or you're running a different copy of the code: check
  you're on the `encoder-noisy` branch.
- **`AttributeError: 'NoneType' object has no attribute 'normal'`.** One of
  the two `self.rx_ctl.rng = self.rng` lines is missing.
- **The new option isn't in the GUI.** Restart the GUI after editing.
- **A diff won't apply.** You can save a diff block as a file and run
  `git apply` on it from the repository root, but it only applies to an
  unchanged copy. If your copy has other changes, make the edits by hand.

## Next

That's the end of the series. For the details behind this part, see
[the reward](../../src/README.md#reward),
[sensing modes](../../src/README.md#sensing-modes-privileged-vs-blind) and
[the tests README](../../src/rl_antenna_sim/tests/README.md).
