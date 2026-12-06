# Simulator tutorials

A short, hands-on series for learning the Reconfigurable Antenna RL Simulator.
Everything runs in software: no antennas, servos or radios are needed.

Each part has a goal, numbered steps, what to look for while it runs, and a few
questions to check your understanding. Parts build on each other, so work
through them in order the first time.

| Part | Title | You'll learn to | Status |
| ---- | ----- | --------------- | ------ |
| 0 | [Install and tour](00-install-and-tour.md) | install the simulator, run it, and read the window | Ready |
| 1 | [Your first training run](01-first-training-run.md) | train the RX to find the TX, replay the policy, export and plot the results | Ready |
| 2 | [Going blind](02-going-blind.md) | train from received power alone, map what the RX learned, and see where it breaks | Ready |
| 3 | [Tracking a moving transmitter](03-tracking.md) | keep a link while the TX drifts, and see what each sensing mode needs to follow it | Ready |
| 4 | [The link budget](04-link-budget.md) | work the margin out by hand, and see what distance, power, frequency, sensitivity and beamwidth do to it | Ready |
| 5 | [Real antenna patterns](05-real-antenna-patterns.md) | load a CSV pattern, see where the link closes, and why a real beam can trap the learning RX | Ready |
| 6 | [Experiments you can reproduce](06-reproducible-experiments.md) | repeat a run exactly, save and reload a Q-table, and run a small sweep with enough seeds to trust it | Ready |
| 7 | [Extending the simulator](07-extending-the-simulator.md) | find your way around the code, try a reward term from a script, and add and test a new sensing mode (for developers) | Ready |

## Before you start

- You need Python 3.10 or newer and about 10 minutes for Part 0.
- Commands assume you are in `src/rl_antenna_sim/` unless a step says otherwise.
- Run times quoted in the tutorials were measured on a typical laptop-class
  machine; yours may be faster or slower.
- Numbers such as "about 25 steps" come from runs of the simulator itself (5
  random seeds unless stated). Your runs use a random seed, so expect similar,
  not identical, values.

For the reference documentation behind the tutorials, see the
[root README](../../README.md) (GUI reference) and
[`src/README.md`](../../src/README.md) (RL method, calculations, architecture).

## About the images

- Images showing the 3D scene, polar plots and data plots are drawn by the
  simulator itself. Regenerate them after changing the GUI or the defaults:

  ```bash
  python docs/tutorials/images/make_images.py     # from the repository root
  ```

  The script follows the tutorial steps with a fixed seed and prints the
  numbers the text quotes, so you can check the text still matches.
- Screenshots of the full window (`*-gui-*.png`) were taken from the running
  app at its desktop window size (1372 × 760, drawn at 2×), following each
  part's steps with **seed** set to 1, so the numbers in them match the text.
  Retake them the same way after a GUI change.
