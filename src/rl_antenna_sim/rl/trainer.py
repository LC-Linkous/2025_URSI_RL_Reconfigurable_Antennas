##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'rl/trainer.py'
#   Episode loop for the single learning node (RX) against the
#   AlignmentEnv. UI-agnostic: progress is reported via callbacks so
#   the same trainer drives both the Flet GUI and headless tests.
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import time
import numpy as np
from rl.q_agent import QAgent


class Trainer:
    def __init__(self, env, alpha=0.3, gamma=0.9, epsilon=0.3,
                 epsilon_decay=0.995, max_steps=200, seed=None):
        self.env = env
        self.max_steps = max_steps
        self.rx_agent = QAgent(env.rx_ctl.state_shape, env.rx_ctl.n_actions,
                               alpha, gamma, epsilon,
                               epsilon_decay=epsilon_decay, seed=seed)
        self.episode = 0
        self.stop_flag = False
        # run history for export. episode_log: one row per episode.
        # step_log: one row per step (heavier; capped to the most recent
        # MAX_STEP_EPISODES episodes so long runs don't grow unbounded).
        self.episode_log = []
        self.step_log = []
        self._step_episode_ids = []  # parallel to episode boundaries
        self.MAX_STEP_EPISODES = 50

    ACTION_NAMES = ["pan-", "pan+", "tilt-", "tilt+", "hold",
                    "move0-", "move0+", "move1-", "move1+",
                    "move2-", "move2+"]

    def _action_name(self, a):
        return self.ACTION_NAMES[a] if a < len(self.ACTION_NAMES) else str(a)

    def clear_history(self):
        self.episode_log = []
        self.step_log = []
        self._step_episode_ids = []

    def matches(self, env):
        """True if the Q-table fits env's current state/action space.

        This changes with step size, movement limits, AND sensing mode,
        so switching any of those triggers a fresh table."""
        return (self.rx_agent.Q.shape ==
                env.rx_ctl.state_shape + (env.rx_ctl.n_actions,))

    def save(self, path):
        np.savez_compressed(path, rx_Q=self.rx_agent.Q, episode=self.episode,
                            rx_eps=self.rx_agent.epsilon)

    def load(self, path):
        data = np.load(path)
        if data["rx_Q"].shape != self.rx_agent.Q.shape:
            raise ValueError(
                f"saved Q shape {data['rx_Q'].shape} doesn't match current "
                f"config {self.rx_agent.Q.shape} (step size, movement "
                "limits, or sensing mode differ)")
        self.rx_agent.Q[:] = data["rx_Q"]
        self.episode = int(data["episode"])
        self.rx_agent.epsilon = float(data["rx_eps"])

    def run(self, n_episodes, greedy=False,
            on_step=None, on_episode=None,
            render_every=0, step_delay=0.0):
        """Train (or, with greedy=True, demo) for n_episodes.

        on_step(episode, step)              every `render_every` steps
        on_episode(episode, steps, success) at episode end
        """
        self.stop_flag = False
        for _ in range(n_episodes):
            if self.stop_flag:
                break
            self.episode += 1
            s = self.env.reset()
            success = False
            steps = 0
            linked_steps = 0
            ep_step_rows = []
            mode = "greedy" if greedy else "train"
            for step in range(self.max_steps):
                if self.stop_flag:
                    break
                a = self.rx_agent.choose(s, greedy=greedy)
                s2, r, done, info = self.env.step(a)
                if not greedy:
                    self.rx_agent.update(s, a, r, s2)
                s = s2
                steps = step + 1
                if info.get("link_up"):
                    linked_steps += 1
                # per-step trajectory record
                ep_step_rows.append({
                    "episode": self.episode,
                    "step": steps,
                    "mode": mode,
                    "action": self._action_name(a),
                    "rx_pan": round(self.env.rx.pan, 2),
                    "rx_tilt": round(self.env.rx.tilt, 2),
                    "rx_error_deg": round(self.env.rx_ctl.error(), 3),
                    "tx_pan": round(self.env.tx.pan, 2),
                    "pr_dbm": round(info.get("power_dbm", float("nan")), 3),
                    "reward": round(r, 4),
                    "link_up": int(bool(info.get("link_up"))),
                    "tx_drifted": int(bool(info.get("drifted"))),
                })
                if on_step and render_every and steps % render_every == 0:
                    on_step(self.episode, steps)
                    if step_delay > 0:
                        time.sleep(step_delay)
                if done and self.env.scenario != "track":
                    success = True
                    break
                # in "track" we keep going so the RX has to hold the link
                # through TX drifts
            if self.env.scenario == "track":
                # success = held the link most of the time despite drift
                success = (linked_steps / max(steps, 1)) >= 0.7
            if not greedy:
                self.rx_agent.decay_epsilon()
            # commit episode + step history
            st = self.env.status()
            self.episode_log.append({
                "episode": self.episode,
                "mode": mode,
                "scenario": self.env.scenario,
                "sensing": self.env.rx_ctl.sensing,
                "steps": steps,
                "success": int(bool(success)),
                "link_uptime": round(linked_steps / max(steps, 1), 3),
                "final_pr_dbm": round(st["pr_dbm"], 3),
                "final_margin_db": round(st["margin_db"], 3),
                "final_rx_error_deg": round(st["rx_error"], 3),
                "epsilon": round(self.rx_agent.epsilon, 4),
            })
            self._append_steps(ep_step_rows)
            if on_episode:
                on_episode(self.episode, steps, success)

    def _append_steps(self, rows):
        """Add a finished episode's step rows, trimming so only the most
        recent MAX_STEP_EPISODES episodes are retained in memory."""
        self.step_log.extend(rows)
        if rows:
            self._step_episode_ids.append(rows[0]["episode"])
        if len(self._step_episode_ids) > self.MAX_STEP_EPISODES:
            cutoff_ep = self._step_episode_ids[-self.MAX_STEP_EPISODES]
            self.step_log = [r for r in self.step_log
                             if r["episode"] >= cutoff_ep]
            self._step_episode_ids = self._step_episode_ids[
                -self.MAX_STEP_EPISODES:]

    def stop(self):
        self.stop_flag = True

    def reset_learning(self):
        self.rx_agent.reset()
        self.episode = 0
        self.clear_history()
