##--------------------------------------------------------------------\
#   Reconfigurable Antenna RL Simulator
#   'rl/q_agent.py'
#   Tabular Q-learning agent over an n-dimensional discrete state,
#   with epsilon-greedy selection, epsilon decay, random tie-breaking,
#   and terminal-aware updates. (Save/load lives in rl/trainer.py.)
#
#   Author(s): Lauren Linkous (LINKOUSLC@vcu.edu)
##--------------------------------------------------------------------\

import numpy as np


class QAgent:
    def __init__(self, state_shape, n_actions,
                 alpha=0.3, gamma=0.9, epsilon=0.3,
                 epsilon_min=0.02, epsilon_decay=0.995, seed=None):
        self.state_shape = tuple(state_shape)
        self.n_actions = int(n_actions)
        self.Q = np.zeros(self.state_shape + (self.n_actions,))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

    def choose(self, state, greedy=False):
        """Epsilon-greedy action selection."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q = self.Q[state]
        # random tie-break so the agent doesn't get stuck on action 0
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def update(self, state, action, reward, next_state, done=False):
        """Standard Q-learning update:
        Q[s,a] += alpha * (r + gamma * max_a' Q[s',a'] - Q[s,a])

        On a terminal transition (done=True) there is no future value,
        so the target is just r. Bootstrapping from s' there would leak
        value from whatever that bin learned on non-terminal visits.
        """
        future = 0.0 if done else self.gamma * np.max(self.Q[next_state])
        td_target = reward + future
        idx = tuple(state) + (action,)
        self.Q[idx] += self.alpha * (td_target - self.Q[idx])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset(self):
        self.Q[:] = 0.0
