import numpy as np
import torch


class RolloutBuffer:
    """Consecutive transitions from the current policy; emptied after every update."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.transitions = []

    def push(self, state, action, reward, next_state, terminated, truncated):
        self.transitions.append((state, action, reward, next_state, terminated, truncated))

    def get(self, device):
        states, actions, rewards, next_states, terminated, truncated = zip(*self.transitions)

        def floats(x):
            return torch.as_tensor(np.array(x), dtype=torch.float32, device=device)

        return (
            floats(states),
            torch.as_tensor(np.array(actions), dtype=torch.int64, device=device),
            floats(rewards),
            floats(next_states),
            floats(terminated),
            floats(truncated),
        )

    def __len__(self):
        return len(self.transitions)


def compute_gae(rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
    """Generalized Advantage Estimation. Returns (advantages, value targets).

    A termination has no future, so V(s') is dropped. A time-limit truncation does have
    one, so V(s') is kept. Both stop the advantage leaking into the next episode.
    """
    deltas = rewards + gamma * next_values * (1 - terminated) - values
    continues = 1 - torch.maximum(terminated, truncated)
    advantages = torch.zeros_like(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = deltas[t] + gamma * gae_lambda * continues[t] * running
        advantages[t] = running
    return advantages, advantages + values
