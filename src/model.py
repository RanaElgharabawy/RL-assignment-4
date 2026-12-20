import torch.nn as nn
from torch.distributions import Categorical


def mlp(in_dim, out_dim, hidden, activation):
    """Two hidden layers, the same shape for every network in the project."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        activation(),
        nn.Linear(hidden, hidden),
        activation(),
        nn.Linear(hidden, out_dim),
    )


def orthogonal_init(net, out_gain):
    """Orthogonal weights and zero biases, with a separate gain for the output layer."""
    layers = [m for m in net if isinstance(m, nn.Linear)]
    for layer in layers:
        gain = out_gain if layer is layers[-1] else nn.init.calculate_gain("tanh")
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)


class QNetwork(nn.Module):
    """Maps a state vector to one Q-value per action (SAC critics)."""

    def __init__(self, state_dim, action_dim, hidden=128):
        super().__init__()
        self.net = mlp(state_dim, action_dim, hidden, nn.ReLU)

    def forward(self, x):
        return self.net(x)


class PolicyNetwork(nn.Module):
    """Maps a state vector to a categorical distribution over actions (SAC actor)."""

    def __init__(self, state_dim, action_dim, hidden=128):
        super().__init__()
        self.net = mlp(state_dim, action_dim, hidden, nn.ReLU)

    def forward(self, x):
        return Categorical(logits=self.net(x))


class ActorCritic(nn.Module):
    """Separate policy pi(a|s) and state-value V(s) networks (A2C and PPO)."""

    def __init__(self, state_dim, action_dim, hidden=128):
        super().__init__()
        self.actor = mlp(state_dim, action_dim, hidden, nn.Tanh)
        self.critic = mlp(state_dim, 1, hidden, nn.Tanh)
        # A tiny output gain makes the initial policy almost uniform, so it explores.
        orthogonal_init(self.actor, out_gain=0.01)
        orthogonal_init(self.critic, out_gain=1.0)

    def policy(self, x):
        return Categorical(logits=self.actor(x))

    def value(self, x):
        return self.critic(x).squeeze(-1)
