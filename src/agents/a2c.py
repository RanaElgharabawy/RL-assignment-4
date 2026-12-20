import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.agents.base import BaseAgent
from src.model import ActorCritic
from src.rollout_buffer import RolloutBuffer, compute_gae


class A2CAgent(BaseAgent):
    """Advantage Actor-Critic: one gradient step on each short on-policy rollout."""

    def __init__(
        self,
        state_dim,
        action_dim,
        gamma=0.99,          # discount factor
        lr=1e-3,             # learning rate (actor and critic)
        n_steps=32,          # rollout length between updates
        gae_lambda=0.95,     # bias/variance trade-off of the advantage
        entropy_coef=0.01,   # exploration bonus
        value_coef=0.5,      # weight of the critic loss
        max_grad_norm=0.5,
        hidden=128,
        device=None,
    ):
        super().__init__(state_dim, action_dim, gamma, lr, hidden, device)
        self.n_steps = n_steps
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        self.net = ActorCritic(state_dim, action_dim, hidden).to(self.device)
        self.nets = {"actor_critic": self.net}
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.buffer = RolloutBuffer()

    def policy(self, states):
        return self.net.policy(states)

    def store(self, state, action, reward, next_state, terminated, truncated):
        self.buffer.push(state, action, reward, next_state, terminated, truncated)

    def learn(self):
        """Updates once n_steps transitions are collected; otherwise returns None."""
        if len(self.buffer) < self.n_steps:
            return None
        states, actions, rewards, next_states, terminated, truncated = \
            self.buffer.get(self.device)
        self.buffer.clear()

        with torch.no_grad():
            advantages, returns = compute_gae(
                rewards, self.net.value(states), self.net.value(next_states),
                terminated, truncated, self.gamma, self.gae_lambda)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return self._update(states, actions, advantages, returns)

    def _update(self, states, actions, advantages, returns):
        dist = self.net.policy(states)
        policy_loss = -(dist.log_prob(actions) * advantages).mean()
        return self._step(policy_loss, states, returns, dist.entropy().mean())

    def _step(self, policy_loss, states, returns, entropy):
        """One optimizer step on policy loss + critic loss - entropy bonus."""
        value_loss = F.mse_loss(self.net.value(states), returns)
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
        }
