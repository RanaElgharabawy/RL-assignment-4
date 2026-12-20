import math
import random

import torch
import torch.nn.functional as F
import torch.optim as optim

from src.agents.base import BaseAgent
from src.model import PolicyNetwork, QNetwork
from src.replay_memory import ReplayMemory


class SACAgent(BaseAgent):
    """Soft Actor-Critic for discrete actions (Christodoulou, 2019).

    The original SAC needs continuous actions. With a finite action set the critics output
    Q(s, a) for every action, so expectations over the policy are exact sums and no
    reparameterization trick is needed.
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        gamma=0.99,               # discount factor
        lr=1e-3,                  # learning rate (actor and critics)
        memory_size=50000,        # replay memory size
        batch_size=64,
        tau=0.005,                # soft target update rate
        learning_starts=1000,     # random steps before the first update
        train_freq=1,             # environment steps per update
        init_alpha=0.2,           # initial entropy temperature
        alpha_lr=3e-4,            # kept apart from lr so a small lr doesn't freeze alpha
        target_entropy_ratio=0.5, # target entropy as a fraction of the maximum log|A|
        hidden=128,
        device=None,
    ):
        super().__init__(state_dim, action_dim, gamma, lr, hidden, device)
        self.batch_size = batch_size
        self.tau = tau
        self.learning_starts = max(learning_starts, batch_size)
        self.train_freq = train_freq
        self.target_entropy = target_entropy_ratio * math.log(action_dim)
        self.steps = 0

        self.actor = PolicyNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q1 = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q2 = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q1_target = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q2_target = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.nets = {"actor": self.actor, "q1": self.q1, "q2": self.q2,
                     "q1_target": self.q1_target, "q2_target": self.q2_target}

        # Optimizing log(alpha) keeps alpha positive.
        self.log_alpha = torch.tensor(math.log(init_alpha), device=self.device,
                                      requires_grad=True)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(
            [*self.q1.parameters(), *self.q2.parameters()], lr=lr)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)
        self.memory = ReplayMemory(memory_size)

    def policy(self, states):
        return self.actor(states)

    def select_action(self, state, greedy=False):
        if not greedy and self.steps < self.learning_starts:
            return random.randrange(self.action_dim)   # warm-up exploration
        return super().select_action(state, greedy)

    def store(self, state, action, reward, next_state, terminated, truncated):
        # Only a real termination cuts off the future, so truncated is not stored.
        self.memory.push(state, action, reward, next_state, float(terminated))
        self.steps += 1

    def learn(self):
        if self.steps < self.learning_starts or self.steps % self.train_freq:
            return None
        states, actions, rewards, next_states, dones = (
            x.to(self.device) for x in self.memory.sample(self.batch_size))
        alpha = self.log_alpha.exp().detach()

        # Critics: regress both Q networks onto the soft Bellman target
        with torch.no_grad():
            next_dist = self.actor(next_states)
            next_q = torch.min(self.q1_target(next_states), self.q2_target(next_states))
            # Soft value: V(s') = sum_a pi(a|s') * (min Q(s', a) - alpha * log pi(a|s'))
            next_v = (next_dist.probs * (next_q - alpha * next_dist.logits)).sum(
                dim=1, keepdim=True)
            targets = rewards + self.gamma * (1 - dones) * next_v
        critic_loss = (F.mse_loss(self.q1(states).gather(1, actions), targets)
                       + F.mse_loss(self.q2(states).gather(1, actions), targets))
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Actor: maximize expected Q plus entropy (Categorical.logits are log-probs)
        dist = self.actor(states)
        with torch.no_grad():
            q = torch.min(self.q1(states), self.q2(states))
        policy_loss = (dist.probs * (alpha * dist.logits - q)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        self.actor_optimizer.step()

        # Temperature: alpha rises when entropy is below its target and falls when above
        entropy = dist.entropy().mean().detach()
        alpha_loss = self.log_alpha * (entropy - self.target_entropy)
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self._soft_update()
        return {
            "critic_loss": critic_loss.item(),
            "policy_loss": policy_loss.item(),
            "entropy": entropy.item(),
            "alpha": alpha.item(),
        }

    @torch.no_grad()
    def _soft_update(self):
        """target <- tau * online + (1 - tau) * target"""
        for target, online in ((self.q1_target, self.q1), (self.q2_target, self.q2)):
            for tp, p in zip(target.parameters(), online.parameters()):
                tp.lerp_(p, self.tau)
