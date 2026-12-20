import torch

from src.agents.a2c import A2CAgent


class PPOAgent(A2CAgent):
    """PPO-Clip: A2C with longer rollouts, each reused for several epochs of minibatches.

    Clipping the probability ratio keeps the new policy close to the one that collected
    the data, which is what makes reusing that data safe.
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        gamma=0.99,
        lr=1e-3,
        n_steps=1024,
        epochs=10,           # passes over each rollout
        batch_size=64,       # minibatch size
        clip_eps=0.2,        # allowed change of the probability ratio
        target_kl=0.02,      # stop the epochs early past this KL (None = never)
        **kwargs,            # remaining A2CAgent options
    ):
        super().__init__(state_dim, action_dim, gamma=gamma, lr=lr, n_steps=n_steps, **kwargs)
        self.epochs = epochs
        self.batch_size = batch_size
        self.clip_eps = clip_eps
        self.target_kl = target_kl

    def _update(self, states, actions, advantages, returns):
        # The policy has not changed since the rollout, so these are the log-probs
        # the actions were sampled with.
        with torch.no_grad():
            old_log_probs = self.net.policy(states).log_prob(actions)

        history = []
        for _ in range(self.epochs):
            epoch_kls = []
            for idx in torch.randperm(len(states), device=self.device).split(self.batch_size):
                dist = self.net.policy(states[idx])
                log_ratio = dist.log_prob(actions[idx]) - old_log_probs[idx]
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
                adv = advantages[idx]
                policy_loss = -torch.min(ratio * adv, clipped * adv).mean()

                metrics = self._step(policy_loss, states[idx], returns[idx],
                                     dist.entropy().mean())
                with torch.no_grad():
                    metrics["approx_kl"] = ((ratio - 1) - log_ratio).mean().item()
                    metrics["clip_fraction"] = \
                        ((ratio - 1).abs() > self.clip_eps).float().mean().item()
                epoch_kls.append(metrics["approx_kl"])
                history.append(metrics)
            if self.target_kl and sum(epoch_kls) / len(epoch_kls) > self.target_kl:
                break
        return {k: sum(m[k] for m in history) / len(history) for k in history[0]}
