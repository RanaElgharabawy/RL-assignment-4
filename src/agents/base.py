import os
import time

import torch


class BaseAgent:
    """Interface shared by A2C, PPO and SAC, so one training loop can run all three:

        action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        agent.store(state, action, reward, next_state, terminated, truncated)
        metrics = agent.learn()     # dict of losses, or None if no update was due

    Subclasses keep their networks in self.nets, a dict of name -> nn.Module.
    """

    def __init__(self, state_dim, action_dim, gamma, lr, hidden, device):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.lr = lr
        self.hidden = hidden
        self.nets = {}

    def policy(self, states):
        """Returns the Categorical action distribution for a batch of states."""
        raise NotImplementedError

    def store(self, state, action, reward, next_state, terminated, truncated):
        raise NotImplementedError

    def learn(self):
        raise NotImplementedError

    @torch.no_grad()
    def select_action(self, state, greedy=False):
        """Samples from the policy, or takes its most likely action if greedy (testing)."""
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.policy(s)
        action = dist.probs.argmax(dim=1) if greedy else dist.sample()
        return action.item()

    def save(self, path):
        """Saves network weights and sizes (for testing, not for resuming training).

        Writes a temporary file and then swaps it in. On Windows an antivirus scan or the
        search indexer can briefly hold the old file open, so the swap is retried.
        """
        tmp = f"{path}.tmp"
        torch.save({
            "state_dim": int(self.state_dim),
            "action_dim": int(self.action_dim),
            "hidden": self.hidden,
            "nets": {name: net.state_dict() for name, net in self.nets.items()},
        }, tmp)
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.25 * (attempt + 1))
        os.replace(tmp, path)   # last try: let the error surface

    @classmethod
    def from_checkpoint(cls, path, **kwargs):
        """Rebuilds an agent with the saved network sizes and loads its weights."""
        ckpt = torch.load(path, map_location="cpu")
        agent = cls(ckpt["state_dim"], ckpt["action_dim"], hidden=ckpt["hidden"], **kwargs)
        for name, net in agent.nets.items():
            net.load_state_dict(ckpt["nets"][name])
        return agent
