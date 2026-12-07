"""Actor-critic networks for the junction agents.

Three policy modes (config `policy.mode`):
  * shared        - one actor MLP and one critic MLP for every vehicle (IPPO with
                    parameter sharing). The vehicle type is in the observation.
  * per_type      - six independent actor-critic pairs, one per vehicle type.
  * shared_heads  - shared hidden layers (actor body, critic body) with a separate
                    final action layer and value layer per vehicle type.
Optional MAPPO: the critic also receives a global state summary of the junction.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from env.vehicles import N_TYPES

N_ACTIONS = 9
POLICY_MODES = ("shared", "per_type", "shared_heads")


def _init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp_body(in_dim: int, hidden) -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [_init(nn.Linear(d, h), np.sqrt(2)), nn.Tanh()]
        d = h
    return nn.Sequential(*layers)


def mlp(in_dim: int, hidden, out_dim: int, out_gain: float) -> nn.Sequential:
    body = mlp_body(in_dim, hidden)
    return nn.Sequential(*body, _init(nn.Linear(hidden[-1], out_dim), out_gain))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden=(128, 128), mode: str = "shared", gstate_dim: int = 0,
                 n_actions: int = N_ACTIONS, n_types: int = N_TYPES):
        super().__init__()
        assert mode in POLICY_MODES, mode
        self.mode = mode
        self.obs_dim = obs_dim
        self.gstate_dim = gstate_dim          # > 0 means MAPPO critic
        self.n_actions = n_actions
        self.n_types = n_types
        hidden = list(hidden)
        c_in = obs_dim + gstate_dim
        if mode == "shared":
            self.actor = mlp(obs_dim, hidden, n_actions, 0.01)
            self.critic = mlp(c_in, hidden, 1, 1.0)
        elif mode == "per_type":
            self.actors = nn.ModuleList([mlp(obs_dim, hidden, n_actions, 0.01) for _ in range(n_types)])
            self.critics = nn.ModuleList([mlp(c_in, hidden, 1, 1.0) for _ in range(n_types)])
        else:  # shared_heads
            self.actor_body = mlp_body(obs_dim, hidden)
            self.actor_heads = _init(nn.Linear(hidden[-1], n_actions * n_types), 0.01)
            self.critic_body = mlp_body(c_in, hidden)
            self.critic_heads = _init(nn.Linear(hidden[-1], n_types), 1.0)

    # ------------------------------------------------------------------
    def _per_type(self, nets, x, types, out_dim):
        out = x.new_zeros((x.shape[0], out_dim))
        for t in range(self.n_types):
            m = types == t
            if m.any():
                out[m] = nets[t](x[m])
        return out

    def logits(self, obs: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        if self.mode == "shared":
            return self.actor(obs)
        if self.mode == "per_type":
            return self._per_type(self.actors, obs, types, self.n_actions)
        h = self.actor_body(obs)
        all_heads = self.actor_heads(h).view(-1, self.n_types, self.n_actions)
        return all_heads[torch.arange(obs.shape[0]), types]

    def value(self, obs: torch.Tensor, types: torch.Tensor, gstate: torch.Tensor | None = None) -> torch.Tensor:
        x = obs if not self.gstate_dim else torch.cat([obs, gstate], dim=1)
        if self.mode == "shared":
            return self.critic(x).squeeze(-1)
        if self.mode == "per_type":
            return self._per_type(self.critics, x, types, 1).squeeze(-1)
        h = self.critic_body(x)
        return self.critic_heads(h)[torch.arange(x.shape[0]), types]

    def forward(self, obs, types, gstate=None):
        return self.logits(obs, types), self.value(obs, types, gstate)

    def actor_parameters(self):
        if self.mode == "shared":
            return list(self.actor.parameters())
        if self.mode == "per_type":
            return list(self.actors.parameters())
        return list(self.actor_body.parameters()) + list(self.actor_heads.parameters())

    def critic_parameters(self):
        if self.mode == "shared":
            return list(self.critic.parameters())
        if self.mode == "per_type":
            return list(self.critics.parameters())
        return list(self.critic_body.parameters()) + list(self.critic_heads.parameters())

    @torch.no_grad()
    def act(self, obs, types, gstate=None, greedy=False):
        logits, value = self.forward(obs, types, gstate)
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if greedy else dist.sample()
        return action, dist.log_prob(action), value


class RunningMeanStd:
    """Running mean / variance (Chan et al. parallel algorithm)."""

    def __init__(self, shape=(), eps=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray):
        if len(x) == 0:
            return
        b_mean, b_var, b_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self):
        return np.sqrt(self.var + 1e-8)

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -clip, clip).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean.tolist() if np.ndim(self.mean) else float(self.mean),
                "var": self.var.tolist() if np.ndim(self.var) else float(self.var),
                "count": float(self.count)}

    def load_state_dict(self, d):
        self.mean = np.array(d["mean"], dtype=np.float64)
        self.var = np.array(d["var"], dtype=np.float64)
        self.count = float(d["count"])


def build_model(policy_cfg: dict, obs_dim: int, gstate_dim: int) -> ActorCritic:
    return ActorCritic(obs_dim, hidden=policy_cfg.get("hidden", [128, 128]),
                       mode=policy_cfg.get("mode", "shared"),
                       gstate_dim=gstate_dim if policy_cfg.get("mappo", False) else 0)


class PolicyRunner:
    """Inference-only wrapper (viewer, evaluation): normalises observations with the
    snapshot's statistics and returns numpy actions."""

    def __init__(self, snapshot: dict):
        self.model = build_model(snapshot["policy_cfg"], snapshot["obs_dim"], snapshot["gstate_dim"])
        self.model.load_state_dict({k: torch.as_tensor(v) for k, v in snapshot["state_dict"].items()})
        self.model.eval()
        self.obs_rms = RunningMeanStd((snapshot["obs_dim"],))
        self.obs_rms.load_state_dict(snapshot["obs_rms"])
        self.obs_clip = float(snapshot.get("obs_clip", 10.0))
        self.version = int(snapshot.get("version", 0))
        self.stage = snapshot.get("stage")

    def act(self, obs: np.ndarray, types: np.ndarray, gstate: np.ndarray | None = None,
            greedy: bool = False) -> np.ndarray:
        if len(obs) == 0:
            return np.zeros(0, dtype=int)
        o = torch.as_tensor(self.obs_rms.normalize(obs, self.obs_clip))
        t = torch.as_tensor(np.asarray(types), dtype=torch.long)
        g = None
        if self.model.gstate_dim:
            g = torch.as_tensor(np.repeat(np.asarray(gstate, dtype=np.float32)[None, :], len(obs), axis=0))
        a, _, _ = self.model.act(o, t, g, greedy=greedy)
        return a.numpy()


def snapshot_from_checkpoint(ck: dict) -> dict:
    """Turn a trainer checkpoint (agents.ppo.PPOTrainer.save_checkpoint) into a snapshot."""
    return {"policy_cfg": ck["policy_cfg"], "obs_dim": ck["obs_dim"], "gstate_dim": ck["gstate_dim"],
            "state_dict": {k: v.cpu().numpy() for k, v in ck["model"].items()},
            "obs_rms": ck["obs_rms"], "version": ck.get("version", 0), "stage": ck.get("stage"),
            "obs_clip": ck["config"]["ppo"].get("obs_clip", 10.0)}


def load_runner(path) -> tuple[PolicyRunner, dict]:
    """PolicyRunner + raw checkpoint dict from a checkpoint file."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return PolicyRunner(snapshot_from_checkpoint(ck)), ck


def make_snapshot(model: ActorCritic, obs_rms: RunningMeanStd, policy_cfg: dict, obs_dim: int,
                  gstate_dim: int, version: int, stage=None, obs_clip=10.0) -> dict:
    """Plain-python/numpy snapshot that can cross process boundaries cheaply."""
    return {"policy_cfg": dict(policy_cfg), "obs_dim": obs_dim, "gstate_dim": gstate_dim,
            "state_dict": {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
            "obs_rms": obs_rms.state_dict(), "version": version, "stage": stage, "obs_clip": obs_clip}
