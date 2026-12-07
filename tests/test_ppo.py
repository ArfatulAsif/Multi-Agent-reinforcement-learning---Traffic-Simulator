"""PPO bookkeeping checks for a variable number of agents.

Verifies on real multi-agent rollouts that trajectories are never mixed between
agent ids, that terminal vs truncated vs still-alive transitions are handled
correctly, and that the vectorised GAE matches a straightforward per-trajectory
implementation.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.ppo import PPOTrainer  # noqa: E402
from env.config import load_config  # noqa: E402


def make_trainer(stage="C", episode_steps=200, mode="shared", mappo=False):
    cfg = load_config()
    cfg["curriculum"]["stages"] = [s for s in cfg["curriculum"]["stages"] if s["name"] == stage]
    cfg["env"]["episode_steps"] = episode_steps        # force truncations inside a rollout
    cfg["env"]["timeout_s"] = 8.0                      # ...and terminations (timeouts)
    cfg["ppo"].update(n_envs=3, num_workers=0, rollout_steps=128)
    cfg["policy"].update(mode=mode, mappo=mappo)
    return PPOTrainer(cfg, log=False)


def naive_gae(b, gamma, lam):
    """Reference GAE: rebuild each trajectory by following `next`, then loop backwards."""
    N = len(b["values"])
    has_prev = np.zeros(N, dtype=bool)
    has_prev[b["next"][b["next"] >= 0]] = True
    adv = np.zeros(N)
    for start in np.nonzero(~has_prev)[0]:
        traj = [start]
        while b["next"][traj[-1]] >= 0:
            traj.append(b["next"][traj[-1]])
        last = traj[-1]
        nv = 0.0 if b["terminal"][last] else b["boot"][last]
        g = 0.0
        for k in reversed(traj):
            nonterm = 1.0 - b["terminal"][k]
            delta = b["rewards"][k] + gamma * nv * nonterm - b["values"][k]
            g = delta + gamma * lam * nonterm * g
            adv[k] = g
            nv = b["values"][k]
    return adv


def check_batch(tr, b, info):
    N = len(b["actions"])
    step_of = np.zeros(N, dtype=int)
    for t, (s, e) in enumerate(b["step_ranges"]):
        step_of[s:e] = t
    nx = b["next"]
    linked = nx >= 0
    # 1) links connect the same agent in the same env on consecutive steps
    assert np.all(b["uid"][nx[linked]] == b["uid"][linked])
    assert np.all(b["env"][nx[linked]] == b["env"][linked])
    assert np.all(step_of[nx[linked]] == step_of[linked] + 1)
    # each transition has at most one predecessor
    assert len(np.unique(nx[linked])) == linked.sum()
    # 2) every trajectory end is exactly one of: terminal, truncated, alive at rollout end
    ends = ~linked
    term = b["terminal"] > 0
    trunc = b["truncated"]
    alive_end = ends & ~term & ~trunc
    assert not np.any(term & linked) and not np.any(trunc & linked)
    assert not np.any(term & trunc)
    assert np.all(step_of[alive_end] == len(b["step_ranges"]) - 1), "alive trajectory ended early"
    # terminal transitions: no bootstrap value; every completed trip is one terminal transition
    assert np.all(b["boot"][term] == 0.0)
    assert term.sum() == len(info["trips"])
    # 3) (env, uid) keys are unique per step (no two agents share an id)
    keys = b["env"] * 10**9 + b["uid"]
    for s, e in b["step_ranges"]:
        assert len(np.unique(keys[s:e])) == e - s
    # 4) vectorised GAE == reference
    tr.compute_gae(b)
    ref = naive_gae(b, tr.p["gamma"], tr.p["gae_lambda"])
    assert np.allclose(b["advantages"], ref, atol=1e-4)
    return term.sum(), trunc.sum(), alive_end.sum()


def test_bookkeeping_shared():
    tr = make_trainer()
    tot = np.zeros(3, dtype=int)
    for _ in range(3):
        b, info = tr.collect()
        tot += check_batch(tr, b, info)
        tr.compute_gae(b)
        tr.ppo_update(b)
    tr.close()
    n_term, n_trunc, n_alive = tot
    assert n_term > 0 and n_trunc > 0 and n_alive > 0, tot


def test_bookkeeping_per_type_mappo():
    tr = make_trainer(stage="B", mode="per_type", mappo=True)
    b, info = tr.collect()
    check_batch(tr, b, info)
    tr.ppo_update(b)
    tr.close()


def test_bookkeeping_shared_heads():
    tr = make_trainer(stage="D", mode="shared_heads")
    b, info = tr.collect()
    check_batch(tr, b, info)
    tr.ppo_update(b)
    tr.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
