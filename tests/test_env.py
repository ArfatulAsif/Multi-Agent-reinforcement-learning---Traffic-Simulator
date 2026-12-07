"""Environment checks (stages 1 and 2).

Run:  .venv/bin/python -m pytest -q tests     or     .venv/bin/python tests/test_env.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import BaselineDriver, RandomDriver  # noqa: E402
from env.config import load_config  # noqa: E402
from env.junction_env import REWARD_COMPONENTS, JunctionEnv, JunctionSim  # noqa: E402
from env.physics import any_overlap  # noqa: E402


def _overlapping(sim):
    S = sim.order
    tt = sim.tt
    return any_overlap(sim.x[S], sim.y[S], sim.h[S], tt.length[sim.vtype[S]], tt.width[sim.vtype[S]])


def test_no_pass_through_and_collisions_handled(steps=3000):
    """Random actions with up to 30 vehicles: collisions happen, are counted, stop
    both vehicles, and no two vehicles ever overlap."""
    cfg = load_config()
    cfg["env"].update(spawn_mode="fill", max_active=30)
    sim = JunctionSim(cfg, seed=7)
    drv = RandomDriver(seed=7)
    n_new_total = 0
    for _ in range(steps):
        S = sim.order.copy()
        res = sim.step(drv.act(sim))
        n_new_total += int(res.new_contacts.sum())
        assert not _overlapping(sim), "two vehicles overlap"
        # every vehicle that started a collision this step is stopped
        hit = res.new_contacts > 0
        alive = sim.active[S]
        assert np.all(sim.v[S[hit & alive]] == 0.0)
        sim.drain_trips()
        if sim.done:
            sim.reset()
    assert n_new_total > 0, "random driving should produce collisions"


def test_baseline_30_vehicles(steps=4000):
    """30 vehicles driven by the baseline move through the junction without overlaps."""
    cfg = load_config()
    cfg["env"].update(spawn_mode="fill", max_active=30)
    sim = JunctionSim(cfg, seed=3)
    drv = BaselineDriver()
    trips, max_active = [], 0
    for _ in range(steps):
        sim.step(drv.act(sim))
        assert not _overlapping(sim)
        max_active = max(max_active, len(sim.order))
        trips += sim.drain_trips()
    assert max_active == 30
    assert len(trips) > 100
    assert np.mean([t["success"] for t in trips]) > 0.5


def test_unique_ids_never_reused():
    cfg = load_config()
    env = JunctionEnv(cfg, seed=1)
    seen = set()
    for _ in range(2):
        obs, _ = env.reset()
        dead = set()
        for _ in range(600):
            acts = {a: env.action_space(a).sample() for a in env.agents}
            obs, rew, term, trunc, info = env.step(acts)
            for a in env.agents:
                assert a not in dead
                seen.add(a)
            dead |= {a for a in term if term[a] or trunc[a]}
    names = [int(a.split("_")[1]) for a in seen]
    assert len(names) == len(set(names))


def test_pettingzoo_parallel_api():
    from pettingzoo.test import parallel_api_test
    cfg = load_config()
    env = JunctionEnv(cfg, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # treat API warnings as failures too
        parallel_api_test(env, num_cycles=1000)


def test_pettingzoo_truncation():
    """With a short episode limit every remaining agent is truncated and agents empties."""
    from pettingzoo.test import parallel_api_test
    cfg = load_config()
    cfg["env"]["episode_steps"] = 150
    env = JunctionEnv(cfg, seed=0)
    parallel_api_test(env, num_cycles=400)
    env.reset()
    for _ in range(150):
        _, _, term, trunc, _ = env.step({a: 4 for a in env.agents})
    assert env.agents == []
    assert all(term[a] or trunc[a] for a in term)


def test_observation_shape_and_range():
    cfg = load_config()
    env = JunctionEnv(cfg, seed=2)
    obs, _ = env.reset()
    for _ in range(200):
        obs, *_ = env.step({a: env.action_space(a).sample() for a in env.agents})
    arr = np.stack(list(obs.values()))
    assert arr.shape[1] == env.sim.obs_dim
    assert np.isfinite(arr).all()
    assert np.abs(arr).max() < 3.0


def test_reward_components_sum():
    cfg = load_config()
    sim = JunctionSim(cfg, seed=5)
    drv = RandomDriver(seed=5)
    for _ in range(300):
        res = sim.step(drv.act(sim))
        assert np.allclose(res.components.sum(axis=1), res.rewards)
    assert len(REWARD_COMPONENTS) == res.components.shape[1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
