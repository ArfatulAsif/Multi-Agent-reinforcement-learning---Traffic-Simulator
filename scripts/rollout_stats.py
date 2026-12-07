"""Drive the PettingZoo env with random or baseline actions and print reward components.

    .venv/bin/python scripts/rollout_stats.py --driver random --steps 3000
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import BaselineDriver  # noqa: E402
from env.config import load_config  # noqa: E402
from env.junction_env import REWARD_COMPONENTS, JunctionEnv  # noqa: E402
from env.vehicles import TYPE_NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", choices=["random", "baseline"], default="random")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    env = JunctionEnv(cfg, seed=args.seed)
    obs, _ = env.reset(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    baseline = BaselineDriver()
    per_step = []          # component vectors of every agent-step
    trips = []
    for _ in range(args.steps):
        if args.driver == "random":
            actions = {a: int(rng.integers(9)) for a in env.agents}
        else:
            acts = baseline.act(env.sim)
            uids = env.sim.uid[env.sim.order]
            actions = {env.name(u): int(a) for u, a in zip(uids, acts)}
        obs, rew, term, trunc, info = env.step(actions)
        for a, inf in info.items():
            if "components" in inf:
                per_step.append([inf["components"][c] for c in REWARD_COMPONENTS])
            if "trip" in inf:
                trips.append(inf["trip"])
        if not env.agents:
            obs, _ = env.reset()

    per_step = np.array(per_step)
    print(f"driver={args.driver}  agent-steps={len(per_step)}  obs_dim={env.sim.obs_dim}")
    print(f"\n{'component':12s} {'mean/step':>10s} {'min':>8s} {'max':>8s} {'mean/trip':>10s}")
    trip_comp = {c: np.mean([t['components'][c] for t in trips]) if trips else float('nan')
                 for c in REWARD_COMPONENTS}
    for k, c in enumerate(REWARD_COMPONENTS):
        col = per_step[:, k]
        print(f"{c:12s} {col.mean():10.4f} {col.min():8.3f} {col.max():8.3f} {trip_comp[c]:10.2f}")
    tot = per_step.sum(axis=1)
    print(f"{'TOTAL':12s} {tot.mean():10.4f} {tot.min():8.3f} {tot.max():8.3f}")
    print(f"\ntrips={len(trips)}  success={np.mean([t['success'] for t in trips]):.2f}  "
          f"timeout={np.mean([t['timeout'] for t in trips]):.2f}  "
          f"left-route={np.mean([t['lost'] for t in trips]):.2f}  "
          f"collisions/trip={np.mean([t['collisions'] for t in trips]):.2f}  "
          f"offroad/trip={np.mean([t['offroad'] for t in trips]):.1f}")
    by_type = {n: [t for t in trips if t['type'] == i] for i, n in enumerate(TYPE_NAMES)}
    print("per type mean trip reward:",
          {n: round(np.mean([t['reward'] for t in v]), 1) for n, v in by_type.items() if v})


if __name__ == "__main__":
    main()
