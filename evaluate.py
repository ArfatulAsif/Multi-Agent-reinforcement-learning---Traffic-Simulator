"""Evaluate a trained checkpoint against the rule-based baseline.

Runs N episodes per driver with greedy actions (no exploration) and fixed seeds,
then prints a summary table.

    .venv/bin/python evaluate.py --checkpoint checkpoints/<run>/latest.pt --episodes 5
    .venv/bin/python evaluate.py --checkpoint latest --stage A --episodes 3
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agents.baseline import BaselineDriver, RandomDriver  # noqa: E402
from agents.policy import load_runner  # noqa: E402
from env.config import deep_update, load_config  # noqa: E402
from env.junction_env import REWARD_COMPONENTS, JunctionSim  # noqa: E402
from env.vehicles import TYPE_NAMES  # noqa: E402


def find_latest_checkpoint() -> Path:
    cands = sorted((ROOT / "checkpoints").glob("*/latest.pt"), key=lambda p: p.stat().st_mtime)
    if not cands:
        sys.exit("no checkpoints found under checkpoints/")
    return cands[-1]


def stage_traffic(cfg, stage_name):
    e = cfg["env"]
    traffic = {"max_active": e["max_active"], "spawn_mode": e["spawn_mode"],
               "arrival_rate": e["arrival_rate_per_road"], "mix": None}
    if stage_name:
        st = next(s for s in cfg["curriculum"]["stages"] if s["name"] == stage_name)
        traffic.update({"max_active": st.get("max_active", traffic["max_active"]),
                        "spawn_mode": st.get("spawn_mode", traffic["spawn_mode"]),
                        "arrival_rate": st.get("arrival_rate", traffic["arrival_rate"]),
                        "mix": st.get("mix")})
    return traffic


def run_driver(name, driver, cfg, traffic, episodes, steps, seed, greedy=True):
    trips, active, gridlock = [], [], []
    for ep in range(episodes):
        sim = JunctionSim(cfg, seed=seed + ep)
        sim.set_traffic(**traffic)
        sim.reset(seed=seed + ep)
        for _ in range(steps):
            if name == "rl":
                _, obs, types = sim.observe()
                acts = driver.act(obs, types, sim.global_state(), greedy=greedy)
            else:
                acts = driver.act(sim)
            sim.step(acts)
            trips += sim.drain_trips()
            active.append(len(sim.order))
            gridlock.append(sim.gridlock)
            if sim.done:
                break
    sim_minutes = episodes * steps * sim.dt / 60.0
    return summarize(trips, active, gridlock, sim_minutes)


def summarize(trips, active, gridlock, sim_minutes):
    out = {"trips": len(trips), "active_mean": float(np.mean(active)), "gridlock_frac": float(np.mean(gridlock))}
    if not trips:
        return out
    succ = [t for t in trips if t["success"]]
    out.update({
        "success_rate": np.mean([t["success"] for t in trips]),
        "timeout_rate": np.mean([t["timeout"] for t in trips]),
        "lost_rate": np.mean([t.get("lost", False) for t in trips]),
        "collisions_per_trip": np.mean([t["collisions"] for t in trips]),
        "offroad_per_trip": np.mean([t["offroad"] for t in trips]),
        "travel_time": np.mean([t["travel_time"] for t in succ]) if succ else float("nan"),
        "throughput": len(succ) / sim_minutes,
        "mean_trip_reward": np.mean([t["reward"] for t in trips]),
    })
    for i, n in enumerate(TYPE_NAMES):
        tt = [t["travel_time"] for t in succ if t["type"] == i]
        out[f"travel_{n}"] = np.mean(tt) if tt else float("nan")
        st = [t["success"] for t in trips if t["type"] == i]
        out[f"success_{n}"] = np.mean(st) if st else float("nan")
    comps = np.mean([t["components"] for t in trips], axis=0)
    for c, v in zip(REWARD_COMPONENTS, comps):
        out[f"comp_{c}"] = v
    return out


ROWS = [("trips", "Completed trips", "{:.0f}"), ("success_rate", "Success rate", "{:.3f}"),
        ("timeout_rate", "Timeout rate", "{:.3f}"), ("lost_rate", "Left route (wrong road) rate", "{:.3f}"),
        ("collisions_per_trip", "Collisions / trip", "{:.3f}"),
        ("offroad_per_trip", "Off-road attempts / trip", "{:.2f}"),
        ("travel_time", "Travel time, successful (s)", "{:.1f}"),
        ("throughput", "Throughput (exits / sim min)", "{:.1f}"),
        ("mean_trip_reward", "Mean trip reward", "{:.1f}"), ("active_mean", "Mean active vehicles", "{:.1f}"),
        ("gridlock_frac", "Time in gridlock", "{:.3f}")] + \
       [(f"travel_{n}", f"  travel time: {n}", "{:.1f}") for n in TYPE_NAMES] + \
       [(f"success_{n}", f"  success: {n}", "{:.2f}") for n in TYPE_NAMES]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="latest", help="checkpoint path or 'latest'")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3000, help="steps per episode (0.1 s each)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--stage", default=None, help="use a curriculum stage's traffic (A..E); default: env config")
    ap.add_argument("--arrival-rate", type=float, default=None, help="arrivals per road per second")
    ap.add_argument("--max-active", type=int, default=None)
    ap.add_argument("--sample", action="store_true", help="sample actions instead of greedy")
    ap.add_argument("--random", action="store_true", help="also evaluate random actions")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--csv", default=None, help="write the summary table to this CSV file")
    args = ap.parse_args()

    ck_path = find_latest_checkpoint() if args.checkpoint == "latest" else Path(args.checkpoint)
    runner, ck = load_runner(ck_path)
    # The environment must match the one the policy was trained on (observation layout,
    # rewards); traffic is taken from --stage / CLI overrides.
    cfg = deep_update(load_config(), {k: ck["config"][k] for k in ("env", "vehicles", "observation", "reward")})
    cfg["reward"].update(ck.get("reward_weights", {}))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0)) + 12345
    traffic = stage_traffic(cfg, args.stage)
    if args.arrival_rate is not None:
        traffic.update(arrival_rate=args.arrival_rate, spawn_mode="poisson")
    if args.max_active is not None:
        traffic["max_active"] = args.max_active

    print(f"checkpoint: {ck_path}  (stage {ck.get('stage')}, {ck.get('env_steps', 0):,} env steps, "
          f"mode {ck['policy_cfg'].get('mode')}{' + MAPPO' if ck['policy_cfg'].get('mappo') else ''})")
    print(f"traffic: {traffic}  episodes={args.episodes} x {args.steps * cfg['env']['dt']:.0f}s  seed={seed}  "
          f"{'sampled' if args.sample else 'greedy'} actions\n")

    results = {}
    drivers = [("rl", runner)]
    if not args.no_baseline:
        drivers.append(("baseline", BaselineDriver()))
    if args.random:
        drivers.append(("random", RandomDriver(seed)))
    for name, drv in drivers:
        t0 = time.time()
        results[name] = run_driver(name, drv, cfg, traffic, args.episodes, args.steps, seed, greedy=not args.sample)
        print(f"  {name:8s} done in {time.time() - t0:.0f}s")

    names = list(results)
    print("\n" + f"{'metric':32s}" + "".join(f"{n:>12s}" for n in names))
    print("-" * (32 + 12 * len(names)))
    for key, label, fmt in ROWS:
        vals = [results[n].get(key) for n in names]
        if all(v is None for v in vals):
            continue
        print(f"{label:32s}" + "".join(f"{(fmt.format(v) if v is not None else '–'):>12s}" for v in vals))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["metric"] + names)
            for key, label, _ in ROWS:
                w.writerow([key] + [results[n].get(key) for n in names])
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
