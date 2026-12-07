"""Headless PPO training from the command line.

Examples
    # Stage 3 check: a single car (curriculum stage A only)
    .venv/bin/python train.py --stages A --max-updates 400 --run-name stageA

    # Full curriculum A -> E
    .venv/bin/python train.py --run-name full

The live server (python -m server.app) runs the same trainer in a background process.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env.config import load_config  # noqa: E402
from agents.ppo import PPOTrainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--stages", default=None, help="restrict the curriculum, e.g. 'A' or 'A,B,C' or 'C-E'")
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument("--total-steps", type=int, default=None, help="override ppo.total_env_steps")
    ap.add_argument("--stop-at-stage", default=None, help="stop as soon as this stage is reached")
    ap.add_argument("--policy-mode", choices=["shared", "per_type", "shared_heads"], default=None)
    ap.add_argument("--mappo", action="store_true")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--init-from", default=None, help="checkpoint to take weights from (fresh counters)")
    ap.add_argument("--print-every", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.stages:
        names = [s["name"] for s in cfg["curriculum"]["stages"]]
        if "-" in args.stages:
            a, b = args.stages.split("-")
            keep = names[names.index(a):names.index(b) + 1]
        else:
            keep = args.stages.split(",")
        cfg["curriculum"]["stages"] = [s for s in cfg["curriculum"]["stages"] if s["name"] in keep]
    if args.total_steps:
        cfg["ppo"]["total_env_steps"] = args.total_steps
    if args.policy_mode:
        cfg["policy"]["mode"] = args.policy_mode
    if args.mappo:
        cfg["policy"]["mappo"] = True
    if args.no_curriculum:
        cfg["curriculum"]["enabled"] = False
    if args.workers is not None:
        cfg["ppo"]["num_workers"] = args.workers
    if args.n_envs is not None:
        cfg["ppo"]["n_envs"] = args.n_envs
    if args.seed is not None:
        cfg["seed"] = args.seed

    tr = PPOTrainer(cfg, run_name=args.run_name)
    if args.resume:
        tr.load_checkpoint(args.resume)
    elif args.init_from:
        tr.load_checkpoint(args.init_from, weights_only=True)
    print(f"run {tr.run_name}: obs_dim={tr.obs_dim} mode={tr.policy_cfg['mode']} mappo={tr.mappo} "
          f"envs={tr.vec.n_envs} workers={tr.vec.num_workers} stage={tr.curriculum.name}")
    print(f"logs: {tr.log_dir}\ncheckpoints: {tr.ckpt_dir}", flush=True)
    t0 = time.time()
    try:
        while tr.env_steps < cfg["ppo"]["total_env_steps"]:
            if args.max_updates and tr.updates >= args.max_updates:
                break
            row = tr.train_update()
            for line in tr.pending_events:
                print("  *", line, flush=True)
            tr.pending_events.clear()
            if tr.updates % args.print_every == 0 or tr.updates == 1:
                f = lambda v, d=2: "  –  " if v is None else f"{v:.{d}f}"  # noqa: E731
                print(f"upd {tr.updates:5d} steps {tr.env_steps:9d} stage {row['stage']} "
                      f"act {row['active_mean']:5.1f} trips {row['trips']:4d} "
                      f"succ {f(row['success_rate'])} (win {row['window_success']:.2f}) "
                      f"to {f(row['timeout_rate'])} col/trip {f(row['collisions_per_trip'], 3)} "
                      f"R {f(row['mean_trip_reward'], 1)} thr {row['throughput']:.1f} "
                      f"ent {row['entropy']:.2f} vl {row['value_loss']:.3f} kl {row['approx_kl']:.4f} "
                      f"ev {row['explained_var']:.2f} fps {row['fps']:.0f} t {time.time() - t0:.0f}s",
                      flush=True)
            if args.stop_at_stage and tr.curriculum.name == args.stop_at_stage:
                print(f"reached stage {args.stop_at_stage}; stopping")
                break
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        path = tr.save_checkpoint(tr.ckpt_dir / "latest.pt")
        print(f"saved {path}")
        tr.close()


if __name__ == "__main__":
    main()
