"""PPO with parameter sharing (IPPO, optional MAPPO critic) for a variable number of agents.

Handling agents that appear and disappear
-----------------------------------------
Every transition is stored once in a flat buffer together with `next`, the index of
the same agent's following transition (or -1). Agents are keyed by (env index,
unique vehicle id), and ids are never reused, so trajectories can never mix.
  * exit / timeout          -> terminal: no bootstrapping (next = -1, done = 1)
  * episode time limit      -> truncated: bootstrap from V(final observation)
  * still alive at the end  -> bootstrap from V(current observation)
GAE is computed per trajectory by walking the time steps backwards (vectorised
within each step), then all transitions are pooled into one PPO batch.
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import queue
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from env.config import ROOT, deep_update
from env.junction_env import REWARD_COMPONENTS, JunctionSim
from env.vehicles import TYPE_NAMES
from agents.policy import RunningMeanStd, build_model, make_snapshot


# ======================================================================
# Vectorised environments (optionally stepped in worker processes)
# ======================================================================
def _observe(sim):
    uids, obs, types = sim.observe()
    return uids, obs, types, sim.global_state()


def _step_env(sim, actions):
    res = sim.step(actions)
    out = {"uids": res.uids, "rewards": res.rewards.astype(np.float32),
           "comps": res.components.astype(np.float32), "term": res.terminated,
           "trunc": res.truncated, "trips": sim.drain_trips(),
           "gridlock": bool(sim.gridlock)}
    if sim.done:
        # observation of the truncated agents (for bootstrapping), then auto-reset
        out["boot"] = _observe(sim)
        sim.reset()
    out["next"] = _observe(sim)
    out["n_active"] = len(sim.order)
    return out


def _worker(remote, cfg, seeds):
    torch.set_num_threads(1)
    sims = [JunctionSim(cfg, seed=s) for s in seeds]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send([_step_env(s, a) for s, a in zip(sims, data)])
            elif cmd == "observe":
                remote.send([_observe(s) for s in sims])
            elif cmd == "call":
                name, kwargs = data
                for s in sims:
                    getattr(s, name)(**kwargs)
                remote.send(None)
            elif cmd == "close":
                break
    except (EOFError, KeyboardInterrupt):
        pass


class VecEnv:
    def __init__(self, cfg: dict, n_envs: int, num_workers: int, seed: int):
        self.n_envs = n_envs
        seeds = [seed + 1 + i for i in range(n_envs)]
        self.num_workers = max(0, min(num_workers, n_envs))
        if self.num_workers == 0:
            self.sims = [JunctionSim(cfg, seed=s) for s in seeds]
            return
        ctx = mp.get_context("spawn")
        self.remotes, self.procs, self.chunks = [], [], []
        for chunk in np.array_split(np.arange(n_envs), self.num_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, cfg, [seeds[i] for i in chunk]), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
            self.chunks.append(list(chunk))

    def _gather(self, cmd, per_env_data=None):
        if self.num_workers == 0:
            raise RuntimeError
        for r, chunk in zip(self.remotes, self.chunks):
            r.send((cmd, None if per_env_data is None else [per_env_data[i] for i in chunk]))
        out = []
        for r in self.remotes:
            out.extend(r.recv())
        return out

    def observe(self):
        if self.num_workers == 0:
            return [_observe(s) for s in self.sims]
        return self._gather("observe")

    def step(self, actions):
        if self.num_workers == 0:
            return [_step_env(s, a) for s, a in zip(self.sims, actions)]
        return self._gather("step", actions)

    def call(self, name, **kwargs):
        if self.num_workers == 0:
            for s in self.sims:
                getattr(s, name)(**kwargs)
            return
        for r in self.remotes:
            r.send(("call", (name, kwargs)))
        for r in self.remotes:
            r.recv()

    def close(self):
        if self.num_workers == 0:
            return
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()


# ======================================================================
# Curriculum
# ======================================================================
class Curriculum:
    """Stages A..E. Advance when, over the last `window` completed trips, the success
    rate exceeds the threshold and collisions per trip are below the threshold."""

    def __init__(self, cfg: dict):
        c = cfg["curriculum"]
        self.enabled = bool(c.get("enabled", True))
        self.stages = c["stages"]
        self.window = int(c["window"])
        self.success_thr = float(c["success_threshold"])
        self.collision_thr = float(c["collision_threshold"])
        self.min_updates = int(c.get("min_updates_per_stage", 0))
        self.idx = 0 if self.enabled else len(self.stages) - 1
        self.max_idx = len(self.stages) - 1
        self.trips = deque(maxlen=self.window)
        self.updates_in_stage = 0

    @property
    def stage(self) -> dict:
        return self.stages[self.idx]

    @property
    def name(self) -> str:
        return self.stage["name"]

    def record(self, trips):
        for t in trips:
            self.trips.append((t["success"], t["collisions"]))
        self.updates_in_stage += 1

    def window_stats(self):
        if not self.trips:
            return 0.0, float("inf")
        arr = np.array(self.trips, dtype=float)
        return float(arr[:, 0].mean()), float(arr[:, 1].mean())

    def should_advance(self) -> bool:
        if not self.enabled or self.idx >= self.max_idx or len(self.trips) < self.window:
            return False
        if self.updates_in_stage < self.min_updates:
            return False
        succ, col = self.window_stats()
        return succ > self.success_thr and col < self.collision_thr

    def advance(self):
        self.idx = min(self.idx + 1, self.max_idx)
        self.trips.clear()
        self.updates_in_stage = 0

    def state_dict(self):
        return {"idx": self.idx, "enabled": self.enabled, "trips": list(self.trips),
                "updates_in_stage": self.updates_in_stage}

    def load_state_dict(self, d):
        self.idx = int(d["idx"])
        self.enabled = bool(d.get("enabled", True))
        self.trips = deque([tuple(t) for t in d.get("trips", [])], maxlen=self.window)
        self.updates_in_stage = int(d.get("updates_in_stage", 0))


# ======================================================================
# Trainer
# ======================================================================
class PPOTrainer:
    def __init__(self, cfg: dict, run_name: str | None = None, out_q=None, log=True):
        self.cfg = cfg
        self.out_q = out_q
        p = cfg["ppo"]
        self.p = p
        seed = int(cfg.get("seed", 0))
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(int(cfg["trainer"].get("torch_threads", 2)))

        probe = JunctionSim(cfg, seed=seed)
        self.obs_dim, self.gstate_dim, self.dt = probe.obs_dim, probe.gstate_dim, probe.dt
        self.policy_cfg = dict(cfg["policy"])
        self.mappo = bool(self.policy_cfg.get("mappo", False))
        self.model = build_model(self.policy_cfg, self.obs_dim, self.gstate_dim)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=p["lr"], eps=1e-5)
        self.obs_rms = RunningMeanStd((self.obs_dim,))
        self.ret_rms = RunningMeanStd(())          # value normalisation
        self.obs_clip = float(p.get("obs_clip", 10.0))

        self.reward_weights = dict(probe.rw)
        self.custom_traffic = {}                    # set from the frontend; used at the final stage
        self.curriculum = Curriculum(cfg)
        self.vec = VecEnv(cfg, int(p["n_envs"]), int(p["num_workers"]), seed)
        self.env_steps = 0
        self.agent_steps = 0
        self.updates = 0
        self.version = 0
        self.t_start = time.time()
        self.pending_events = []

        self.run_name = run_name or time.strftime("run_%Y%m%d_%H%M%S") + f"_{self.policy_cfg['mode']}"
        self.log_dir = ROOT / cfg["trainer"]["log_dir"] / self.run_name
        self.ckpt_dir = ROOT / cfg["trainer"]["checkpoint_dir"] / self.run_name
        self.log_enabled = log
        if log:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / "config.json", "w") as f:
                json.dump(cfg, f, indent=2)
        self._csv_header = None
        self.apply_stage()
        self.cur = self.vec.observe()

    # ------------------------------------------------------------------
    # Environment configuration
    # ------------------------------------------------------------------
    def stage_traffic(self) -> dict:
        st = self.curriculum.stage
        e = self.cfg["env"]
        traffic = {"max_active": st.get("max_active", e["max_active"]),
                   "spawn_mode": st.get("spawn_mode", e["spawn_mode"]),
                   "arrival_rate": st.get("arrival_rate", e["arrival_rate_per_road"]),
                   "mix": st.get("mix")}
        if self.curriculum.idx == self.curriculum.max_idx:
            traffic.update({k: v for k, v in self.custom_traffic.items() if v is not None})
        return traffic

    def apply_stage(self):
        self.vec.call("set_traffic", **self.stage_traffic())
        self.vec.call("reset")
        self.cur = self.vec.observe()

    def set_reward_weights(self, rw: dict):
        self.reward_weights.update(rw)
        self.vec.call("set_reward_weights", rw=dict(self.reward_weights))
        self.event(f"reward weights changed: {json.dumps(rw)}")

    def set_custom_traffic(self, traffic: dict):
        self.custom_traffic.update(traffic)
        if self.curriculum.idx == self.curriculum.max_idx:
            t = self.stage_traffic()
            self.vec.call("set_traffic", **t)
        self.event(f"training traffic override: {json.dumps(traffic)}"
                   + ("" if self.curriculum.idx == self.curriculum.max_idx else " (applies at the final stage)"))

    def set_curriculum_enabled(self, enabled: bool):
        c = self.curriculum
        if enabled == c.enabled:
            return
        c.enabled = enabled
        if not enabled and c.idx != c.max_idx:
            c.idx = c.max_idx
            c.trips.clear()
            self.apply_stage()
        self.event(f"curriculum {'enabled' if enabled else 'disabled'} (stage {c.name})")

    def lr_now(self) -> float:
        p = self.p
        frac = min(1.0, self.env_steps / float(p["total_env_steps"]))
        scale = float(self.curriculum.stage.get("lr_scale", 1.0))
        return p["lr"] * scale * (1.0 - (1.0 - p.get("lr_final_frac", 0.0)) * frac)

    def event(self, text: str):
        line = f"[update {self.updates}] {text}"
        self.pending_events.append(line)
        if self.log_enabled:
            with open(self.log_dir / "events.log", "a") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
        if self.out_q is not None:
            self.out_q.put(("event", line))

    # ------------------------------------------------------------------
    # Rollout
    # ------------------------------------------------------------------
    def _values(self, obs_n, types, gstate):
        """Critic values in real (un-normalised) units."""
        with torch.no_grad():
            v = self.model.value(torch.as_tensor(obs_n), torch.as_tensor(types, dtype=torch.long),
                                 torch.as_tensor(gstate) if self.mappo else None).numpy()
        return v * self.ret_rms.std + self.ret_rms.mean

    def collect(self):
        T = int(self.p["rollout_steps"])
        E = self.vec.n_envs
        obs_l, gst_l, typ_l, act_l, logp_l, val_l, rew_l, term_l = ([] for _ in range(8))
        uid_l, env_l, trunc_idx = [], [], []        # bookkeeping (used by tests / debugging)
        nxt, boot = [], []
        step_ranges = []
        last_idx = [dict() for _ in range(E)]      # (env, uid) -> index of its latest transition
        trips, comp_steps, gridlock, n_active = [], [], [], []
        n_total = 0
        model = self.model

        for t in range(T):
            counts = [len(c[0]) for c in self.cur]
            n = sum(counts)
            start = n_total
            if n:
                raw = np.concatenate([c[1] for c in self.cur])
                types = np.concatenate([c[2] for c in self.cur])
                gst = np.concatenate([np.repeat(c[3][None, :], k, axis=0) for c, k in zip(self.cur, counts)])
                self.obs_rms.update(raw)
                obs_n = self.obs_rms.normalize(raw, self.obs_clip)
                with torch.no_grad():
                    a, lp, v = model.act(torch.as_tensor(obs_n), torch.as_tensor(types, dtype=torch.long),
                                         torch.as_tensor(gst) if self.mappo else None)
                a, lp = a.numpy(), lp.numpy()
                v = v.numpy() * self.ret_rms.std + self.ret_rms.mean
                obs_l.append(obs_n); gst_l.append(gst); typ_l.append(types)
                act_l.append(a); logp_l.append(lp); val_l.append(v)
                uid_l.append(np.concatenate([c[0] for c in self.cur]))
                env_l.append(np.repeat(np.arange(E), counts))
                nxt.extend([-1] * n)
                boot.extend([0.0] * n)
                # link each agent's previous transition to this one
                k = start
                for e in range(E):
                    for u in self.cur[e][0]:
                        prev = last_idx[e].get(int(u))
                        if prev is not None:
                            nxt[prev] = k
                        last_idx[e][int(u)] = k
                        k += 1
                n_total += n
            else:
                a = np.zeros(0, dtype=int)
            # step every env with its slice of the actions
            splits = np.split(a, np.cumsum(counts)[:-1]) if n else [np.zeros(0, dtype=int)] * E
            results = self.vec.step(splits)
            rew_step, term_step = [], []
            boot_req = []                              # (buffer index, obs row, gstate) for truncations
            for e, res in enumerate(results):
                rew_step.append(res["rewards"])
                term_step.append(res["term"])
                comp_steps.append(res["comps"])
                trips.extend(res["trips"])
                gridlock.append(res["gridlock"])
                n_active.append(res["n_active"])
                ended = res["term"] | res["trunc"]
                if ended.any():
                    if res["trunc"].any():
                        b_uids, b_obs, _, b_g = res["boot"]
                        row = {int(u): i for i, u in enumerate(b_uids)}
                    for u, tr in zip(res["uids"][ended], res["trunc"][ended]):
                        idx = last_idx[e].pop(int(u))
                        if tr:
                            boot_req.append((idx, b_obs[row[int(u)]], b_g))
                            trunc_idx.append(idx)
                self.cur[e] = res["next"]
            if n:
                rew_l.append(np.concatenate(rew_step))
                term_l.append(np.concatenate(term_step))
            if boot_req:
                self._bootstrap(boot_req, boot, typ_l)
            step_ranges.append((start, n_total))
            self.env_steps += E
            self.agent_steps += n

        # agents still alive: bootstrap from their current observation
        req = []
        for e in range(E):
            if not last_idx[e]:
                continue
            uids, obs, _, g = self.cur[e]
            row = {int(u): i for i, u in enumerate(uids)}
            for u, idx in last_idx[e].items():
                req.append((idx, obs[row[u]], g))
        if req:
            self._bootstrap(req, boot, typ_l)

        batch = {
            "obs": np.concatenate(obs_l), "gstate": np.concatenate(gst_l), "types": np.concatenate(typ_l),
            "actions": np.concatenate(act_l), "logp": np.concatenate(logp_l), "values": np.concatenate(val_l),
            "rewards": np.concatenate(rew_l), "terminal": np.concatenate(term_l).astype(np.float32),
            "next": np.array(nxt, dtype=np.int64), "boot": np.array(boot, dtype=np.float32),
            "step_ranges": step_ranges, "uid": np.concatenate(uid_l), "env": np.concatenate(env_l),
            "truncated": np.isin(np.arange(n_total), trunc_idx),
        }
        info = {"trips": trips, "comps": np.concatenate(comp_steps) if comp_steps else np.zeros((0, len(REWARD_COMPONENTS))),
                "gridlock": float(np.mean(gridlock)) if gridlock else 0.0,
                "n_active": float(np.mean(n_active)) if n_active else 0.0}
        return batch, info

    def _bootstrap(self, req, boot, typ_l):
        idxs = np.array([r[0] for r in req])
        raw = np.stack([r[1] for r in req])
        gst = np.stack([r[2] for r in req]).astype(np.float32)
        all_types = np.concatenate(typ_l)
        vals = self._values(self.obs_rms.normalize(raw, self.obs_clip), all_types[idxs], gst)
        for i, v in zip(idxs, vals):
            boot[i] = float(v)

    def compute_gae(self, b):
        gamma, lam = self.p["gamma"], self.p["gae_lambda"]
        val, rew, term, nxt, boot = b["values"], b["rewards"], b["terminal"], b["next"], b["boot"]
        adv = np.zeros_like(val)
        for s, e in reversed(b["step_ranges"]):
            if e == s:
                continue
            nx = nxt[s:e]
            has = nx >= 0
            nxc = np.where(has, nx, 0)
            next_v = np.where(has, val[nxc], boot[s:e])
            nonterm = 1.0 - term[s:e]
            delta = rew[s:e] + gamma * next_v * nonterm - val[s:e]
            adv[s:e] = delta + gamma * lam * nonterm * np.where(has, adv[nxc], 0.0)
        b["advantages"] = adv
        b["returns"] = adv + val

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------
    def ppo_update(self, b):
        p = self.p
        lr = self.lr_now()
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.ret_rms.update(b["returns"])
        N = len(b["actions"])
        obs = torch.as_tensor(b["obs"])
        gst = torch.as_tensor(b["gstate"]) if self.mappo else None
        types = torch.as_tensor(b["types"], dtype=torch.long)
        acts = torch.as_tensor(b["actions"], dtype=torch.long)
        old_logp = torch.as_tensor(b["logp"])
        adv_all = torch.as_tensor(b["advantages"], dtype=torch.float32)
        ret_n = torch.as_tensor((b["returns"] - self.ret_rms.mean) / self.ret_rms.std, dtype=torch.float32)
        # Minibatch size from config, but small batches still get several gradient steps.
        mb = max(64, min(int(p["minibatch"]), N // int(p.get("min_minibatches", 1))))
        actor_params = self.model.actor_parameters()
        critic_params = self.model.critic_parameters()
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
        for _ in range(int(p["epochs"])):
            perm = torch.randperm(N)
            for i in range(0, N, mb):
                j = perm[i:i + mb]
                if len(j) < 8:
                    continue
                logits, v = self.model(obs[j], types[j], gst[j] if gst is not None else None)
                dist = Categorical(logits=logits)
                logp = dist.log_prob(acts[j])
                ent = dist.entropy().mean()
                ratio = torch.exp(logp - old_logp[j])
                adv = adv_all[j]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - p["clip"], 1 + p["clip"]) * adv).mean()
                vl = 0.5 * ((v - ret_n[j]) ** 2).mean()
                loss = pg + p["vf_coef"] * vl - p["ent_coef"] * ent
                self.opt.zero_grad()
                loss.backward()
                # Clip actor and critic separately so large value gradients cannot
                # shrink the policy gradient.
                torch.nn.utils.clip_grad_norm_(actor_params, p["max_grad_norm"])
                torch.nn.utils.clip_grad_norm_(critic_params, p["max_grad_norm"])
                self.opt.step()
                with torch.no_grad():
                    lr_ = logp - old_logp[j]
                    stats["approx_kl"].append(((torch.exp(lr_) - 1) - lr_).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > p["clip"]).float().mean().item())
                stats["policy_loss"].append(pg.item())
                stats["value_loss"].append(vl.item())
                stats["entropy"].append(ent.item())
        out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
        var_y = np.var(b["returns"])
        out["explained_var"] = float(1 - np.var(b["returns"] - b["values"]) / var_y) if var_y > 1e-8 else float("nan")
        out["lr"] = lr
        return out

    # ------------------------------------------------------------------
    # One full iteration
    # ------------------------------------------------------------------
    def train_update(self) -> dict:
        t0 = time.time()
        steps0 = self.env_steps
        batch, info = self.collect()
        self.compute_gae(batch)
        stats = self.ppo_update(batch)
        self.updates += 1
        row = self.metrics_row(batch, info, stats, (self.env_steps - steps0) / max(time.time() - t0, 1e-6))

        # curriculum
        self.curriculum.record(info["trips"])
        if self.curriculum.should_advance():
            succ, col = self.curriculum.window_stats()
            old = self.curriculum.name
            self.curriculum.advance()
            self.event(f"curriculum: stage {old} -> {self.curriculum.name} "
                       f"(success {succ:.2f}, collisions/trip {col:.3f})")
            self.apply_stage()
        if info["gridlock"] > 0.5:
            self.event(f"gridlock detected in {100 * info['gridlock']:.0f}% of training env-steps")

        tr = self.cfg["trainer"]
        if self.updates % int(tr["snapshot_every"]) == 0:
            self.version += 1
            if self.out_q is not None:
                self.out_q.put(("snapshot", self.snapshot()))
        if self.log_enabled and self.updates % int(tr["checkpoint_every"]) == 0:
            self.save_checkpoint(self.ckpt_dir / f"ckpt_{self.updates:05d}.pt")
            self.save_checkpoint(self.ckpt_dir / "latest.pt")
        return row

    def metrics_row(self, batch, info, stats, fps) -> dict:
        trips = info["trips"]
        E, T = self.vec.n_envs, int(self.p["rollout_steps"])
        row = {"update": self.updates, "env_steps": self.env_steps, "agent_steps": self.agent_steps,
               "time_s": round(time.time() - self.t_start, 1), "stage": self.curriculum.name,
               "policy_mode": self.policy_cfg["mode"], "mappo": self.mappo, "trips": len(trips)}
        if trips:
            row["mean_trip_reward"] = float(np.mean([t["reward"] for t in trips]))
            row["success_rate"] = float(np.mean([t["success"] for t in trips]))
            row["timeout_rate"] = float(np.mean([t["timeout"] for t in trips]))
            row["lost_rate"] = float(np.mean([t.get("lost", False) for t in trips]))
            row["collisions_per_trip"] = float(np.mean([t["collisions"] for t in trips]))
            row["offroad_per_trip"] = float(np.mean([t["offroad"] for t in trips]))
            comps = np.mean([t["components"] for t in trips], axis=0)
            row["reward_components"] = {c: float(v) for c, v in zip(REWARD_COMPONENTS, comps)}
        else:
            for k in ("mean_trip_reward", "success_rate", "timeout_rate", "lost_rate", "collisions_per_trip",
                      "offroad_per_trip"):
                row[k] = None
            row["reward_components"] = None
        row["throughput"] = sum(t["success"] for t in trips) / (E * T * self.dt / 60.0)
        row["travel_time"] = {}
        for i, n in enumerate(TYPE_NAMES):
            tt = [t["travel_time"] for t in trips if t["type"] == i and t["success"]]
            row["travel_time"][n] = float(np.mean(tt)) if tt else None
        row["reward_per_step"] = float(batch["rewards"].mean()) if len(batch["rewards"]) else None
        row.update(stats)
        row["gridlock_frac"] = info["gridlock"]
        row["active_mean"] = info["n_active"]
        row["fps"] = fps
        succ, col = self.curriculum.window_stats()
        row["window_success"] = succ
        row["window_collisions"] = col if np.isfinite(col) else None
        row["reward_weights"] = dict(self.reward_weights)
        row["traffic"] = self.stage_traffic()
        self.write_csv(row)
        if self.out_q is not None:
            self.out_q.put(("metrics", row))
        return row

    def write_csv(self, row):
        if not self.log_enabled:
            return
        flat = {k: v for k, v in row.items() if not isinstance(v, dict)}
        for n in TYPE_NAMES:
            flat[f"travel_{n}"] = row["travel_time"].get(n)
        for c in REWARD_COMPONENTS:
            flat[f"comp_{c}"] = (row["reward_components"] or {}).get(c)
        for k, v in row["reward_weights"].items():
            flat[f"rw_{k}"] = v
        for k, v in row["traffic"].items():
            flat[f"traffic_{k}"] = json.dumps(v) if isinstance(v, dict) else v
        path = self.log_dir / "metrics.csv"
        if self._csv_header is None:
            self._csv_header = list(flat.keys())
            new = not path.exists()
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self._csv_header, extrasaction="ignore")
                if new:
                    w.writeheader()
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self._csv_header, extrasaction="ignore").writerow(flat)

    # ------------------------------------------------------------------
    # Snapshots and checkpoints
    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        return make_snapshot(self.model, self.obs_rms, self.policy_cfg, self.obs_dim, self.gstate_dim,
                             self.version, stage=self.curriculum.name, obs_clip=self.obs_clip)

    def save_checkpoint(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
            "obs_rms": self.obs_rms.state_dict(), "ret_rms": self.ret_rms.state_dict(),
            "config": self.cfg, "policy_cfg": self.policy_cfg, "obs_dim": self.obs_dim,
            "gstate_dim": self.gstate_dim, "curriculum": self.curriculum.state_dict(),
            "stage": self.curriculum.name, "env_steps": self.env_steps, "agent_steps": self.agent_steps,
            "updates": self.updates, "version": self.version, "reward_weights": self.reward_weights,
            "custom_traffic": self.custom_traffic, "run_name": self.run_name,
        }, path)
        return path

    def load_checkpoint(self, path, weights_only=False):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["policy_cfg"].get("mode") != self.policy_cfg.get("mode") or \
                bool(ck["policy_cfg"].get("mappo")) != self.mappo:
            raise ValueError(f"checkpoint policy mode {ck['policy_cfg']} does not match {self.policy_cfg}")
        self.model.load_state_dict(ck["model"])
        self.obs_rms.load_state_dict(ck["obs_rms"])
        self.ret_rms.load_state_dict(ck["ret_rms"])
        if not weights_only:
            self.opt.load_state_dict(ck["optimizer"])
            self.curriculum.load_state_dict(ck["curriculum"])
            self.env_steps, self.agent_steps = ck["env_steps"], ck["agent_steps"]
            self.updates, self.version = ck["updates"], ck["version"]
            self.reward_weights = ck.get("reward_weights", self.reward_weights)
            self.custom_traffic = ck.get("custom_traffic", {})
            self.vec.call("set_reward_weights", rw=dict(self.reward_weights))
            self.apply_stage()
        self.event(f"loaded checkpoint {path}")

    def close(self):
        self.vec.close()


# ======================================================================
# Background process entry point (used by the server)
# ======================================================================
def run_trainer_process(cfg: dict, cmd_q, out_q, run_name=None, resume=None):
    """Runs PPO in its own process. Commands arrive on cmd_q as (name, data) tuples;
    status, metrics, snapshots and events go out on out_q."""
    trainer = None
    try:
        trainer = PPOTrainer(cfg, run_name=run_name, out_q=out_q)
        if resume:
            trainer.load_checkpoint(resume)
        out_q.put(("run", {"run_name": trainer.run_name, "log_dir": str(trainer.log_dir),
                           "ckpt_dir": str(trainer.ckpt_dir)}))
        trainer.version += 1
        out_q.put(("snapshot", trainer.snapshot()))
        paused = False
        state = "running"
        total = int(cfg["ppo"]["total_env_steps"])

        def status(st, extra=None):
            d = {"state": st, "stage": trainer.curriculum.name, "env_steps": trainer.env_steps,
                 "updates": trainer.updates, "version": trainer.version,
                 "policy_mode": trainer.policy_cfg["mode"], "mappo": trainer.mappo,
                 "curriculum": trainer.curriculum.enabled, "run_name": trainer.run_name}
            d.update(extra or {})
            out_q.put(("status", d))

        status("running")
        last_fps = None
        while True:
            # drain commands
            while True:
                try:
                    cmd, data = cmd_q.get_nowait()
                except queue.Empty:
                    break
                if cmd == "pause":
                    paused = True
                    trainer.event("training paused")
                elif cmd == "resume":
                    paused = False
                    trainer.event("training resumed")
                elif cmd == "stop":
                    state = "stopped"
                elif cmd == "reward":
                    trainer.set_reward_weights(data)
                elif cmd == "traffic":
                    trainer.set_custom_traffic(data)
                elif cmd == "curriculum":
                    trainer.set_curriculum_enabled(bool(data))
                elif cmd == "save":
                    path = trainer.save_checkpoint(trainer.ckpt_dir / f"manual_{trainer.updates:05d}.pt")
                    trainer.save_checkpoint(trainer.ckpt_dir / "latest.pt")
                    trainer.event(f"checkpoint saved: {path.relative_to(ROOT)}")
                    out_q.put(("saved", str(path)))
                elif cmd == "load":
                    try:
                        trainer.load_checkpoint(data)
                        trainer.version += 1
                        out_q.put(("snapshot", trainer.snapshot()))
                    except Exception as e:  # noqa: BLE001
                        trainer.event(f"could not load checkpoint: {e}")
            if state == "stopped":
                break
            if paused:
                status("paused")
                time.sleep(0.25)
                continue
            if trainer.env_steps >= total:
                trainer.save_checkpoint(trainer.ckpt_dir / "latest.pt")
                trainer.event("reached total_env_steps; training finished")
                state = "finished"
                break
            row = trainer.train_update()
            last_fps = row["fps"]
            status("running", {"fps": last_fps, "gridlock": row["gridlock_frac"] > 0.5})
        if trainer.updates:
            trainer.save_checkpoint(trainer.ckpt_dir / "latest.pt")
        status(state)
    except Exception as e:  # noqa: BLE001
        import traceback
        out_q.put(("status", {"state": "error", "error": f"{type(e).__name__}: {e}"}))
        out_q.put(("event", traceback.format_exc()))
    finally:
        if trainer is not None:
            trainer.close()
