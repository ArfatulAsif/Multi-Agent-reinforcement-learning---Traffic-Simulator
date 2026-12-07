"""Owns the background training process and relays its output.

The trainer (agents.ppo.run_trainer_process) runs in a separate process so the
server and viewer stay responsive. Commands go in on `cmd_q`; status, metrics,
policy snapshots and events come back on `out_q`, which a reader thread drains.
"""
from __future__ import annotations

import copy
import multiprocessing as mp
import queue
import threading
import time
from pathlib import Path

import torch

from agents.policy import PolicyRunner, load_runner
from agents.ppo import run_trainer_process
from env.config import ROOT


class TrainerManager:
    def __init__(self, cfg: dict, viewer):
        self.base_cfg = copy.deepcopy(cfg)
        self.cfg = copy.deepcopy(cfg)          # policy mode / mappo / curriculum may be changed from the UI
        self.viewer = viewer
        self.ctx = mp.get_context("spawn")
        self.proc = None
        self.cmd_q = None
        self.out_q = None
        self.reader = None
        self.status = {"state": "idle", "stage": None, "env_steps": 0, "updates": 0, "version": 0,
                       "policy_mode": cfg["policy"]["mode"], "mappo": bool(cfg["policy"].get("mappo")),
                       "curriculum": bool(cfg["curriculum"]["enabled"])}
        self.metrics = []            # history for newly connected clients
        self.events = []
        self.generation = 0          # bumps when the metric history is cleared
        self.run = None              # {"run_name", "log_dir", "ckpt_dir"}
        self.resume_path = None      # checkpoint to continue from on the next Start
        self.reward_overrides = {}
        self.traffic_overrides = {}
        self.lock = threading.Lock()
        torch.set_num_threads(1)

    # ------------------------------------------------------------------
    def event(self, text: str):
        line = time.strftime("%H:%M:%S ") + text
        with self.lock:
            self.events.append(line)
            del self.events[:-300]

    def running(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    def start(self):
        if self.running():
            return "already running"
        cfg = copy.deepcopy(self.cfg)
        cfg["reward"].update(self.reward_overrides)
        self.cmd_q = self.ctx.Queue()
        self.out_q = self.ctx.Queue()
        resume, self.resume_path = self.resume_path, None
        self.proc = self.ctx.Process(target=run_trainer_process, args=(cfg, self.cmd_q, self.out_q),
                                     kwargs={"resume": resume}, name="trainer")
        self.proc.start()
        self.status.update(state="starting", policy_mode=cfg["policy"]["mode"],
                           mappo=bool(cfg["policy"].get("mappo")))
        if self.traffic_overrides:
            self.cmd_q.put(("traffic", dict(self.traffic_overrides)))
        self.reader = threading.Thread(target=self._read, args=(self.out_q, self.proc), daemon=True)
        self.reader.start()
        self.event(f"trainer started (mode {cfg['policy']['mode']}"
                   f"{', MAPPO' if cfg['policy'].get('mappo') else ''}"
                   f"{', resuming ' + str(resume) if resume else ''})")
        return "started"

    def send(self, cmd, data=None) -> bool:
        if not self.running():
            return False
        self.cmd_q.put((cmd, data))
        return True

    def stop(self, timeout=15.0):
        if not self.running():
            return
        self.cmd_q.put(("stop", None))
        self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(2)
        self.status["state"] = "stopped"

    def reset(self):
        """Stop training and clear progress (checkpoints on disk are kept)."""
        self.stop()
        with self.lock:
            self.metrics = []
            self.generation += 1
        self.run = None
        self.status.update(state="idle", stage=None, env_steps=0, updates=0, version=0)
        self.viewer.set_rl_policy(None, 0)
        self.event("training reset")

    def restart(self, policy_mode=None, mappo=None):
        if policy_mode is not None:
            self.cfg["policy"]["mode"] = policy_mode
        if mappo is not None:
            self.cfg["policy"]["mappo"] = bool(mappo)
        self.reset()
        self.start()

    def set_curriculum(self, enabled: bool):
        self.cfg["curriculum"]["enabled"] = bool(enabled)
        self.status["curriculum"] = bool(enabled)
        self.send("curriculum", bool(enabled))

    def set_reward(self, patch: dict):
        self.reward_overrides.update(patch)
        self.send("reward", patch)

    def set_traffic(self, patch: dict):
        self.traffic_overrides.update(patch)
        self.send("traffic", patch)

    # ------------------------------------------------------------------
    def stage_traffic(self, stage_name: str) -> dict | None:
        cfg = self.cfg
        st = next((s for s in cfg["curriculum"]["stages"] if s["name"] == stage_name), None)
        if st is None:
            return None
        e = cfg["env"]
        t = {"max_active": st.get("max_active", e["max_active"]),
             "spawn_mode": st.get("spawn_mode", e["spawn_mode"]),
             "arrival_rate": st.get("arrival_rate", e["arrival_rate_per_road"]),
             "mix": st.get("mix")}
        if stage_name == cfg["curriculum"]["stages"][-1]["name"]:
            t.update({k: v for k, v in self.traffic_overrides.items() if v is not None})
        return t

    def _read(self, out_q, proc):
        while True:
            try:
                kind, data = out_q.get(timeout=0.5)
            except queue.Empty:
                if not proc.is_alive():
                    if self.status.get("state") in ("running", "paused", "starting"):
                        self.status["state"] = "stopped"
                    return
                continue
            except (EOFError, OSError):
                return
            if kind == "status":
                old_stage = self.status.get("stage")
                self.status.update(data)
                if data.get("stage") and data["stage"] != old_stage and self.viewer.follow_stage:
                    t = self.stage_traffic(data["stage"])
                    if t:
                        self.viewer.set_traffic(**t)
                        self.viewer.reset()
            elif kind == "metrics":
                with self.lock:
                    self.metrics.append(data)
            elif kind == "snapshot":
                try:
                    self.viewer.set_rl_policy(PolicyRunner(data), data["version"])
                except Exception as e:  # noqa: BLE001
                    self.event(f"could not load snapshot: {e}")
            elif kind == "event":
                self.event(data)
            elif kind == "run":
                self.run = data
                self.event(f"run {data['run_name']}: logs in {Path(data['log_dir']).relative_to(ROOT)}")
            elif kind == "saved":
                self.event(f"saved {Path(data).relative_to(ROOT)}")

    # ------------------------------------------------------------------
    def list_checkpoints(self) -> list[str]:
        base = ROOT / self.cfg["trainer"]["checkpoint_dir"]
        files = sorted(base.glob("*/*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [str(p.relative_to(base)) for p in files[:60]]

    def save_checkpoint(self) -> str:
        if self.send("save"):
            return "saving checkpoint…"
        return "trainer is not running; nothing to save"

    def load_checkpoint(self, name: str) -> str:
        base = ROOT / self.cfg["trainer"]["checkpoint_dir"]
        path = (base / name).resolve()
        if base.resolve() not in path.parents or not path.exists():
            return f"checkpoint not found: {name}"
        if self.running():
            self.send("load", str(path))
            return f"trainer loading {name}"
        runner, ck = load_runner(path)
        self.viewer.set_rl_policy(runner, ck.get("version", 0))
        self.cfg["policy"]["mode"] = ck["policy_cfg"]["mode"]
        self.cfg["policy"]["mappo"] = bool(ck["policy_cfg"].get("mappo"))
        self.status.update(policy_mode=self.cfg["policy"]["mode"], mappo=self.cfg["policy"]["mappo"],
                           stage=ck.get("stage"), env_steps=ck.get("env_steps", 0),
                           updates=ck.get("updates", 0))
        self.resume_path = str(path)
        self.event(f"loaded {name} into the viewer; Start will resume training from it")
        return f"loaded {name}"

    def metrics_csv_path(self) -> Path | None:
        if self.run:
            p = Path(self.run["log_dir"]) / "metrics.csv"
            if p.exists():
                return p
        return None
