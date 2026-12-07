"""Live viewer: a separate environment stepped in (scaled) real time.

Runs in a background thread of the server process. Vehicles are driven by the
latest RL policy snapshot, the rule-based baseline or random actions, and the
current state is published as a JSON frame about `fps` times per second.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque

import numpy as np

from agents.baseline import BaselineDriver, RandomDriver
from env.junction_env import JunctionSim


class Viewer:
    SPEEDS = (0.5, 1.0, 2.0, 5.0, 10.0)
    POLICIES = ("rl", "baseline", "random")

    def __init__(self, cfg: dict):
        self.cfg = cfg
        v = cfg["viewer"]
        self.fps = float(v["fps"])
        self.speed = float(v["speed"])
        self.policy_kind = v["policy"]
        self.greedy = bool(v["greedy"])
        self.follow_stage = bool(v["follow_training_stage"])
        self.sim = JunctionSim(cfg, seed=int(cfg.get("seed", 0)) + 1000)
        self.baseline = BaselineDriver()
        self.random = RandomDriver(seed=int(cfg.get("seed", 0)) + 1000)
        self.rl = None                 # agents.policy.PolicyRunner, once a snapshot arrives
        self.rl_version = 0
        self.selected_uid = None
        self.paused = False
        self.lock = threading.Lock()
        self.frame = None              # latest JSON frame (str)
        self.frame_seq = 0
        self.trips = deque(maxlen=200)  # recent completed trips, for live viewer stats
        self.exit_times = deque(maxlen=400)
        self._running = False
        self._thread = None

    # ------------------------------------------------------------------
    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="viewer", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    # ------------------------------------------------------------------
    # Settings (called from the server thread; guarded by the lock)
    # ------------------------------------------------------------------
    def set_options(self, speed=None, policy=None, greedy=None, selected_uid="keep",
                    paused=None, follow_stage=None):
        with self.lock:
            if speed is not None:
                self.speed = float(speed)
            if policy is not None and policy in self.POLICIES:
                self.policy_kind = policy
            if greedy is not None:
                self.greedy = bool(greedy)
            if selected_uid != "keep":
                self.selected_uid = None if selected_uid is None else int(selected_uid)
            if paused is not None:
                self.paused = bool(paused)
            if follow_stage is not None:
                self.follow_stage = bool(follow_stage)

    def set_traffic(self, max_active=None, spawn_mode=None, arrival_rate=None, mix="keep"):
        with self.lock:
            self.sim.set_traffic(max_active=max_active, spawn_mode=spawn_mode,
                                 arrival_rate=arrival_rate, mix=mix)

    def set_reward_weights(self, rw: dict):
        with self.lock:
            self.sim.set_reward_weights(rw)

    def set_rl_policy(self, runner, version: int):
        with self.lock:
            self.rl = runner
            self.rl_version = int(version)

    def reset(self):
        with self.lock:
            self.sim.reset()
            self.trips.clear()
            self.exit_times.clear()

    # ------------------------------------------------------------------
    def _actions(self):
        sim = self.sim
        kind = self.policy_kind
        if kind == "rl" and self.rl is not None:
            _, obs, types = sim.observe()
            return self.rl.act(obs, types, sim.global_state(), greedy=self.greedy)
        if kind == "random":
            return self.random.act(sim)
        return self.baseline.act(sim)

    def _step(self):
        sim = self.sim
        sim.step(self._actions())
        for t in sim.drain_trips():
            self.trips.append(t)
            if t["success"]:
                self.exit_times.append(sim.step_count * sim.dt)
        if sim.done:
            sim.reset()
            self.exit_times.clear()

    def stats(self) -> dict:
        trips = list(self.trips)
        out = {"trips": len(trips)}
        if trips:
            out["success_rate"] = float(np.mean([t["success"] for t in trips]))
            out["timeout_rate"] = float(np.mean([t["timeout"] for t in trips]))
            out["lost_rate"] = float(np.mean([t["lost"] for t in trips]))
            out["collisions_per_trip"] = float(np.mean([t["collisions"] for t in trips]))
        now = self.sim.step_count * self.sim.dt
        recent = [t for t in self.exit_times if now - t <= 60.0]
        window = min(60.0, max(now, 1e-6))
        out["throughput"] = len(recent) / window * 60.0
        return out

    def _loop(self):
        period = 1.0 / self.fps
        next_t = time.perf_counter()
        debt = 0.0
        while self._running:
            with self.lock:
                if not self.paused:
                    debt += self.speed * period
                    n = 0
                    while debt >= self.sim.dt and n < 200:
                        self._step()
                        debt -= self.sim.dt
                        n += 1
                frame = self.sim.render_state(self.selected_uid)
                frame["type"] = "frame"
                frame["speed"] = self.speed
                frame["policy"] = self.policy_kind if (self.policy_kind != "rl" or self.rl) else "baseline"
                frame["policy_requested"] = self.policy_kind
                frame["rl_version"] = self.rl_version
                frame["dt_frame"] = period
                frame["stats"] = self.stats()
                self.frame = json.dumps(frame, separators=(",", ":"))
                self.frame_seq += 1
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -1.0:          # fell far behind (e.g. 10x on a slow machine): resync
                next_t = time.perf_counter()
