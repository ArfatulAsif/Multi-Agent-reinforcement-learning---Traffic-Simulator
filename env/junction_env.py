"""Simulation of an uncontrolled, lane-less 4-way junction (Dhaka style).

Two layers:
  * JunctionSim  - fast, array-based core used directly by the trainer and viewer.
  * JunctionEnv  - PettingZoo ParallelEnv wrapper around JunctionSim.

Vehicles appear (Poisson arrivals at the outer end of each road) and disappear
(on reaching the end of their exit road, or on timeout). Every vehicle gets a
unique id that is never reused, also across resets.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from env.config import load_config
from env.geometry import (N_ROUTE_TYPES, ROAD_OUT, ROUTE_SPACING, ROUTE_TYPE_NAMES,
                          JunctionGeometry)
from env.physics import (candidate_pairs, cast_rays, half_diagonal, kinematics,
                         obb_overlap, own_extent, resolve_moves)
from env.vehicles import (MAX_LENGTH, MAX_WIDTH, N_TYPES, TYPE_NAMES, TypeTable,
                          load_vehicle_types, normalize_mix)

# ----------------------------------------------------------------------
# Actions: {accelerate, maintain, brake} x {steer left, straight, steer right}
# action index = 3 * accel_index + steer_index
# ----------------------------------------------------------------------
N_ACTIONS = 9
ACCEL_LEVELS = np.array([1.0, 0.0, -1.0])
STEER_LEVELS = np.array([1.0, 0.0, -1.0])   # +1 = left (counter-clockwise)
ACTION_MAINTAIN = 4                          # maintain speed, straight


def decode_actions(actions):
    """Discrete action ids -> (accel_cmd, steer_cmd) in [-1, 1]."""
    a = np.asarray(actions, dtype=int)
    return ACCEL_LEVELS[a // 3], STEER_LEVELS[a % 3]


REWARD_COMPONENTS = ["progress", "time", "collision", "near_miss", "offroad",
                     "wrong_side", "arrival", "timeout", "coop", "smoothness"]
N_COMP = len(REWARD_COMPONENTS)

# Observation normalisation scales (raw features end up roughly in [-1, 1]).
GOAL_SCALE = 130.0
DIST_SCALE = 250.0
LOOK_SCALE = 20.0
VEL_SCALE = 15.0
NB_FEATS = 15        # present, rx, ry, rvx, rvy, cos dh, sin dh, length, width, type one-hot (6)
GSTATE_DIM = 10      # MAPPO global state summary

# Search window (route points) used to track progress along the route.
_WIN = np.arange(-4, 13)


@dataclass
class StepResult:
    """Per-agent outcome of one simulation step, aligned with the agents that acted."""
    uids: np.ndarray          # (n,) agent ids that acted this step
    types: np.ndarray         # (n,) vehicle type ids
    rewards: np.ndarray       # (n,) total reward
    components: np.ndarray    # (n, N_COMP) weighted reward components
    terminated: np.ndarray    # (n,) exited or timed out (removed, no bootstrap)
    truncated: np.ndarray     # (n,) episode time limit reached (bootstrap)
    exited: np.ndarray        # (n,) reached the exit
    timed_out: np.ndarray     # (n,)
    lost: np.ndarray          # (n,) left the route (wrong road) and was removed
    final_obs: np.ndarray     # (n, D) observation at termination (rows valid where terminated)
    new_contacts: np.ndarray  # (n,) number of collisions that started this step


class JunctionSim:
    CAPACITY = 128  # maximum number of vehicle slots

    def __init__(self, cfg: dict | None = None, seed: int | None = None):
        self.cfg = cfg = cfg or load_config()
        e = cfg["env"]
        self.dt = float(e["dt"])
        self.geom = JunctionGeometry(e["road_length"], e["road_width"], e["lane_offset"],
                                     e["left_turn_radius"], e["right_turn_radius"],
                                     e["allow_uturn"])
        self.tt = TypeTable(load_vehicle_types(cfg.get("vehicles")))
        self.timeout_s = float(e["timeout_s"])
        self.lost_distance = float(e.get("lost_distance", 0.0))
        self.episode_steps = int(e["episode_steps"])
        self.turn_full_speed = float(e["turn_full_speed"])
        self.rear_offset = float(e.get("rear_axle_frac", 0.3)) * self.tt.length   # per type
        self.exit_margin = float(e["exit_margin"])
        self.contact_margin = float(e["contact_margin"])
        self.spawn_queue_cap = int(e["spawn_queue_cap"])
        self.spawn_speed_frac = float(e["spawn_speed_frac"])
        self.spawn_clearance = float(e["spawn_clearance"])
        self.max_spawns = int(e["max_spawns_per_episode"])
        self.gl_speed = float(e["gridlock_speed"])
        self.gl_time = float(e["gridlock_time_s"])
        self.gl_frac = float(e["gridlock_fraction"])
        self.gl_min = int(e["gridlock_min_vehicles"])

        o = cfg["observation"]
        self.K = int(o["k_neighbors"])
        self.nb_radius = float(o["neighbor_radius"])
        self.n_rays = int(o["n_rays"])
        self.ray_range = float(o["ray_range"])
        self.lookahead = [float(v) for v in o["lookahead"]]
        self.ray_offsets = np.linspace(0.0, 2.0 * np.pi, self.n_rays, endpoint=False)
        self.obs_dim = (3 + N_TYPES) + (3 + N_ROUTE_TYPES) + 2 * len(self.lookahead) \
            + self.K * NB_FEATS + self.n_rays + 1
        self.gstate_dim = GSTATE_DIM

        self.set_reward_weights(cfg["reward"])
        self.set_traffic(max_active=e["max_active"], spawn_mode=e["spawn_mode"],
                         arrival_rate=e["arrival_rate_per_road"], mix=None)

        # Exit roads allowed for each entry road.
        self.exits_for = [[b for b in range(4) if b != a or self.geom.allow_uturn] for a in range(4)]

        self.next_uid = 0
        self._alloc()
        self.rng = np.random.default_rng(cfg.get("seed", 0) if seed is None else seed)
        self.reset()

    # ------------------------------------------------------------------
    # Configuration that can change while running
    # ------------------------------------------------------------------
    def set_reward_weights(self, rw: dict):
        base = dict(getattr(self, "rw", {}))
        base.update(rw)
        self.rw = base

    def set_traffic(self, max_active=None, spawn_mode=None, arrival_rate=None, mix="keep"):
        if max_active is not None:
            self.max_active = int(min(max_active, self.CAPACITY))
        if spawn_mode is not None:
            self.spawn_mode = spawn_mode
        if arrival_rate is not None:
            self.arrival_rate = float(arrival_rate)
        if mix != "keep":
            self.mix = normalize_mix(mix, self.tt.default_share)

    # ------------------------------------------------------------------
    # State storage (struct of arrays over a fixed number of slots)
    # ------------------------------------------------------------------
    def _alloc(self):
        C = self.CAPACITY
        self.active = np.zeros(C, dtype=bool)
        self.uid = np.full(C, -1, dtype=np.int64)
        self.vtype = np.zeros(C, dtype=int)
        self.x = np.zeros(C)
        self.y = np.zeros(C)
        self.h = np.zeros(C)
        self.v = np.zeros(C)
        self.route = np.zeros(C, dtype=int)
        self.exit_road = np.zeros(C, dtype=int)
        self.ridx = np.zeros(C, dtype=int)       # index of nearest route point
        self.s = np.zeros(C)                     # arc length travelled along the route
        self.route_dist = np.zeros(C)            # distance from the centre to the route path
        self.t_alive = np.zeros(C)
        self.total_reward = np.zeros(C)
        self.comp_sum = np.zeros((C, N_COMP))
        self.n_collisions = np.zeros(C, dtype=int)
        self.n_offroad = np.zeros(C, dtype=int)
        self.stopped_time = np.zeros(C)
        self.prev_steer = np.zeros(C)
        self.last_collision_step = np.full(C, -10**9, dtype=np.int64)
        self.contact = np.zeros((C, C), dtype=bool)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.active[:] = False
        self.contact[:] = False
        self.queues = [[] for _ in range(4)]
        self.step_count = 0
        self.episode_start_uid = self.next_uid
        self.spawned = 0
        self.done = False
        self.trips = []
        self.gridlock = False
        self.dropped_arrivals = 0
        # Start with one vehicle per road so the junction is never empty at t=0.
        if self.spawn_mode == "fill":
            self._spawn_step()
        else:
            for r in range(4):
                if self.spawned + len(sum(self.queues, [])) < self.max_spawns:
                    self.queues[r].append(self._sample_vehicle(r))
            self._place_from_queues()
        self.order = np.nonzero(self.active)[0]
        self._obs_cache = None

    # ------------------------------------------------------------------
    # Spawning
    # ------------------------------------------------------------------
    def _sample_vehicle(self, entry: int):
        vt = int(self.rng.choice(N_TYPES, p=self.mix))
        ex = int(self.rng.choice(self.exits_for[entry]))
        return vt, ex

    def _spawn_step(self):
        n_queued = sum(len(q) for q in self.queues)
        budget = self.max_spawns - self.spawned - n_queued
        if self.spawn_mode == "poisson":
            arrivals = self.rng.poisson(self.arrival_rate * self.dt, size=4)
            for r in range(4):
                for _ in range(arrivals[r]):
                    if budget <= 0:
                        break
                    if len(self.queues[r]) < self.spawn_queue_cap:
                        self.queues[r].append(self._sample_vehicle(r))
                        budget -= 1
                    else:
                        self.dropped_arrivals += 1
        else:  # "fill": keep (active + queued) at max_active
            deficit = self.max_active - int(self.active.sum()) - n_queued
            for _ in range(max(0, min(deficit, budget))):
                r = int(self.rng.integers(4))
                if len(self.queues[r]) < self.spawn_queue_cap:
                    self.queues[r].append(self._sample_vehicle(r))
        self._place_from_queues()

    def _place_from_queues(self):
        n_active = int(self.active.sum())
        for r in self.rng.permutation(4):
            if self.queues[r] and n_active < self.max_active:
                if self._try_place(int(r), *self.queues[r][0]):
                    self.queues[r].pop(0)
                    n_active += 1

    def _try_place(self, road: int, vt: int, exit_road: int) -> bool:
        tt, g = self.tt, self.geom
        L, W = tt.length[vt], tt.width[vt]
        lo, hi = 0.3 + W / 2.0, g.hw - 0.3 - W / 2.0
        act = np.nonzero(self.active)[0]
        free = np.nonzero(~self.active)[0]
        if len(free) == 0:
            return False
        for _ in range(3):
            lat = float(self.rng.uniform(lo, hi))
            x, y, h = g.spawn_pose(road, L, lat)
            if len(act):
                hit = obb_overlap(x, y, h, L, W, self.x[act], self.y[act], self.h[act],
                                  tt.length[self.vtype[act]], tt.width[self.vtype[act]],
                                  inflate_a=self.spawn_clearance)
                if hit.any():
                    continue
            v0 = self.spawn_speed_frac * tt.max_speed[vt]
            if len(act) and v0 > 0:
                # Start from rest if something is close ahead.
                ext = v0 * 1.5
                cx, cy = x + np.cos(h) * ext / 2, y + np.sin(h) * ext / 2
                ahead = obb_overlap(cx, cy, h, L + ext, W, self.x[act], self.y[act], self.h[act],
                                    tt.length[self.vtype[act]], tt.width[self.vtype[act]],
                                    inflate_a=0.5)
                if ahead.any():
                    v0 = 0.0
            sl = int(free[0])
            self.active[sl] = True
            self.uid[sl] = self.next_uid
            self.next_uid += 1
            self.spawned += 1
            self.vtype[sl] = vt
            self.x[sl], self.y[sl], self.h[sl], self.v[sl] = x, y, h, v0
            rid = g.route_id[(road, exit_road)]
            self.route[sl] = rid
            self.exit_road[sl] = exit_road
            pts = g.route_pts[rid, :60]
            k = int(np.argmin((pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2))
            self.ridx[sl] = k
            self.s[sl] = 0.0
            self.s[sl] = self._project(np.array([sl]))[0]
            self.t_alive[sl] = 0.0
            self.total_reward[sl] = 0.0
            self.comp_sum[sl] = 0.0
            self.n_collisions[sl] = 0
            self.n_offroad[sl] = 0
            self.stopped_time[sl] = 0.0
            self.prev_steer[sl] = 0.0
            self.last_collision_step[sl] = -10**9
            self.contact[sl, :] = False
            self.contact[:, sl] = False
            return True
        return False

    # ------------------------------------------------------------------
    # Route progress
    # ------------------------------------------------------------------
    def _project(self, S):
        """Arc length along each vehicle's route of its projection onto the route.
        Searches a small window around the previous projection, so the tracked
        point cannot jump between distant parts of the route."""
        g = self.geom
        r = self.route[S]
        n_r = g.route_n[r]
        win = np.clip(self.ridx[S][:, None] + _WIN[None, :], 0, (n_r - 1)[:, None])
        p = g.route_pts[r[:, None], win]
        d2 = (p[..., 0] - self.x[S][:, None]) ** 2 + (p[..., 1] - self.y[S][:, None]) ** 2
        k = np.argmin(d2, axis=1)
        idx = win[np.arange(len(S)), k]
        self.ridx[S] = idx
        self.route_dist[S] = np.sqrt(d2[np.arange(len(S)), k])
        t = g.route_tangent[r, idx]
        px, py = g.route_pts[r, idx, 0], g.route_pts[r, idx, 1]
        along = (self.x[S] - px) * np.cos(t) + (self.y[S] - py) * np.sin(t)
        s = g.route_s[r, idx] + np.clip(along, -0.5 * ROUTE_SPACING, 0.5 * ROUTE_SPACING)
        return np.clip(s, 0.0, g.route_len[r])

    def _exited(self, S):
        out = ROAD_OUT[self.exit_road[S]]
        along = self.x[S] * out[:, 0] + self.y[S] * out[:, 1]
        lat = np.abs(self.y[S] * out[:, 0] - self.x[S] * out[:, 1])
        return (along >= self.geom.lend - self.exit_margin) & (lat <= self.geom.hw)

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, actions) -> StepResult:
        """Advance one step. `actions` are discrete ids aligned with self.order."""
        accel_cmd, steer_cmd = decode_actions(actions)
        return self.step_continuous(accel_cmd, steer_cmd)

    def step_continuous(self, accel_cmd, steer_cmd) -> StepResult:
        """Advance one step with continuous commands in [-1, 1], aligned with self.order."""
        S = self.order
        n = len(S)
        tt, g, rw, dt = self.tt, self.geom, self.rw, self.dt
        vt = self.vtype[S]
        vmax = tt.max_speed[vt]
        L, W = tt.length[vt], tt.width[vt]
        accel_cmd = np.clip(np.asarray(accel_cmd, dtype=float), -1, 1)
        steer_cmd = np.clip(np.asarray(steer_cmd, dtype=float), -1, 1)

        # 1) kinematics + collision / off-road resolution
        old = (self.x[S].copy(), self.y[S].copy(), self.h[S].copy(), self.v[S].copy())
        prop = kinematics(*old, accel_cmd, steer_cmd, vmax, tt.accel[vt], tt.brake[vt],
                          tt.turn_rate[vt], dt, self.turn_full_speed, self.rear_offset[vt])
        x, y, h, v, off, ci, cj = resolve_moves(g, old, prop, L, W, self.exit_road[S])
        self.x[S], self.y[S], self.h[S], self.v[S] = x, y, h, v

        # 2) contacts: penalise only contacts that were not already ongoing
        blocked = np.zeros((n, n), dtype=bool)
        blocked[ci, cj] = True
        blocked[cj, ci] = True
        prev = self.contact[np.ix_(S, S)]
        new_contact = blocked & ~prev
        n_new = new_contact.sum(axis=1)
        still = prev & ~blocked
        if still.any():
            ii, jj = np.nonzero(np.triu(still))
            near = obb_overlap(x[ii], y[ii], h[ii], L[ii], W[ii], x[jj], y[jj], h[jj], L[jj], W[jj],
                               inflate_a=self.contact_margin / 2, inflate_b=self.contact_margin / 2)
            still[:] = False
            still[ii[near], jj[near]] = True
            still[jj[near], ii[near]] = True
        self.contact[np.ix_(S, S)] = blocked | still

        # 3) near misses: another vehicle within near_miss_dist of the body
        near_any = np.zeros(n, dtype=bool)
        d_nm = float(rw.get("near_miss_dist", 1.0))
        pi, pj = candidate_pairs(x, y, half_diagonal(L, W), 2 * d_nm + 0.01)
        if len(pi):
            nm = obb_overlap(x[pi], y[pi], h[pi], L[pi], W[pi], x[pj], y[pj], h[pj], L[pj], W[pj],
                             inflate_a=d_nm / 2, inflate_b=d_nm / 2)
            near_any[pi[nm]] = True
            near_any[pj[nm]] = True

        # 4) progress along the route
        s_old = self.s[S].copy()
        s_new = self._project(S)
        self.s[S] = s_new
        progress = (s_new - s_old) / (vmax * dt)

        # 5) other events
        wrong = g.wrong_side(x, y, h)
        st = np.sign(steer_cmd)
        flip = (st * self.prev_steer[S]) < 0
        self.prev_steer[S] = st
        self.t_alive[S] += dt
        exited = self._exited(S)
        timed_out = ~exited & (self.t_alive[S] >= self.timeout_s - 1e-9)
        # A vehicle far from its route has taken a wrong road and cannot succeed:
        # remove it now (same penalty as a timeout) instead of letting it idle until 90 s.
        if self.lost_distance > 0:
            lost = ~exited & ~timed_out & (self.route_dist[S] > self.lost_distance)
        else:
            lost = np.zeros(n, dtype=bool)

        # 6) reward components (already weighted, so they sum to the reward)
        comps = np.zeros((n, N_COMP))
        comps[:, 0] = rw["progress"] * progress
        comps[:, 1] = rw["time"]
        comps[:, 2] = rw["collision"] * n_new
        if rw.get("near_miss_enabled", True):
            comps[:, 3] = rw["near_miss"] * near_any
        comps[:, 4] = rw["offroad"] * off
        if rw.get("wrong_side_enabled", False):
            comps[:, 5] = rw["wrong_side"] * wrong
        comps[:, 6] = rw["arrival"] * exited
        comps[:, 7] = rw["timeout"] * (timed_out | lost)
        if n:
            comps[:, 8] = rw.get("coop_alpha", 0.0) * comps[:, 0].mean()
        if rw.get("smoothness_enabled", False):
            comps[:, 9] = rw["smoothness"] * flip
        rewards = comps.sum(axis=1)

        self.total_reward[S] += rewards
        self.comp_sum[S] += comps
        self.n_collisions[S] += n_new
        self.n_offroad[S] += off
        self.last_collision_step[S[n_new > 0]] = self.step_count
        self.stopped_time[S] = np.where(v < self.gl_speed, self.stopped_time[S] + dt, 0.0)

        # 7) removals (exit / timeout / left route); their final observation is taken first
        terminated = exited | timed_out | lost
        uids = self.uid[S].copy()
        final_obs = np.zeros((n, self.obs_dim), dtype=np.float32)
        if terminated.any():
            final_obs[terminated] = self._obs(S[terminated], S)
            self._remove(S[terminated], exited[terminated], timed_out[terminated], lost[terminated])

        # 8) episode time limit, spawning, gridlock detection
        self.step_count += 1
        truncated = np.zeros(n, dtype=bool)
        if self.step_count >= self.episode_steps:
            self.done = True
            truncated = ~terminated
        else:
            self._spawn_step()
        self.order = np.nonzero(self.active)[0]
        self._obs_cache = None
        self._update_gridlock()

        return StepResult(uids=uids, types=vt, rewards=rewards, components=comps,
                          terminated=terminated, truncated=truncated, exited=exited,
                          timed_out=timed_out, lost=lost, final_obs=final_obs, new_contacts=n_new)

    def _remove(self, slots, exited, timed_out, lost):
        g = self.geom
        for k, sl in enumerate(slots):
            self.trips.append({
                "uid": int(self.uid[sl]),
                "type": int(self.vtype[sl]),
                "entry": int(g.route_entry[self.route[sl]]),
                "exit": int(self.exit_road[sl]),
                "route_type": int(g.route_type[self.route[sl]]),
                "success": bool(exited[k]),
                "timeout": bool(timed_out[k]),
                "lost": bool(lost[k]),
                "travel_time": float(self.t_alive[sl]),
                "reward": float(self.total_reward[sl]),
                "components": self.comp_sum[sl].copy(),
                "collisions": int(self.n_collisions[sl]),
                "offroad": int(self.n_offroad[sl]),
            })
        self.active[slots] = False
        self.contact[slots, :] = False
        self.contact[:, slots] = False

    def _update_gridlock(self):
        S = self.order
        n = len(S)
        stuck = int((self.stopped_time[S] > self.gl_time).sum()) if n else 0
        self.gridlock = n >= self.gl_min and stuck >= max(self.gl_min, self.gl_frac * n)

    def drain_trips(self):
        """Return and clear the list of trips completed since the last call."""
        t, self.trips = self.trips, []
        return t

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def observe(self):
        """(uids, obs, types) for all active vehicles, in self.order."""
        if self._obs_cache is None:
            S = self.order
            self._obs_cache = (self.uid[S].copy(), self._obs(S, S), self.vtype[S].copy())
        return self._obs_cache

    def _obs(self, E, A):
        """Ego-centric observations for vehicles E, with all vehicles A as neighbours."""
        nE = len(E)
        out = np.zeros((nE, self.obs_dim), dtype=np.float32)
        if nE == 0:
            return out
        tt, g = self.tt, self.geom
        ar = np.arange(nE)
        vtE = self.vtype[E]
        xe, ye, he, ve = self.x[E], self.y[E], self.h[E], self.v[E]
        c, s = np.cos(he), np.sin(he)
        Le, We = tt.length[vtE], tt.width[vtE]

        # own state
        out[:, 0] = ve / tt.max_speed[vtE]
        out[:, 1] = Le / MAX_LENGTH
        out[:, 2] = We / MAX_WIDTH
        out[ar, 3 + vtE] = 1.0
        col = 3 + N_TYPES

        # goal (exit point), remaining route distance, route type
        r = self.route[E]
        n_r = g.route_n[r]
        end = g.route_pts[r, n_r - 1]
        gx, gy = end[:, 0] - xe, end[:, 1] - ye
        out[:, col] = (c * gx + s * gy) / GOAL_SCALE
        out[:, col + 1] = (-s * gx + c * gy) / GOAL_SCALE
        out[:, col + 2] = (g.route_len[r] - self.s[E]) / DIST_SCALE
        out[ar, col + 3 + g.route_type[r]] = 1.0
        col += 3 + N_ROUTE_TYPES

        # route look-ahead points (where the route goes next)
        for la in self.lookahead:
            st = np.minimum(self.s[E] + la, g.route_len[r])
            k = np.minimum((st / ROUTE_SPACING).astype(int), n_r - 1)
            p = g.route_pts[r, k]
            dx, dy = p[:, 0] - xe, p[:, 1] - ye
            out[:, col] = (c * dx + s * dy) / LOOK_SCALE
            out[:, col + 1] = (-s * dx + c * dy) / LOOK_SCALE
            col += 2

        # K nearest neighbours within the radius
        K = self.K
        vtA = self.vtype[A]
        xa, ya, ha, va = self.x[A], self.y[A], self.h[A], self.v[A]
        La, Wa = tt.length[vtA], tt.width[vtA]
        dx = xa[None, :] - xe[:, None]
        dy = ya[None, :] - ye[:, None]
        dist = np.hypot(dx, dy)
        dist = np.where((E[:, None] == A[None, :]) | (dist > self.nb_radius), np.inf, dist)
        if len(A) < K:  # pad so we can always take K columns
            pad = K - len(A)
            dist = np.pad(dist, ((0, 0), (0, pad)), constant_values=np.inf)
            dx = np.pad(dx, ((0, 0), (0, pad)))
            dy = np.pad(dy, ((0, 0), (0, pad)))
            xa, ya, ha, va, La, Wa = (np.pad(a, (0, pad)) for a in (xa, ya, ha, va, La, Wa))
            vtA = np.pad(vtA, (0, pad))
        idx = np.argsort(dist, axis=1)[:, :K]
        present = np.isfinite(np.take_along_axis(dist, idx, axis=1))
        ndx = np.take_along_axis(dx, idx, axis=1)
        ndy = np.take_along_axis(dy, idx, axis=1)
        cc, ss = c[:, None], s[:, None]
        rvx_w = va[idx] * np.cos(ha[idx]) - (ve * c)[:, None]
        rvy_w = va[idx] * np.sin(ha[idx]) - (ve * s)[:, None]
        dh = ha[idx] - he[:, None]
        feats = np.zeros((nE, K, NB_FEATS), dtype=np.float32)
        feats[..., 0] = 1.0
        feats[..., 1] = (cc * ndx + ss * ndy) / self.nb_radius
        feats[..., 2] = (-ss * ndx + cc * ndy) / self.nb_radius
        feats[..., 3] = (cc * rvx_w + ss * rvy_w) / VEL_SCALE
        feats[..., 4] = (-ss * rvx_w + cc * rvy_w) / VEL_SCALE
        feats[..., 5] = np.cos(dh)
        feats[..., 6] = np.sin(dh)
        feats[..., 7] = La[idx] / MAX_LENGTH
        feats[..., 8] = Wa[idx] / MAX_WIDTH
        onehot = np.eye(N_TYPES, dtype=np.float32)[vtA[idx]]
        feats[..., 9:9 + N_TYPES] = onehot
        feats[~present] = 0.0
        out[:, col:col + K * NB_FEATS] = feats.reshape(nE, -1)
        col += K * NB_FEATS

        # ray sensors: distance from the body surface to road edges / vehicles
        out[:, col:col + self.n_rays] = self._rays(E, A)
        col += self.n_rays

        # time spent so far
        out[:, col] = self.t_alive[E] / self.timeout_s
        return out

    def _rays(self, E, A, return_raw=False):
        tt, g = self.tt, self.geom
        vtE = self.vtype[E]
        Le, We = tt.length[vtE], tt.width[vtE]
        angles = self.h[E][:, None] + self.ray_offsets[None, :]
        pos = {sl: k for k, sl in enumerate(A)}
        self_idx = np.array([pos.get(sl, -1) for sl in E])
        vtA = self.vtype[A]
        ext = own_extent(self.ray_offsets[None, :], Le[:, None], We[:, None])
        d = cast_rays(self.x[E], self.y[E], angles, self.ray_range + MAX_LENGTH / 2,
                      g.edge_a, g.edge_b, self.x[A], self.y[A], self.h[A],
                      tt.length[vtA], tt.width[vtA], self_idx)
        reading = np.clip((d - ext) / self.ray_range, 0.0, 1.0)
        if return_raw:
            return reading, angles, ext
        return reading

    def global_state(self):
        """Small summary of the whole junction (used by the optional MAPPO critic)."""
        S = self.order
        gs = np.zeros(GSTATE_DIM, dtype=np.float32)
        if len(S) == 0:
            return gs
        road = self.geom.road_of(self.x[S], self.y[S])
        v = self.v[S]
        for r in range(4):
            m = road == r
            gs[r] = m.sum() / 10.0
            gs[4 + r] = v[m].mean() / 10.0 if m.any() else 0.0
        gs[8] = (road == -1).sum() / 10.0
        gs[9] = len(S) / 40.0
        return gs

    # ------------------------------------------------------------------
    # For the viewer
    # ------------------------------------------------------------------
    def render_state(self, selected_uid: int | None = None) -> dict:
        S = self.order
        tt = self.tt
        vt = self.vtype[S]
        rows = np.stack([
            self.uid[S], vt, np.round(self.x[S], 2), np.round(self.y[S], 2),
            np.round(self.h[S], 3), np.round(self.v[S], 2), self.route[S],
            np.round(self.t_alive[S], 1), np.round(self.total_reward[S], 2),
            np.minimum(self.step_count - self.last_collision_step[S], 999),
        ], axis=1) if len(S) else np.zeros((0, 10))
        out = {"vehicles": rows.tolist(), "step": self.step_count,
               "sim_time": round(self.step_count * self.dt, 1),
               "gridlock": bool(self.gridlock),
               "queued": [len(q) for q in self.queues]}
        if selected_uid is not None and len(S):
            m = np.nonzero(self.uid[S] == selected_uid)[0]
            if len(m):
                e = S[m]
                reading, angles, ext = self._rays(e, S, return_raw=True)
                dist = ext[0] + reading[0] * self.ray_range
                out["rays"] = {"uid": int(selected_uid),
                               "x": float(self.x[e[0]]), "y": float(self.y[e[0]]),
                               "angles": np.round(angles[0], 3).tolist(),
                               "dist": np.round(dist, 2).tolist(),
                               "reading": np.round(reading[0], 3).tolist()}
        return out


# ======================================================================
# PettingZoo ParallelEnv wrapper
# ======================================================================
class JunctionEnv(ParallelEnv):
    """PettingZoo ParallelEnv. Agent names are "veh_<uid>"; uids are never reused.

    Agents appear mid-episode (spawns) and disappear when they exit (terminated)
    or time out (terminated). When the episode time limit is reached every
    remaining agent is truncated.
    """

    metadata = {"name": "dhaka_junction_v0", "render_modes": []}

    def __init__(self, cfg: dict | None = None, seed: int | None = None):
        self.sim = JunctionSim(cfg, seed=seed)
        self._obs_space = spaces.Box(-np.inf, np.inf, shape=(self.sim.obs_dim,), dtype=np.float32)
        self._act_space = spaces.Discrete(N_ACTIONS)
        self.agents = []
        self._possible = []
        self._sync_agents()

    @staticmethod
    def name(uid) -> str:
        return f"veh_{int(uid)}"

    @property
    def possible_agents(self):
        return self._possible

    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    def _sync_agents(self):
        uids, _, _ = self.sim.observe()
        self.agents = [] if self.sim.done else [self.name(u) for u in uids]
        start = self.sim.episode_start_uid
        if self.sim.done:
            # Episode over: the agents that could appear are exactly those that did.
            self._possible = [self.name(u) for u in range(start, self.sim.next_uid)]
        elif not self._possible or self._possible[0] != self.name(start) \
                or len(self._possible) != self.sim.max_spawns:
            # Upper bound for this episode: ids are handed out sequentially from `start`.
            self._possible = [self.name(u) for u in range(start, start + self.sim.max_spawns)]

    def _info(self, slot_type, route_type):
        return {"type": TYPE_NAMES[slot_type], "route": ROUTE_TYPE_NAMES[route_type]}

    def reset(self, seed=None, options=None):
        self.sim.reset(seed=seed)
        self._sync_agents()
        uids, obs, types = self.sim.observe()
        observations = {self.name(u): obs[k] for k, u in enumerate(uids)}
        infos = {self.name(u): {"type": TYPE_NAMES[types[k]]} for k, u in enumerate(uids)}
        return observations, infos

    def step(self, actions):
        sim = self.sim
        uids_before = sim.uid[sim.order]
        acts = np.array([int(actions.get(self.name(u), ACTION_MAINTAIN)) for u in uids_before],
                        dtype=int)
        res = sim.step(acts)
        obs_d, rew_d, term_d, trunc_d, info_d = {}, {}, {}, {}, {}
        trips = {t["uid"]: t for t in sim.trips}
        for k, u in enumerate(res.uids):
            nm = self.name(u)
            rew_d[nm] = float(res.rewards[k])
            term_d[nm] = bool(res.terminated[k])
            trunc_d[nm] = bool(res.truncated[k])
            info_d[nm] = {"components": dict(zip(REWARD_COMPONENTS, res.components[k].tolist()))}
            if res.terminated[k]:
                obs_d[nm] = res.final_obs[k]
                if int(u) in trips:
                    t = dict(trips[int(u)])
                    t["components"] = dict(zip(REWARD_COMPONENTS, t["components"].tolist()))
                    info_d[nm]["trip"] = t
        uids, obs, types = sim.observe()
        for k, u in enumerate(uids):
            nm = self.name(u)
            obs_d[nm] = obs[k]
            if nm not in rew_d:            # spawned during this step
                rew_d[nm] = 0.0
                term_d[nm] = False
                trunc_d[nm] = bool(sim.done)
                info_d[nm] = {"type": TYPE_NAMES[types[k]]}
        self._sync_agents()
        return obs_d, rew_d, term_d, trunc_d, info_d

    def state(self):
        return self.sim.global_state()
