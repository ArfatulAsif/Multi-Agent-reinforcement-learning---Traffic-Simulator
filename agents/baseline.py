"""Rule-based driver used as a reference for the RL agents.

It reads the simulator state directly (privileged information) and outputs the
same 9 discrete actions as the RL policy:
  * steering: pure pursuit from the rear axle towards a point further along the
    route, filtered so it never steers into the kerb within the next 0.6 s;
  * speed: a target speed limited by route curvature and by a safe gap to the
    first conflict along its own path. A conflict is another vehicle covering a
    path point now, or a vehicle predicted (constant velocity) to cover it at
    about the time we would get there and that would get there first;
  * "don't block the box": wait before the junction square if the exit is blocked;
  * deadlock breaker: a vehicle stuck for a while (patience depends on its id, so
    neighbours do not all move at once) ignores predictions and accepts smaller gaps.
"""
from __future__ import annotations

import numpy as np

from env.geometry import ROUTE_SPACING
from env.physics import kinematics, offroad, wrap_angle

N_PATH = 16                                   # path points checked ahead
TAUS = np.array([0.5, 1.0, 1.5, 2.0, 2.5])    # prediction horizons (s)


class BaselineDriver:
    def __init__(self, headway=0.8, min_gap=1.0, lateral_margin=0.4, a_lat_max=2.5,
                 steer_deadband=0.04, patience=(3.0, 8.0), cruise_for_timing=2.0):
        self.headway = headway
        self.min_gap = min_gap
        self.lateral_margin = lateral_margin
        self.a_lat_max = a_lat_max
        self.deadband = steer_deadband
        self.patience = patience
        self.cruise = cruise_for_timing

    def act(self, sim) -> np.ndarray:
        """Discrete actions for all active vehicles, aligned with sim.order."""
        S = sim.order
        n = len(S)
        if n == 0:
            return np.zeros(0, dtype=int)
        g, tt = sim.geom, sim.tt
        vt = sim.vtype[S]
        x, y, h, v = sim.x[S], sim.y[S], sim.h[S], sim.v[S]
        L, W = tt.length[vt], tt.width[vt]
        vmax, brake, turn = tt.max_speed[vt], tt.brake[vt], tt.turn_rate[vt]
        r = sim.route[S]
        n_r = g.route_n[r]
        s = sim.s[S]
        ar = np.arange(n)

        # ---- steering: pure pursuit from the rear axle (the point the vehicle pivots about)
        b = sim.rear_offset[vt]
        ax, ay = x - b * np.cos(h), y - b * np.sin(h)
        look = 3.0 + 0.4 * v
        k = np.clip(((s - b + look) / ROUTE_SPACING).astype(int), 0, n_r - 1)
        tx, ty = g.route_pts[r, k, 0], g.route_pts[r, k, 1]
        err = wrap_angle(np.arctan2(ty - ay, tx - ax) - h)
        steer = np.where(err > self.deadband, 0, np.where(err < -self.deadband, 2, 1))

        # ---- target speed from the curvature ahead (within stopping distance + 6 m)
        horizon = v ** 2 / (2 * brake) + 6.0
        idx = np.minimum(sim.ridx[S][:, None] + np.arange(0, 40)[None, :], (n_r - 1)[:, None])
        within = np.arange(0, 40)[None, :] * ROUTE_SPACING <= horizon[:, None]
        kappa = np.max(np.where(within, g.route_curv[r[:, None], idx], 0.0), axis=1)
        kappa = np.maximum(kappa, 1e-4)
        v_des = np.minimum.reduce([vmax, 0.75 * turn / kappa, np.sqrt(self.a_lat_max / kappa)])
        v_des *= np.clip(1.0 - np.abs(err) / 1.2, 0.3, 1.0)

        # ---- deadlock breaker
        patience = self.patience[0] + (sim.uid[S] % 7) / 6.0 * (self.patience[1] - self.patience[0])
        bold = sim.stopped_time[S] > patience
        margin = np.where(bold, 0.1, self.lateral_margin)
        min_gap = np.where(bold, 0.3, self.min_gap)

        # ---- path points ahead of the front bumper, blended from my position onto the route
        reach = np.maximum(8.0, v ** 2 / (2 * brake) + self.headway * v + 6.0)
        ahead = np.linspace(0.0, 1.0, N_PATH)[None, :] * reach[:, None]          # (n, P) from the front
        d_c = 0.5 * L[:, None] + ahead                                           # from my centre
        pk = np.clip(((s[:, None] + d_c) / ROUTE_SPACING).astype(int), 0, (n_r - 1)[:, None])
        k0 = np.clip((s / ROUTE_SPACING).astype(int), 0, n_r - 1)
        off_x = x - g.route_pts[r, k0, 0]
        off_y = y - g.route_pts[r, k0, 1]
        blend = (1.0 - np.clip(ahead / 8.0, 0.0, 1.0))
        px = g.route_pts[r[:, None], pk, 0] + blend * off_x[:, None]
        py = g.route_pts[r[:, None], pk, 1] + blend * off_y[:, None]

        def covered(xo, yo):
            """(n, P, n): is my path point k inside vehicle j (at position xo, yo)?"""
            dx = px[:, :, None] - xo[None, None, :]
            dy = py[:, :, None] - yo[None, None, :]
            cj, sj = np.cos(h)[None, None, :], np.sin(h)[None, None, :]
            lx = np.abs(cj * dx + sj * dy)
            ly = np.abs(-sj * dx + cj * dy)
            pad = (0.5 * W + margin)[:, None, None]
            cov = (lx <= 0.5 * L[None, None, :] + pad) & (ly <= 0.5 * W[None, None, :] + pad)
            cov[ar, :, ar] = False
            return cov

        # static obstacles: something covers my path right now
        cov0 = covered(x, y)
        dist = np.broadcast_to(ahead[:, :, None], cov0.shape)
        gap = np.where(cov0, dist, np.inf).min(axis=(1, 2))
        # leaders moving away along my direction give me their stopping distance
        lead = np.where(cov0.any(axis=1), 1, 0)
        v_long = np.maximum(0.0, v[None, :] * np.cos(h[None, :] - h[:, None]))
        bonus = np.where(lead > 0, v_long ** 2 / (2 * brake[None, :]), np.inf).min(axis=1)
        gap = np.where(np.isfinite(gap) & np.isfinite(bonus), gap + bonus, gap)

        # predicted conflicts, first come first served: j reaches one of my path points
        # (first predicted coverage) before I do, recently enough to still be there.
        t_me = (ahead / np.maximum(v, self.cruise)[:, None])[:, :, None]       # (n, P, 1)
        vx, vy = v * np.cos(h), v * np.sin(h)
        tau_first = np.full(cov0.shape, np.inf)
        for tau in TAUS:
            cov = covered(x + vx * tau, y + vy * tau) & ~cov0
            tau_first = np.where(cov & np.isinf(tau_first), tau, tau_first)
        uid = sim.uid[S]
        tie = np.abs(tau_first - t_me) <= 0.25
        earlier = (tau_first < t_me - 0.25) | (tie & (uid[None, None, :] < uid[:, None, None]))
        conflict = np.isfinite(tau_first) & earlier & (tau_first >= t_me - 1.5) & ~bold[:, None, None]
        gap = np.minimum(gap, np.where(conflict, dist, np.inf).min(axis=(1, 2)))

        # don't block the box: stop before the junction if my exit is blocked
        gap = np.minimum(gap, self._box_gap(sim, S, s, L, W, r, n_r, v))

        # box entry: wait at the junction edge while a vehicle on a conflicting route is inside
        s_in, s_out, conflict_rr = self._route_tables(g)
        front, rear = s + 0.5 * L, s - 0.5 * L
        in_box = (front >= s_in[r]) & (rear <= s_out[r])
        approaching = (front < s_in[r]) & (s_in[r] - front < 10.0)
        if approaching.any() and in_box.any():
            blk = conflict_rr[r[:, None], r[None, :]] & in_box[None, :] & approaching[:, None]
            blk[ar, ar] = False
            wait = blk.any(axis=1) & ~bold
            gap = np.where(wait, np.minimum(gap, s_in[r] - front), gap)

        v_gap = 0.8 * np.sqrt(np.maximum(0.0, 2 * brake * (gap - min_gap - self.headway * v)))
        target = np.minimum(v_des, v_gap)
        accel = np.where(v < target - 0.3, 0, np.where(v > target + 0.3, 2, 1))
        accel = np.where(gap < min_gap, 2, accel)
        steer, accel = self._kerb_filter(sim, S, accel, steer)
        return 3 * accel + steer

    def _route_tables(self, g):
        """Per route: arc length where it enters / leaves the junction square, and a
        route x route table of pairs whose paths inside the square come close
        enough to collide. Routes from the same entry road are not marked as
        conflicting (car following handles them). Cached per geometry."""
        if getattr(self, "_tables_for", None) is g:
            return self._tables
        hw = g.hw
        R = len(g.route_pairs)
        s_in, s_out = np.zeros(R), np.zeros(R)
        box_pts = []
        for i in range(R):
            n = g.route_n[i]
            p = g.route_pts[i, :n]
            inside = (np.abs(p[:, 0]) <= hw) & (np.abs(p[:, 1]) <= hw)
            k = np.nonzero(inside)[0]
            s_in[i], s_out[i] = g.route_s[i, k[0]], g.route_s[i, k[-1]]
            lo, hi = max(k[0] - 6, 0), min(k[-1] + 6, n - 1)       # 3 m either side
            box_pts.append(p[lo:hi + 1])
        conflict = np.zeros((R, R), dtype=bool)
        for i in range(R):
            for j in range(R):
                if g.route_entry[i] == g.route_entry[j]:
                    continue
                d = np.hypot(box_pts[i][:, None, 0] - box_pts[j][None, :, 0],
                             box_pts[i][:, None, 1] - box_pts[j][None, :, 1])
                conflict[i, j] = d.min() < 3.0
        self._tables_for = g
        self._tables = (s_in, s_out, conflict)
        return self._tables

    def _box_gap(self, sim, S, s, L, W, r, n_r, v):
        """Distance from my front to the junction square if I have not entered it yet
        and the first stretch of my exit road is occupied by slow vehicles."""
        g = sim.geom
        hw = g.hw
        n = len(S)
        out = np.full(n, np.inf)
        pts = g.route_pts[r]                                          # (n, M, 2)
        inside = (np.abs(pts[..., 0]) <= hw) & (np.abs(pts[..., 1]) <= hw)
        m_idx = np.arange(pts.shape[1])[None, :]
        valid = m_idx < n_r[:, None]
        inside &= valid
        k_in = np.where(inside.any(axis=1), np.argmax(inside, axis=1), n_r - 1)
        k_out = n_r - 1 - np.argmax(inside[:, ::-1] | ~valid[:, ::-1], axis=1)
        s_in = g.route_s[r, k_in]
        front = s + 0.5 * L
        approaching = (front < s_in) & (s_in - front < 12.0)
        if not approaching.any():
            return out
        ii = np.nonzero(approaching)[0]
        # exit stretch: from the box edge to L + 3 m beyond it
        span = np.linspace(0.0, 1.0, 8)[None, :] * (L[ii] + 3.0)[:, None]
        ke = np.clip(k_out[ii][:, None] + (span / ROUTE_SPACING).astype(int), 0, (n_r[ii] - 1)[:, None])
        ex, ey = g.route_pts[r[ii][:, None], ke, 0], g.route_pts[r[ii][:, None], ke, 1]
        tt = sim.tt
        vt = sim.vtype[S]
        xo, yo, ho = sim.x[S], sim.y[S], sim.h[S]
        slow = sim.v[S] < 1.0
        dx = ex[:, :, None] - xo[None, None, :]
        dy = ey[:, :, None] - yo[None, None, :]
        c, sn = np.cos(ho)[None, None, :], np.sin(ho)[None, None, :]
        lx = np.abs(c * dx + sn * dy)
        ly = np.abs(-sn * dx + c * dy)
        pad = (0.5 * W[ii] + 0.3)[:, None, None]
        cov = (lx <= 0.5 * tt.length[vt][None, None, :] + pad) & (ly <= 0.5 * tt.width[vt][None, None, :] + pad)
        cov &= slow[None, None, :]
        cov[np.arange(len(ii)), :, ii] = False
        blocked = cov.any(axis=(1, 2))
        out[ii[blocked]] = (s_in - front)[ii[blocked]]
        return out

    def _kerb_filter(self, sim, S, accel, steer, n_look=6):
        """Replace the preferred steering by the first option (preferred, straight,
        other way) that stays on the road for the next n_look steps."""
        n = len(S)
        tt = sim.tt
        vt = sim.vtype[S]
        ok = np.ones((3, n), dtype=bool)
        L, W = tt.length[vt], tt.width[vt]
        acc_cmd = np.array([1.0, 0.0, -1.0])[accel]
        for opt in range(3):
            x, y, h, v = sim.x[S], sim.y[S], sim.h[S], sim.v[S]
            steer_cmd = np.full(n, (1.0, 0.0, -1.0)[opt])
            for _ in range(n_look):
                x, y, h, v = kinematics(x, y, h, v, acc_cmd, steer_cmd, tt.max_speed[vt],
                                        tt.accel[vt], tt.brake[vt], tt.turn_rate[vt], sim.dt,
                                        sim.turn_full_speed, sim.rear_offset[vt])
                ok[opt] &= ~offroad(sim.geom, x, y, h, L, W, sim.exit_road[S])
        other = np.where(steer == 0, 2, 0)
        new_steer = np.where(ok[steer, np.arange(n)], steer,
                             np.where(ok[1], 1, np.where(ok[other, np.arange(n)], other, steer)))
        stuck = ~ok.any(axis=0)
        new_accel = np.where(stuck & (sim.v[S] > 0.5), 2, accel)
        return new_steer, new_accel


class RandomDriver:
    """Uniformly random actions (lower bound for comparisons)."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, sim) -> np.ndarray:
        return self.rng.integers(0, 9, size=len(sim.order))
