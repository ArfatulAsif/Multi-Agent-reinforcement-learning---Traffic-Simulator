"""Vectorised kinematics, collision checks and ray casting (NumPy only).

Every vehicle is an oriented rectangle: centre (x, y), heading h (rad, CCW from +x),
full length l (along the heading) and full width w.

Tunnelling note: with dt = 0.1 s the largest relative displacement in one step is
about 2.7 m (two fast vehicles head-on), while the smallest combined extent of two
vehicles along their relative motion is about 4 m, so a discrete overlap test per
step cannot miss a pass-through.
"""
from __future__ import annotations

import numpy as np


def wrap_angle(a):
    """Wrap angles to [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ----------------------------------------------------------------------
# Kinematics
# ----------------------------------------------------------------------
def kinematics(x, y, h, v, accel_cmd, steer_cmd, max_speed, accel, brake, turn_rate,
               dt, turn_full_speed, rear_offset=0.0):
    """One step of a simple kinematic model.

    accel_cmd and steer_cmd are in [-1, 1]. Positive accel_cmd uses the type's
    acceleration limit, negative uses its braking limit. Positive steer_cmd turns
    left (counter-clockwise). The turn rate is reduced linearly below
    `turn_full_speed`, so a stopped vehicle cannot rotate on the spot. Speed is
    never negative (no reversing).

    The vehicle rotates about its rear axle, `rear_offset` metres behind the
    centre (like a bicycle model): the rear tracks inside a turn and the front
    swings wide, instead of the whole body pivoting about its middle.
    """
    a = np.where(accel_cmd >= 0.0, accel_cmd * accel, accel_cmd * brake)
    v_new = np.clip(v + a * dt, 0.0, max_speed)
    v_avg = 0.5 * (v + v_new)
    turn_scale = np.clip(v_avg / turn_full_speed, 0.0, 1.0)
    dh = steer_cmd * turn_rate * turn_scale * dt
    h_mid = h + 0.5 * dh
    h_new = h + dh
    rx = x - rear_offset * np.cos(h) + v_avg * np.cos(h_mid) * dt
    ry = y - rear_offset * np.sin(h) + v_avg * np.sin(h_mid) * dt
    x_new = rx + rear_offset * np.cos(h_new)
    y_new = ry + rear_offset * np.sin(h_new)
    return x_new, y_new, wrap_angle(h_new), v_new


# ----------------------------------------------------------------------
# Oriented-rectangle overlap (separating axis theorem)
# ----------------------------------------------------------------------
def obb_overlap(xa, ya, ha, la, wa, xb, yb, hb, lb, wb, inflate_a=0.0, inflate_b=0.0):
    """True where rectangle a overlaps rectangle b. All arguments broadcast.

    `inflate_*` grows a rectangle by that margin on every side, which turns the
    test into "closer than inflate_a + inflate_b" (approximately).
    """
    ea_l = 0.5 * la + inflate_a
    ea_w = 0.5 * wa + inflate_a
    eb_l = 0.5 * lb + inflate_b
    eb_w = 0.5 * wb + inflate_b
    ca, sa = np.cos(ha), np.sin(ha)
    cb, sb = np.cos(hb), np.sin(hb)
    dx = xb - xa
    dy = yb - ya
    dh = hb - ha
    ac = np.abs(np.cos(dh))
    as_ = np.abs(np.sin(dh))
    # The four candidate separating axes: a's long/short axes, b's long/short axes.
    sep = np.abs(dx * ca + dy * sa) > ea_l + eb_l * ac + eb_w * as_
    sep |= np.abs(-dx * sa + dy * ca) > ea_w + eb_l * as_ + eb_w * ac
    sep |= np.abs(dx * cb + dy * sb) > eb_l + ea_l * ac + ea_w * as_
    sep |= np.abs(-dx * sb + dy * cb) > eb_w + ea_l * as_ + ea_w * ac
    return ~sep


def half_diagonal(l, w):
    return 0.5 * np.hypot(l, w)


def candidate_pairs(x, y, radius, margin):
    """Index pairs (i < j) whose bounding circles (plus margin) intersect.
    This cheap filter runs before the exact rectangle test."""
    n = len(x)
    if n < 2:
        e = np.zeros(0, dtype=int)
        return e, e
    i, j = np.triu_indices(n, 1)
    d2 = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2
    lim = radius[i] + radius[j] + margin
    keep = d2 < lim * lim
    return i[keep], j[keep]


def offroad(geom, x, y, h, l, w, exit_road):
    """True where a rectangle touches the off-road area: the 4 corner quadrants
    outside the plus shape, or the end wall of any road except the vehicle's exit road."""
    bc, bh = geom.block_center, geom.block_half
    hit = obb_overlap(x[:, None], y[:, None], h[:, None], l[:, None], w[:, None],
                      bc[None, :, 0], bc[None, :, 1], 0.0, 2 * bh[None, :, 0], 2 * bh[None, :, 1])
    if len(x):
        hit[np.arange(len(x)), geom.n_corner_blocks + exit_road] = False
    return hit.any(axis=1)


def resolve_moves(geom, old, new, l, w, exit_road):
    """Apply proposed moves, cancelling any move that would cause an overlap.

    old / new: tuples (x, y, h, v) of arrays for the active vehicles.
    Returns (x, y, h, v, offroad_blocked, pair_i, pair_j) where pair_i/pair_j are
    the vehicle index pairs whose attempted moves collided this step.

    Rules:
      * a move that would leave the road surface is cancelled and speed set to 0;
      * if two vehicles would overlap, the moves of the vehicle(s) that moved are
        cancelled and both speeds are set to 0;
      * cancelling can expose new overlaps (someone moved into a spot that is now
        re-occupied), so we iterate until stable. Because the old configuration is
        overlap-free, this always terminates.
    """
    ox, oy, oh, ov = old
    x, y, h, v = (a.copy() for a in new)
    n = len(x)
    moved = np.ones(n, dtype=bool)

    off = offroad(geom, x, y, h, l, w, exit_road)
    x[off], y[off], h[off] = ox[off], oy[off], oh[off]
    v[off] = 0.0
    moved[off] = False

    rad = half_diagonal(l, w)
    max_disp = np.max(np.hypot(x - ox, y - oy)) if n else 0.0
    pi, pj = candidate_pairs(x, y, rad, 2.0 * max_disp + 0.01)
    hit_i, hit_j = [], []
    for _ in range(n + 1):
        if len(pi) == 0:
            break
        ov_mask = obb_overlap(x[pi], y[pi], h[pi], l[pi], w[pi], x[pj], y[pj], h[pj], l[pj], w[pj])
        bad = ov_mask & (moved[pi] | moved[pj])
        if not bad.any():
            break
        bi, bj = pi[bad], pj[bad]
        hit_i.append(bi)
        hit_j.append(bj)
        rev = np.unique(np.concatenate([bi[moved[bi]], bj[moved[bj]]]))
        x[rev], y[rev], h[rev] = ox[rev], oy[rev], oh[rev]
        moved[rev] = False
        v[bi] = 0.0
        v[bj] = 0.0
    if hit_i:
        hi = np.concatenate(hit_i)
        hj = np.concatenate(hit_j)
        # The same pair can be reported in several iterations; keep it once.
        key = np.unique(hi * (n + 1) + hj)
        hi, hj = key // (n + 1), key % (n + 1)
    else:
        hi = hj = np.zeros(0, dtype=int)
    return x, y, h, v, off, hi, hj


def any_overlap(x, y, h, l, w):
    """Debug helper: True if any pair of rectangles overlaps."""
    pi, pj = candidate_pairs(x, y, half_diagonal(l, w), 0.01)
    if len(pi) == 0:
        return False
    return bool(obb_overlap(x[pi], y[pi], h[pi], l[pi], w[pi], x[pj], y[pj], h[pj], l[pj], w[pj]).any())


# ----------------------------------------------------------------------
# Ray sensors
# ----------------------------------------------------------------------
def own_extent(rel_angle, l, w):
    """Distance from a rectangle's centre to its boundary in direction rel_angle
    (measured from the heading)."""
    c = np.abs(np.cos(rel_angle))
    s = np.abs(np.sin(rel_angle))
    with np.errstate(divide="ignore"):
        a = np.where(c > 1e-9, 0.5 * l / np.maximum(c, 1e-9), np.inf)
        b = np.where(s > 1e-9, 0.5 * w / np.maximum(s, 1e-9), np.inf)
    return np.minimum(a, b)


def cast_rays(ox, oy, angles, max_range, edge_a, edge_b, bx, by, bh, bl, bw, self_index):
    """Distance along each ray to the nearest road edge or other vehicle.

    ox, oy: (N,) ray origins; angles: (N, R) world angles.
    edge_a, edge_b: (S, 2) road-edge segments.
    bx..bw: (M,) rectangles of all vehicles; self_index: (N,) index of each ray
    origin's own rectangle in that list (excluded), or -1.
    Returns (N, R) distances from the origin, capped at max_range.
    """
    dx, dy = np.cos(angles), np.sin(angles)                     # (N, R)
    best = np.full(angles.shape, max_range, dtype=float)

    # --- road edges: ray o + t d against segment a + u e
    ex = (edge_b[:, 0] - edge_a[:, 0])[None, None, :]
    ey = (edge_b[:, 1] - edge_a[:, 1])[None, None, :]
    ax = edge_a[:, 0][None, None, :] - ox[:, None, None]
    ay = edge_a[:, 1][None, None, :] - oy[:, None, None]
    ddx, ddy = dx[:, :, None], dy[:, :, None]
    denom = ddx * ey - ddy * ex
    safe = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    t = (ax * ey - ay * ex) / safe
    u = (ax * ddy - ay * ddx) / safe
    valid = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
    t = np.where(valid, t, np.inf)
    best = np.minimum(best, t.min(axis=2))

    # --- other vehicles: slab test in each rectangle's own frame
    if len(bx):
        c, s = np.cos(bh)[None, None, :], np.sin(bh)[None, None, :]
        px = ox[:, None, None] - bx[None, None, :]
        py = oy[:, None, None] - by[None, None, :]
        lx = c * px + s * py                       # origin in box frame
        ly = -s * px + c * py
        dlx = c * ddx + s * ddy                    # direction in box frame
        dly = -s * ddx + c * ddy
        hx = 0.5 * bl[None, None, :]
        hy = 0.5 * bw[None, None, :]
        dlx = np.where(np.abs(dlx) < 1e-9, 1e-9, dlx)
        dly = np.where(np.abs(dly) < 1e-9, 1e-9, dly)
        t1x, t2x = (-hx - lx) / dlx, (hx - lx) / dlx
        t1y, t2y = (-hy - ly) / dly, (hy - ly) / dly
        t_enter = np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
        t_exit = np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
        hit = (t_enter <= t_exit) & (t_exit >= 0.0)
        dist = np.where(hit, np.maximum(t_enter, 0.0), np.inf)
        own = self_index >= 0
        if own.any():
            rows = np.nonzero(own)[0]
            dist[rows, :, self_index[rows]] = np.inf
        best = np.minimum(best, dist.min(axis=2))
    return best
