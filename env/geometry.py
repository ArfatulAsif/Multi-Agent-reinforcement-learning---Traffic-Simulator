"""Junction geometry and route paths.

World frame: x points East, y points North, origin at the junction centre.
Headings are measured counter-clockwise from +x (East).

Roads are indexed 0=N, 1=E, 2=S, 3=W. Each road is `road_width` wide and
`road_length` long, attached to a central square of side `road_width`.
Bangladesh drives on the LEFT, so a vehicle's notional "lane" is the left
half of the road relative to its direction of travel.
"""
from __future__ import annotations

import numpy as np

ROAD_NAMES = ["N", "E", "S", "W"]
# Unit vector pointing from the junction centre out along each road.
ROAD_OUT = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])

ROUTE_TYPE_NAMES = ["left", "straight", "right", "uturn"]
N_ROUTE_TYPES = len(ROUTE_TYPE_NAMES)

ROUTE_SPACING = 0.5  # metres between route polyline points


def left_normal(d: np.ndarray) -> np.ndarray:
    """Left-hand normal of direction d (rotate +90 degrees)."""
    return np.array([-d[1], d[0]])


def turn_type(entry: int, exit_: int) -> int:
    """Route type id (0 left, 1 straight, 2 right, 3 uturn) for entry road -> exit road."""
    d_in = -ROAD_OUT[entry]
    d_out = ROAD_OUT[exit_]
    if entry == exit_:
        return 3
    cross = d_in[0] * d_out[1] - d_in[1] * d_out[0]
    if abs(cross) < 1e-9:
        return 1
    return 0 if cross > 0 else 2


def _line_intersection(p, d, q, e):
    """Intersection of lines p + t d and q + u e (assumed non-parallel)."""
    a = np.array([[d[0], -e[0]], [d[1], -e[1]]])
    t, _ = np.linalg.solve(a, q - p)
    return p + t * d


def _resample(poly: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a dense polyline at a fixed arc-length spacing."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = int(np.floor(s[-1] / spacing)) + 1
    s_new = np.linspace(0.0, (n - 1) * spacing, n)
    if s_new[-1] < s[-1] - 1e-6:
        s_new = np.append(s_new, s[-1])
    return np.stack([np.interp(s_new, s, poly[:, 0]), np.interp(s_new, s, poly[:, 1])], axis=1)


class JunctionGeometry:
    """Static geometry: road surface, off-road blocks, ray edges and route paths."""

    def __init__(self, road_length=120.0, road_width=12.0, lane_offset=3.0,
                 left_radius=4.5, right_radius=8.0, allow_uturn=False):
        self.road_length = float(road_length)
        self.road_width = float(road_width)
        self.hw = self.road_width / 2.0                 # half width
        self.lend = self.hw + self.road_length          # coordinate of a road's outer end
        self.lane_offset = float(lane_offset)
        self.left_radius = float(left_radius)
        self.right_radius = float(right_radius)
        self.allow_uturn = bool(allow_uturn)

        self._build_blocks()
        self._build_edges()
        self._build_routes()

    # ------------------------------------------------------------------
    # Off-road obstacles as axis-aligned boxes: 4 corner quadrants + 4 end walls
    # ------------------------------------------------------------------
    def _build_blocks(self):
        hw, lend = self.hw, self.lend
        big = lend + 60.0
        centers, halves = [], []
        for sx in (1, -1):
            for sy in (1, -1):
                c = (hw + big) / 2.0
                centers.append([sx * c, sy * c])
                halves.append([(big - hw) / 2.0, (big - hw) / 2.0])
        self.n_corner_blocks = 4
        # End walls beyond the outer end of each road (index matches road id).
        for r in range(4):
            out = ROAD_OUT[r]
            centers.append(out * (lend + 10.0))
            # 10 m deep along the road axis, slightly wider than the road across it.
            half = np.abs(out) * 10.0 + np.abs(left_normal(out)) * (hw + 1.0)
            halves.append(half)
        self.block_center = np.array(centers)   # (8, 2)
        self.block_half = np.array(halves)      # (8, 2)

    # ------------------------------------------------------------------
    # Road side edges as segments (used by ray sensors)
    # ------------------------------------------------------------------
    def _build_edges(self):
        hw, lend = self.hw, self.lend
        a, b = [], []
        for sx in (1, -1):
            for sy in (1, -1):
                corner = np.array([sx * hw, sy * hw])
                a.append(corner); b.append([sx * hw, sy * lend])   # edge of the N/S road
                a.append(corner); b.append([sx * lend, sy * hw])   # edge of the E/W road
        self.edge_a = np.array(a, dtype=float)  # (8, 2)
        self.edge_b = np.array(b, dtype=float)

    # ------------------------------------------------------------------
    # Routes: entry lane -> smooth curve through the junction -> exit lane
    # ------------------------------------------------------------------
    def route_polyline(self, entry: int, exit_: int) -> np.ndarray:
        """Entry lane centre-line -> circular arc through the junction -> exit lane.

        Left turns (the short turn in left-hand traffic) use a small arc around the
        inner kerb corner; its radius is chosen so even a bus clears the corner.
        Right turns use a wide arc that passes close to the junction centre.
        """
        lend, c = self.lend, self.lane_offset
        d_in = -ROAD_OUT[entry]
        d_out = ROAD_OUT[exit_]
        n_in = left_normal(d_in)
        n_out = left_normal(d_out)
        p0 = ROAD_OUT[entry] * lend + n_in * c      # outer end of the entry lane
        p3 = ROAD_OUT[exit_] * lend + n_out * c     # outer end of the exit lane

        kind = turn_type(entry, exit_)
        if kind == 1:                                # straight
            dense = p0 + np.linspace(0.0, 1.0, 600)[:, None] * (p3 - p0)
            return _resample(dense, ROUTE_SPACING)
        if kind == 3:                                # U-turn: half circle around the centre
            centre = np.zeros(2)
            radius = c
            start = n_in * c
            sweep = -np.pi                           # clockwise (crosses over to the right)
        else:
            cross = _line_intersection(p0, d_in, p3, -d_out)
            if kind == 0:                            # left turn, counter-clockwise
                radius = self.left_radius
                centre = cross + radius * (n_in + n_out)
                start = centre - radius * n_in
                sweep = np.pi / 2
            else:                                    # right turn, clockwise
                radius = self.right_radius
                centre = cross - radius * (n_in + n_out)
                start = centre + radius * n_in
                sweep = -np.pi / 2
        a0 = np.arctan2(start[1] - centre[1], start[0] - centre[0])
        ang = a0 + np.linspace(0.0, sweep, 400)
        arc = centre + radius * np.stack([np.cos(ang), np.sin(ang)], axis=1)
        dense = np.concatenate([
            p0 + np.linspace(0.0, 1.0, 300)[:, None] * (arc[0] - p0),
            arc[1:],
            arc[-1] + np.linspace(0.0, 1.0, 300)[1:, None] * (p3 - arc[-1]),
        ])
        return _resample(dense, ROUTE_SPACING)

    def _build_routes(self):
        routes = []
        for a in range(4):
            for b in range(4):
                if a == b and not self.allow_uturn:
                    continue
                routes.append((a, b))
        # Always include U-turn ids in the table so route ids are stable; they are
        # simply never sampled when allow_uturn is False.
        all_pairs = [(a, b) for a in range(4) for b in range(4)]
        polys = [self.route_polyline(a, b) for a, b in all_pairs]
        m = max(len(p) for p in polys)
        R = len(all_pairs)
        self.route_pairs = all_pairs                       # route id -> (entry, exit)
        self.route_id = {p: i for i, p in enumerate(all_pairs)}
        self.allowed_routes = [self.route_id[p] for p in routes]
        self.route_n = np.array([len(p) for p in polys])
        self.route_pts = np.zeros((R, m, 2))
        self.route_s = np.zeros((R, m))
        self.route_tangent = np.zeros((R, m))              # tangent heading at each point
        self.route_curv = np.zeros((R, m))                 # |curvature| at each point (1/m)
        self.route_len = np.zeros(R)
        self.route_type = np.array([turn_type(a, b) for a, b in all_pairs])
        self.route_entry = np.array([a for a, _ in all_pairs])
        self.route_exit = np.array([b for _, b in all_pairs])
        for i, p in enumerate(polys):
            n = len(p)
            seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            d = np.gradient(p, axis=0)
            ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            curv = np.abs(np.gradient(ang) / np.maximum(np.gradient(s), 1e-6))
            self.route_pts[i, :n] = p
            self.route_pts[i, n:] = p[-1]
            self.route_s[i, :n] = s
            self.route_s[i, n:] = s[-1]
            self.route_tangent[i, :n] = ang
            self.route_tangent[i, n:] = ang[-1]
            self.route_curv[i, :n] = curv
            self.route_len[i] = s[-1]

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def road_of(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Road id under each point: 0..3 for a road, -1 for the junction square, -2 off-road."""
        hw = self.hw
        out = np.full(np.shape(x), -2, dtype=int)
        in_v = np.abs(x) <= hw
        in_h = np.abs(y) <= hw
        out[in_v & in_h] = -1
        v_only = in_v & ~in_h
        h_only = in_h & ~in_v
        out[v_only & (y > 0)] = 0
        out[v_only & (y < 0)] = 2
        out[h_only & (x > 0)] = 1
        out[h_only & (x < 0)] = 3
        return out

    def wrong_side(self, x, y, heading) -> np.ndarray:
        """True where a vehicle is on the right half of a road (relative to its travel
        direction). Bangladesh drives on the left. The junction square never counts."""
        road = self.road_of(x, y)
        on_road = road >= 0
        r = np.where(on_road, road, 0)
        out = ROAD_OUT[r]                                       # (N, 2)
        hx, hy = np.cos(heading), np.sin(heading)
        sign = np.where(hx * out[:, 0] + hy * out[:, 1] >= 0, 1.0, -1.0)
        td = out * sign[:, None]                                # travel direction along the road axis
        nx, ny = -td[:, 1], td[:, 0]                            # its left normal
        return on_road & (x * nx + y * ny < 0)

    def spawn_pose(self, road: int, length: float, lateral: float):
        """Centre (x, y) and heading for a vehicle entering on `road` at `lateral`
        metres to the left of the road axis (positive = the correct, left side)."""
        d_in = -ROAD_OUT[road]
        p = ROAD_OUT[road] * (self.lend - length / 2.0 - 0.3) + left_normal(d_in) * lateral
        return float(p[0]), float(p[1]), float(np.arctan2(d_in[1], d_in[0]))

    def to_dict(self) -> dict:
        """Static geometry for the frontend."""
        routes = []
        for i, (a, b) in enumerate(self.route_pairs):
            n = self.route_n[i]
            pts = self.route_pts[i, :n:4]    # every 2 m is plenty for drawing
            routes.append({"id": i, "entry": a, "exit": b,
                           "type": ROUTE_TYPE_NAMES[self.route_type[i]],
                           "pts": np.round(pts, 2).tolist()})
        return {"hw": self.hw, "lend": self.lend, "road_length": self.road_length,
                "road_width": self.road_width, "routes": routes, "road_names": ROAD_NAMES}
