"""Vehicle type definitions for Dhaka-style mixed traffic.

The values here are defaults; config.yaml (section `vehicles`) overrides them.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# Fixed order: the type id is the index into this list (used for one-hot encodings,
# per-type networks and per-type metrics).
TYPE_NAMES = ["rickshaw", "motorcycle", "cng", "car", "bus", "truck"]
N_TYPES = len(TYPE_NAMES)


@dataclass(frozen=True)
class VehicleType:
    name: str
    max_speed: float      # m/s
    length: float         # m
    width: float          # m
    accel: float          # m/s^2
    brake: float          # m/s^2
    max_turn_rate: float  # rad/s
    share: float          # default share of traffic
    color: str            # colour used by the frontend


DEFAULT_TYPES = {
    "rickshaw":   VehicleType("rickshaw",   4.0,  2.0,  1.1, 0.8, 2.0, 1.2, 0.30, "#2e9d47"),
    "motorcycle": VehicleType("motorcycle", 13.0, 2.0,  0.8, 3.0, 5.0, 1.5, 0.25, "#f28c28"),
    "cng":        VehicleType("cng",        10.0, 2.6,  1.4, 1.8, 4.0, 1.2, 0.15, "#39e639"),
    "car":        VehicleType("car",        14.0, 4.5,  1.8, 2.5, 6.0, 0.8, 0.15, "#2f6fdf"),
    "bus":        VehicleType("bus",        11.0, 11.0, 2.5, 1.0, 4.0, 0.4, 0.10, "#d93025"),
    "truck":      VehicleType("truck",      10.0, 8.0,  2.5, 0.7, 3.5, 0.4, 0.05, "#8b5a2b"),
}

# Normalisation constants for observations (largest values among the types).
MAX_LENGTH = 11.0
MAX_WIDTH = 2.5


def load_vehicle_types(cfg_vehicles: dict | None) -> list[VehicleType]:
    """Return the 6 vehicle types in TYPE_NAMES order, with config overrides applied."""
    cfg_vehicles = cfg_vehicles or {}
    types = []
    for name in TYPE_NAMES:
        vt = DEFAULT_TYPES[name]
        override = {k: v for k, v in cfg_vehicles.get(name, {}).items() if k in vt.__dataclass_fields__}
        types.append(replace(vt, **override))
    return types


class TypeTable:
    """Per-type parameters as NumPy arrays, so physics can index them by type id."""

    def __init__(self, types: list[VehicleType]):
        self.types = types
        self.names = [t.name for t in types]
        self.max_speed = np.array([t.max_speed for t in types])
        self.length = np.array([t.length for t in types])
        self.width = np.array([t.width for t in types])
        self.accel = np.array([t.accel for t in types])
        self.brake = np.array([t.brake for t in types])
        self.turn_rate = np.array([t.max_turn_rate for t in types])
        self.default_share = np.array([t.share for t in types])
        self.colors = [t.color for t in types]


def normalize_mix(mix: dict | None, default: np.ndarray) -> np.ndarray:
    """Turn a {type_name: share} dict into a probability vector over TYPE_NAMES.

    Types missing from `mix` get share 0. If `mix` is None the default shares are used.
    """
    if mix is None:
        p = np.asarray(default, dtype=float).copy()
    else:
        p = np.array([float(mix.get(n, 0.0)) for n in TYPE_NAMES])
    p = np.clip(p, 0.0, None)
    if p.sum() <= 0:
        p = np.asarray(default, dtype=float).copy()
    return p / p.sum()
