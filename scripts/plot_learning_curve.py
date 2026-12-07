"""Plot learning curves from a run's metrics.csv.

    .venv/bin/python scripts/plot_learning_curve.py logs/<run>/metrics.csv [-o out.png]
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# validated categorical slots (light surface)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def load(path):
    rows = list(csv.DictReader(open(path)))

    def col(name):
        return np.array([float(r[name]) if r.get(name) not in (None, "", "None") else np.nan for r in rows])
    return rows, col


def smooth_trips(values, trips, window=200):
    """Trip-weighted moving average over roughly `window` completed trips."""
    out = np.full_like(values, np.nan)
    v = np.nan_to_num(values) * trips
    cs_v, cs_t = np.cumsum(v), np.cumsum(trips)
    for i in range(len(values)):
        j = np.searchsorted(cs_t, cs_t[i] - window)
        tv = cs_v[i] - (cs_v[j - 1] if j > 0 else 0)
        tt = cs_t[i] - (cs_t[j - 1] if j > 0 else 0)
        out[i] = tv / tt if tt > 0 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    rows, col = load(args.csv)
    steps = col("env_steps")
    trips = np.nan_to_num(col("trips"))
    succ = smooth_trips(col("success_rate"), trips)
    tout = smooth_trips(col("timeout_rate"), trips)
    coll = smooth_trips(col("collisions_per_trip"), trips)
    rew = smooth_trips(col("mean_trip_reward"), trips)
    stages = [r["stage"] for r in rows]

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axs[0]
    ax.plot(steps, succ, color=BLUE, lw=2, label="success rate")
    ax.plot(steps, tout, color=ORANGE, lw=2, label="timeout rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Success and timeout rate (last ~200 trips)")
    ax.legend(frameon=False)
    ax = axs[1]
    ax.plot(steps, rew, color=BLUE, lw=2)
    ax.set_title("Mean episode reward per vehicle")
    ax = axs[2]
    ax.plot(steps, coll, color=BLUE, lw=2)
    ax.set_title("Collisions per trip")
    ax.set_ylim(bottom=0)
    # shade curriculum stages
    changes = [0] + [i for i in range(1, len(stages)) if stages[i] != stages[i - 1]] + [len(stages) - 1]
    for ax in axs:
        ax.set_xlabel("environment steps")
        ax.grid(color="#e1e0d9", lw=0.6)
        for k in range(len(changes) - 1):
            a, b = changes[k], changes[k + 1]
            if k % 2 == 1:
                ax.axvspan(steps[a], steps[b], color="#f0efec", zorder=0)
            ax.text(steps[a], ax.get_ylim()[1], f" {stages[a]}", va="top", fontsize=9, color="#52514e")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(args.title or Path(args.csv).parent.name)
    fig.tight_layout()
    out = args.out or str(Path(args.csv).with_name("learning_curve.png"))
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")
    last = len(steps) - 1
    print(f"final: steps={int(steps[last])} success={succ[last]:.3f} timeout={tout[last]:.3f} "
          f"collisions/trip={coll[last]:.3f} reward={rew[last]:.1f}")


if __name__ == "__main__":
    sys.exit(main())
