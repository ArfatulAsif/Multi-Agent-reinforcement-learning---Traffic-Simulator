# Dhaka Junction — Multi-Agent RL Traffic Simulation

A multi-agent reinforcement learning (MARL) simulation of an **uncontrolled, lane-less 4-way
junction** in Dhaka. 20–40 heterogeneous vehicles (rickshaws, motorcycles, CNGs, cars, buses,
trucks) learn by trial and error to reach their exits quickly without crashing. Training runs in a
background process while a live viewer in the browser shows the latest policy.

- **Backend:** Python, NumPy, PyTorch, PettingZoo (ParallelEnv), FastAPI + WebSockets
- **Frontend:** plain HTML/CSS/JS, HTML5 Canvas, Chart.js (bundled locally, works offline)
- **Hardware:** runs on a normal laptop CPU; no GPU needed

---

## Screenshots

**Full dashboard.** The status bar is at the top, the live junction view on the left, the
controls on the right and the training charts below. This shot was taken during a PPO run at
curriculum stage B, with the viewer driven by the latest RL snapshot (`RL v142`).

![Dashboard](docs/screenshots/dashboard.png)

**Junction close-up with the *Routes* overlay.** Rickshaws, motorcycles, CNGs, cars, buses and
trucks are drawn as true-scale rotated rectangles. Each coloured line is the remaining route of
one vehicle: left turns, straight paths and right turns all cross the lane-less centre square.

![Junction with route overlay](docs/screenshots/junction_routes.png)

**Selected vehicle: ray sensors and hover tooltip.** Clicking a vehicle shows its 12 ray sensors
(the distance to the nearest road edge or vehicle). Hovering shows its type, speed, route, time so
far and total reward.

![Ray sensors and tooltip](docs/screenshots/rays_tooltip.png)

**Congestion heatmap.** Slow vehicles leave heat behind them, so the queues on each approach
road show up in red.

![Congestion heatmap](docs/screenshots/heatmap.png)

**Training charts.** These show reward, throughput, travel time per type, collisions,
success/timeout rates, the reward breakdown and training health. Dashed lines mark curriculum
stage changes.

![Training charts](docs/screenshots/charts.png)

---

## 1. Setup

```bash
cd "Multi Agent reinforcement learning"
python3 -m venv .venv                     # Python 3.10 or newer
.venv/bin/pip install -r requirements.txt
```

(On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.)

## 2. Quick start

```bash
.venv/bin/python -m server.app            # prints: open http://127.0.0.1:8000
```

Open **http://127.0.0.1:8000** (add `?view=centre` to start zoomed in on the junction).

1. The viewer starts with the **rule-based baseline** driving.
2. Press **Start** in the *Training* card. PPO training starts in a background process.
3. Set *Drivers* to **Latest RL policy**. The viewer then switches to each new policy snapshot as
   training improves (the status bar shows the snapshot version, e.g. `RL v36`).
4. The charts below the view fill in after the first few PPO updates.

Use another port with `.venv/bin/python -m server.app --port 8001`.
**Restart the server after changing any Python file or `config.yaml`.** Frontend files are served
from disk, so a browser refresh is enough for them.

---

## 3. Project structure

```
config.yaml                 every tunable parameter
env/
  vehicles.py               vehicle type definitions
  geometry.py               junction geometry and route paths
  physics.py                vectorised kinematics, collision checks (SAT), ray casting
  junction_env.py           JunctionSim (fast array core) + JunctionEnv (PettingZoo ParallelEnv)
  config.py                 config loading helpers
agents/
  policy.py                 actor-critic networks (3 modes, optional MAPPO), obs normaliser
  ppo.py                    PPO trainer, vectorised envs, curriculum, logging, checkpoints
  baseline.py               rule-based driver (+ random driver)
server/
  app.py                    FastAPI app: frontend, WebSocket stream, control endpoints
  viewer.py                 real-time viewer environment (thread)
  trainer_manager.py        starts/stops the trainer process and relays its output
frontend/
  index.html, app.js, style.css, vendor/chart.umd.min.js
train.py                    headless training from the command line
evaluate.py                 evaluate a checkpoint against the baseline
scripts/
  rollout_stats.py          reward components for random / baseline driving
  plot_learning_curve.py    PNG learning curves from a run's metrics.csv
tests/
  test_env.py               environment + PettingZoo API checks
  test_ppo.py               trajectory bookkeeping / GAE checks for variable agent counts
logs/                       one folder per run: metrics.csv, events.log, config.json
checkpoints/                one folder per run: ckpt_XXXXX.pt, latest.pt, manual_XXXXX.pt
```

---

## 4. The environment

### Geometry
- Plus-shaped junction centred at the origin (x = East, y = North). Four roads N, E, S, W, each
  **120 m long and 12 m wide**, meet in a 12 × 12 m central square.
- **No lane markings.** Vehicles can be anywhere on the road surface. Road edges are hard
  boundaries, and so are the outer ends of every road except the vehicle's own exit road.
- **Left-hand traffic.** Each road has a notional left half per direction. It is used for the route
  reference path and the optional wrong-side reward. Vehicles are not forced to stay on it.
- Time step **dt = 0.1 s**.

### Vehicle types (`vehicles` in `config.yaml`)

| Type | Max speed (m/s) | L × W (m) | Accel | Brake | Max turn rate (rad/s) | Share |
|---|---|---|---|---|---|---|
| Rickshaw | 4 | 2.0 × 1.1 | 0.8 | 2.0 | 1.2 | 30% |
| Motorcycle | 13 | 2.0 × 0.8 | 3.0 | 5.0 | 1.5 | 25% |
| CNG | 10 | 2.6 × 1.4 | 1.8 | 4.0 | 1.2 | 15% |
| Car | 14 | 4.5 × 1.8 | 2.5 | 6.0 | 0.8 | 15% |
| Bus | 11 | 11.0 × 2.5 | 1.0 | 4.0 | 0.4 | 10% |
| Truck | 10 | 8.0 × 2.5 | 0.7 | 3.5 | 0.4 | 5% |

### Physics
- Kinematic model: speed changes by the commanded acceleration within the type's limits, and is
  never negative. Heading changes by steer × max turn rate. Below `turn_full_speed` (1.5 m/s) the
  turn rate scales down linearly, so a stopped vehicle cannot spin on the spot.
- Vehicles pivot about a point `rear_axle_frac` × length behind their centre (default 0.1).
- Vehicles are oriented rectangles. A cheap bounding-circle filter runs first, then an exact
  separating-axis test. Everything is vectorised with NumPy.
- **Collisions never remove a vehicle or end an episode.** If a move would overlap another
  vehicle, the move is cancelled, both speeds are set to 0, and both get the collision penalty.
  The penalty applies only when a contact *starts*, not every step while two vehicles touch.
- **Off-road** moves are cancelled the same way (speed 0) and get the off-road penalty.

### Traffic flow
- Poisson arrivals at the outer end of each road (`arrival_rate_per_road`, default 0.12 /s,
  about 29 vehicles active with the baseline). Arrivals queue if the spawn point is occupied.
  `max_active` caps the number of vehicles.
- Each new vehicle gets a random type (by share) and a random exit road different from its entry:
  left turn, straight or right turn. U-turns are off by default (`allow_uturn`).
- **Success:** the vehicle reaches the outer end of its exit road and is removed.
- **Timeout:** not exited within **90 s**. The vehicle gets the timeout penalty and is removed.
- **Left route:** more than `lost_distance` (10 m) from its route path, i.e. it drove onto a wrong
  road. It gets the timeout penalty and is removed, and is reported separately. Set
  `lost_distance: 0` to disable.
- Every vehicle gets a unique id (`veh_<n>`) that is never reused, also across resets.
- **Gridlock detection:** at least 40% of active vehicles (and at least 4) have been below
  0.3 m/s for more than 10 s.

### Observations (155 numbers per agent, ego-centric)
All positions and velocities are rotated into the agent's frame (agent faces +x) and roughly
normalised to [-1, 1]. During training a running mean/std normaliser is applied on top. Its
statistics are saved with every checkpoint.

| Block | Size |
|---|---|
| Own state: speed / max speed, length, width, type one-hot (6) | 9 |
| Goal: relative x, y of the exit point, remaining route distance, route type one-hot (left, straight, right, U-turn) | 7 |
| Route look-ahead points 8, 20 and 40 m ahead along the route (relative x, y) | 6 |
| 8 nearest neighbours within 30 m: present flag, rel x, rel y, rel vx, rel vy, cos/sin of relative heading, length, width, type one-hot | 8 × 15 = 120 |
| 12 ray sensors: distance from the body to the nearest road edge or vehicle (max 25 m) | 12 |
| Time so far / timeout | 1 |

### Actions
Discrete, 9 actions: {accelerate, maintain, brake} × {steer left, straight, steer right}.
Internally they map to continuous commands in [-1, 1].
`JunctionSim.step_continuous(accel, steer)` already accepts continuous actions for later use.

### Rewards (`reward` in `config.yaml`; all adjustable live from the frontend)

| Component | Default | When |
|---|---|---|
| progress | +1.0 | × (route distance gained) / (type max speed × dt): full speed earns +1/step for every type |
| time | -0.01 | every step |
| collision | -5.0 | a new contact starts |
| near_miss | -0.1 | per step with another vehicle within 1.0 m (on by default) |
| offroad | -1.0 | per blocked off-road attempt |
| wrong_side | -0.02 | per step on the right half of a road (off by default) |
| arrival | +10.0 | reaching the exit |
| timeout | -5.0 | removed for timing out (or for leaving the route) |
| coop_alpha | 0.0 | + alpha × mean progress reward of all active vehicles (0 = selfish, 1 = cooperative) |
| smoothness | -0.005 | steering flips left↔right (off by default) |

Distance is measured **along the route path**: entry lane, then a circular arc through the
junction, then the exit lane. Each component is logged separately.

---

## 5. Learning algorithm

**PPO with parameter sharing (IPPO).** Three policy modes (`policy.mode`, or the frontend selector):

| Mode | What is shared |
|---|---|
| `shared` (default) | one actor MLP and one critic MLP for all vehicles; the type is in the observation |
| `per_type` | six independent actor-critic pairs, one per vehicle type |
| `shared_heads` | shared hidden layers (actor body, critic body) plus a final action layer and value layer per type |

- Actor and critic are separate MLPs with 2 × 128 tanh units. The actor ends in a softmax over the
  9 actions.
- **MAPPO option** (`policy.mappo: true`): the critic also receives a global summary of the
  junction: vehicle count and mean speed per approach road, vehicles in the junction square, and
  total active vehicles.
- **Agents that appear and disappear.** Each transition stores the index of the same agent's next
  transition, keyed by (environment, vehicle id). Ids are never reused, so trajectories cannot mix.
  - Exits, timeouts and left-route removals are terminal (no bootstrap).
  - The episode time limit is truncation: bootstrap from the final observation.
  - Agents still alive at the end of a rollout bootstrap from their current observation.
  - GAE is computed per trajectory, then all transitions are pooled into one PPO batch.
    `tests/test_ppo.py` checks all of this against a straightforward reference implementation.
- **Defaults:**
  - learning rate 3e-4, decaying linearly to 10% over `total_env_steps`, with an extra per-stage
    `lr_scale`;
  - γ 0.99, λ 0.95, clip 0.2, 4 epochs;
  - minibatch 2048, but at least 8 minibatches per epoch for small batches;
  - entropy 0.01, value coefficient 0.5;
  - gradient clipping 0.5, applied separately to actor and critic;
  - value normalisation, 8 parallel environments, 256 steps per environment per rollout.
- Parallel environments run in `num_workers` subprocesses (0 = in-process).

### Curriculum (automatic; `curriculum.enabled`)

| Stage | Vehicles | Spawning |
|---|---|---|
| A | 1 car | refill immediately |
| B | 4, mixed | keep 4 active |
| C | 10 | keep 10 active |
| D | 20 | keep 20 active (lr × 0.75) |
| E | up to 40 | Poisson arrivals (lr × 0.5) |

Training advances when, over the last 200 completed trips, success exceeds 85% and collisions per
trip are below 0.3. Each stage continues from the previous weights. With the curriculum off,
training uses stage E traffic directly.

### Rule-based baseline (`agents/baseline.py`)
- Pure-pursuit steering towards a point further along the route. It looks 0.6 s ahead and never
  steers into the kerb.
- Target speed is limited by route curvature and by a safe gap to the first conflict on its own
  path: something there now, or a vehicle predicted to get there first.
- It waits at the junction edge while a vehicle on a conflicting route is inside, and does not
  enter if its exit is blocked.
- A patience-based deadlock breaker lets a stuck vehicle accept smaller gaps.
- It uses privileged simulator state. Its metrics are the reference the RL agents must beat.

---

## 6. The frontend

**Main view**
- Grey roads, darker centre square, faint dashed centre lines.
- Vehicles are rotated rectangles at true scale with a white heading triangle. Colours: rickshaw
  green, motorcycle orange, CNG bright green with a dark outline, car blue, bus red, truck brown.
- A red flash marks a collision.
- **Mouse:** scroll to zoom, drag to pan, double-click to fit (the *Fit* and *Centre* buttons do
  the same). **Hover** a vehicle for its type, speed, route, time so far and total reward.
  **Click** a vehicle to select it.
- **Overlays:** each vehicle's remaining route, the 12 ray sensors of the selected vehicle, and a
  congestion heatmap (slow vehicles accumulate heat).

**Status bar**
- curriculum stage, total environment steps, PPO updates;
- policy and snapshot version used by the viewer;
- active vehicles, simulation speed, simulation time;
- a **GRIDLOCK** indicator and the connection state. If the WebSocket drops, a reconnecting
  message appears and the page reconnects automatically.

**Charts** (updated every few seconds)
1. Mean episode reward per vehicle
2. Throughput
3. Travel time per vehicle type
4. Collisions per trip
5. Success, timeout and wrong-road rate
6. Reward breakdown by component (stacked)
7. Policy entropy and value loss

Rates are averaged over the last ~150 completed trips. The average restarts at each curriculum
stage, and stage changes are marked by dashed vertical lines. The value loss is in normalised units.

**Controls**

| Card | Controls |
|---|---|
| Training | Start / Pause (Resume) / Reset; policy mode and MAPPO (restart training after a confirm dialog); curriculum on/off |
| Viewer | speed 0.5×–10×; drivers (latest RL policy / baseline / random); greedy actions; "traffic follows training stage"; pause / reset |
| Traffic | arrivals (vehicles/min), max active vehicles, traffic mix per type (auto-normalised to 100%) |
| Reward weights | sliders for every component, including cooperation α; toggles for near miss, wrong side and smoothness |
| Checkpoints & data | save checkpoint, load checkpoint, export metrics CSV, event log |

How some controls behave:
- **Traffic** changes apply to the viewer immediately. They apply to training only at the final
  stage (E), or when the curriculum is off.
- **Reward weight** changes apply to training from the next PPO update and are written to the
  event log and the CSV.
- **Load checkpoint** while training sends the weights to the trainer, which must use the same
  policy mode. While idle it loads the policy into the viewer, and the next *Start* resumes
  training from that checkpoint.

### HTTP / WebSocket API (used by the page)

| Endpoint | Purpose |
|---|---|
| `GET /` | the page |
| `WS /ws` | init, frames (~20 fps), status, metrics, events |
| `POST /api/viewer` | `{speed, policy, greedy, follow_stage, selected_uid, paused, reset}` |
| `POST /api/traffic` | `{arrival_rate, max_active, spawn_mode, mix}` |
| `POST /api/reward` | any reward keys |
| `POST /api/train/start` `pause` `resume` `stop` `reset` | training control |
| `POST /api/train/restart` | `{policy_mode, mappo}` |
| `POST /api/train/curriculum` | `{enabled}` |
| `GET /api/checkpoints`, `POST /api/checkpoint/save`, `POST /api/checkpoint/load {name}` | checkpoints |
| `GET /api/metrics.csv` | metrics of the current run |

---

## 7. Command line

### Training without the browser
```bash
.venv/bin/python train.py --stages A --max-updates 400 --run-name single_car   # one car (stage A)
.venv/bin/python train.py --run-name full                                       # full curriculum A -> E
.venv/bin/python train.py --stages C-E --init-from checkpoints/full/latest.pt   # continue from weights
.venv/bin/python train.py --policy-mode per_type --run-name per_type            # compare policy modes
.venv/bin/python train.py --policy-mode shared_heads --mappo --run-name heads_mappo
.venv/bin/python train.py --resume checkpoints/full/latest.pt                   # resume a run exactly
```

| Option | Meaning |
|---|---|
| `--stages` | restrict the curriculum: `A`, `A,B` or `C-E` |
| `--max-updates`, `--total-steps`, `--stop-at-stage` | when to stop |
| `--no-curriculum` | train at stage E traffic directly |
| `--workers`, `--n-envs` | parallel environments |
| `--seed`, `--config`, `--print-every` | other |

Press Ctrl+C to stop; `latest.pt` is saved on exit.

### Evaluation
```bash
.venv/bin/python evaluate.py --checkpoint checkpoints/full/latest.pt --episodes 5
.venv/bin/python evaluate.py --checkpoint latest --stage A --episodes 3   # newest checkpoint, stage A traffic
.venv/bin/python evaluate.py --checkpoint latest --random --csv eval.csv
```
This runs N episodes with **greedy actions** (no exploration) and a **fixed seed** for the RL policy
and the baseline (plus random actions with `--random`), then prints a table:
- success, timeout and wrong-road rates;
- collisions and off-road attempts per trip;
- travel time (overall and per type), throughput, mean trip reward;
- mean active vehicles, time in gridlock, success per type.

Traffic is set with `--stage` (A–E), `--arrival-rate` and `--max-active`. `--sample` samples
actions instead of using the greedy choice.

### Other scripts
```bash
.venv/bin/python scripts/rollout_stats.py --driver random --steps 3000      # reward components, random actions
.venv/bin/python scripts/rollout_stats.py --driver baseline --steps 3000
.venv/bin/python scripts/plot_learning_curve.py logs/<run>/metrics.csv       # writes logs/<run>/learning_curve.png
.venv/bin/python -m pytest -q tests                                          # all checks (~20 s)
```

---

## 8. Logs, checkpoints and reproducibility

- `logs/<run>/metrics.csv` gets one row per PPO update:
  - steps, curriculum stage, policy mode;
  - success / timeout / wrong-road rates, collisions and off-road per trip;
  - throughput, travel time per type, mean trip reward;
  - every reward component per trip (`comp_*`);
  - entropy, policy / value loss, KL, clip fraction, explained variance, learning rate;
  - gridlock fraction, mean active vehicles;
  - the current reward weights (`rw_*`) and traffic settings (`traffic_*`).
- `logs/<run>/events.log`: stage changes, reward / traffic changes, gridlock warnings, saved
  checkpoints.
- `logs/<run>/config.json`: the full config the run started with.
- `checkpoints/<run>/ckpt_XXXXX.pt` is written every 25 updates, along with `latest.pt`;
  `manual_XXXXX.pt` comes from the *Save* button. A checkpoint contains:
  - network weights and optimizer state;
  - observation and value normalisation statistics;
  - config and curriculum state (stage and recent trips);
  - step counters, reward weights and traffic overrides.
- All randomness (environment seeds, PyTorch, NumPy) comes from `seed` in `config.yaml`.

## 9. Suggested experiments
- **Wrong-side driving:** run with `wrong_side_enabled` on and off. Dhaka traffic often ignores the
  left-hand rule; does enforcing it change throughput or collisions?
- **Cooperation:** sweep `coop_alpha` 0 → 1 and compare throughput and per-type travel times.
- **Policy modes:** `shared` vs `per_type` vs `shared_heads`, with and without MAPPO.
- **Mixed traffic:** change the type mix, e.g. more rickshaws, and compare against the baseline
  with `evaluate.py`.

## 10. Known pitfalls and how they are handled
- **Freezing / gridlock:** detected (see section 4). It shows as a GRIDLOCK indicator in the
  browser, a `gridlock_frac` column in the CSV and a line in `events.log`. If agents learn to stop,
  lower the collision or near-miss penalties, or raise progress.
- **Crash exploitation:** collisions never end an episode or remove a vehicle.
- **Reward scale:** per-step rewards stay roughly within [-1, 1]. Only the event bonuses and
  penalties are larger.
- **Non-stationarity:** if training becomes unstable at higher vehicle counts, first lower the
  learning rate (`ppo.lr` or the stage's `lr_scale`) and slow the curriculum (`window`,
  thresholds, `min_updates_per_stage`).
- **Variable agent counts:** see section 5 and `tests/test_ppo.py`.

## 11. Differences from the original specification
- **Extra observation inputs:** three route look-ahead points, each neighbour's relative heading
  (so the agent knows how a stopped bus is oriented), and a U-turn slot in the route one-hot.
  155 numbers instead of ~140.
- **Pivot point:** vehicles pivot slightly behind their centre (`rear_axle_frac` 0.1). Pivoting
  further back made it impossible for an 11 m bus to turn right within the 12 m junction.
- **Route paths:** straight lanes joined by circular arcs (left 4.5 m, right 8 m radius). The left
  arc clears the kerb corner even for a bus; the right arc passes close to the junction centre.
- **Left-route removal** (`lost_distance`): added because a car that missed its turn otherwise
  idled for 90 s, which hid the failure from learning. Set it to 0 for the original behaviour.
- **PPO tweaks:** at least 8 minibatches per epoch, separate gradient clipping for actor and critic,
  value normalisation, and a learning rate that decays to 10% rather than 0. These keep the
  one-car stage from learning too slowly and keep value gradients from swamping the policy.
- **Curriculum spawning:** stages A–D keep a fixed number of vehicles active; stage E uses Poisson
  arrivals.
- **Chart colours:** the per-type travel-time chart uses a colour-blind-safe palette with
  point-marker shapes, close to but not identical to the vehicle colours. Entropy and value loss
  are drawn as two small panels rather than one chart with two y-axes.

## 12. Troubleshooting
- **"Address already in use":** another server is running. Stop it, or use `--port 8001`.
- **Viewer shows "Baseline (no RL snapshot yet)":** training has not produced a snapshot yet, or
  was reset. Start training, or load a checkpoint.
- **Loading a checkpoint during training fails:** the checkpoint's policy mode or MAPPO setting
  differs from the running trainer. Reset training first; while idle, *Load* adopts the
  checkpoint's mode.
- **Slow training:** stages with many vehicles step slower. Use `ppo.num_workers` up to your core
  count, and avoid running several trainings at once.
