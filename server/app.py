"""FastAPI server: serves the frontend, streams the live viewer over a WebSocket
and exposes control endpoints for training, the viewer, traffic, rewards and
checkpoints.

Run with:  python -m server.app      (then open http://127.0.0.1:8000)
"""
from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse, PlainTextResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from env.config import load_config  # noqa: E402
from env.junction_env import REWARD_COMPONENTS  # noqa: E402
from env.vehicles import TYPE_NAMES  # noqa: E402
from server.trainer_manager import TrainerManager  # noqa: E402
from server.viewer import Viewer  # noqa: E402

CFG = load_config()
FRONTEND = ROOT / "frontend"
viewer = Viewer(CFG)
trainer = TrainerManager(CFG, viewer)


@asynccontextmanager
async def lifespan(app: FastAPI):
    viewer.start()
    yield
    trainer.stop()
    viewer.stop()


app = FastAPI(title="Dhaka junction MARL", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


def init_message() -> dict:
    sim = viewer.sim
    tt = sim.tt
    return {
        "type": "init",
        "geometry": sim.geom.to_dict(),
        "vehicle_types": [{"name": n, "color": tt.colors[i], "length": float(tt.length[i]),
                           "width": float(tt.width[i]), "max_speed": float(tt.max_speed[i]),
                           "share": float(sim.mix[i])} for i, n in enumerate(TYPE_NAMES)],
        "reward_components": REWARD_COMPONENTS,
        "reward_weights": sim.rw,
        "traffic": {"arrival_rate": sim.arrival_rate, "max_active": sim.max_active,
                    "spawn_mode": sim.spawn_mode},
        "viewer": {"speed": viewer.speed, "policy": viewer.policy_kind, "greedy": viewer.greedy,
                   "speeds": list(Viewer.SPEEDS), "follow_stage": viewer.follow_stage},
        "policy_mode": trainer.cfg["policy"]["mode"],
        "mappo": bool(trainer.cfg["policy"].get("mappo")),
        "curriculum": bool(trainer.cfg["curriculum"]["enabled"]),
        "dt": sim.dt,
        "n_rays": sim.n_rays,
    }


def status_message() -> dict:
    return {"type": "status", "training": dict(trainer.status, run=trainer.run),
            "checkpoints": trainer.list_checkpoints()}


@app.get("/")
async def index():
    return FileResponse(FRONTEND / "index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_running_loop()
    try:
        await ws.send_text(json.dumps(init_message()))
        last_seq, gen, n_metrics, n_events = -1, None, 0, max(0, len(trainer.events) - 30)
        last_status = 0.0
        period = 1.0 / viewer.fps
        while True:
            seq = viewer.frame_seq
            if seq != last_seq and viewer.frame is not None:
                await ws.send_text(viewer.frame)
                last_seq = seq
            now = loop.time()
            if now - last_status > 0.5:
                last_status = now
                await ws.send_text(json.dumps(status_message()))
                # metric rows since the last send (the whole history on connect / after a reset)
                with trainer.lock:
                    reset = gen != trainer.generation
                    if reset:
                        gen, n_metrics = trainer.generation, 0
                    rows = trainer.metrics[n_metrics:]
                    events = trainer.events[n_events:]
                    n_metrics += len(rows)
                    n_events += len(events)
                if rows or reset:
                    await ws.send_text(json.dumps({"type": "metrics", "reset": reset, "rows": rows}))
                for e in events:
                    await ws.send_text(json.dumps({"type": "event", "text": e}))
            await asyncio.sleep(period / 2)
    except (WebSocketDisconnect, RuntimeError):
        pass


# ----------------------------------------------------------------------
# Viewer and traffic
# ----------------------------------------------------------------------
@app.post("/api/viewer")
async def set_viewer(opts: dict = Body(...)):
    viewer.set_options(speed=opts.get("speed"), policy=opts.get("policy"),
                       greedy=opts.get("greedy"),
                       selected_uid=opts["selected_uid"] if "selected_uid" in opts else "keep",
                       paused=opts.get("paused"), follow_stage=opts.get("follow_stage"))
    if opts.get("follow_stage") and trainer.status.get("stage"):
        t = trainer.stage_traffic(trainer.status["stage"])
        if t:
            viewer.set_traffic(**t)
    if opts.get("reset"):
        viewer.reset()
    return {"ok": True}


@app.post("/api/traffic")
async def set_traffic(opts: dict = Body(...)):
    """Traffic settings apply to the viewer immediately, and to training at the final
    curriculum stage (or when the curriculum is off)."""
    patch = {k: opts[k] for k in ("max_active", "spawn_mode", "arrival_rate", "mix") if k in opts}
    viewer.set_options(follow_stage=False)
    viewer.set_traffic(**{k: v for k, v in patch.items() if k != "mix"},
                       mix=patch.get("mix", "keep"))
    trainer.set_traffic(patch)
    return {"ok": True}


@app.post("/api/reward")
async def set_reward(patch: dict = Body(...)):
    viewer.set_reward_weights(patch)
    trainer.set_reward(patch)
    trainer.event(f"reward weights: {json.dumps(patch)}")
    return {"ok": True}


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
@app.post("/api/train/start")
async def train_start():
    return {"ok": True, "message": trainer.start()}


@app.post("/api/train/pause")
async def train_pause():
    return {"ok": trainer.send("pause")}


@app.post("/api/train/resume")
async def train_resume():
    return {"ok": trainer.send("resume")}


@app.post("/api/train/stop")
async def train_stop():
    await asyncio.to_thread(trainer.stop)
    return {"ok": True}


@app.post("/api/train/reset")
async def train_reset():
    await asyncio.to_thread(trainer.reset)
    return {"ok": True}


@app.post("/api/train/restart")
async def train_restart(opts: dict = Body(...)):
    await asyncio.to_thread(trainer.restart, opts.get("policy_mode"), opts.get("mappo"))
    return {"ok": True}


@app.post("/api/train/curriculum")
async def train_curriculum(opts: dict = Body(...)):
    trainer.set_curriculum(bool(opts.get("enabled", True)))
    return {"ok": True}


# ----------------------------------------------------------------------
# Checkpoints and data
# ----------------------------------------------------------------------
@app.get("/api/checkpoints")
async def checkpoints():
    return {"checkpoints": trainer.list_checkpoints()}


@app.post("/api/checkpoint/save")
async def checkpoint_save():
    return {"ok": True, "message": trainer.save_checkpoint()}


@app.post("/api/checkpoint/load")
async def checkpoint_load(opts: dict = Body(...)):
    msg = await asyncio.to_thread(trainer.load_checkpoint, str(opts.get("name", "")))
    return {"ok": True, "message": msg}


@app.get("/api/metrics.csv")
async def metrics_csv():
    path = trainer.metrics_csv_path()
    if path is None:
        return PlainTextResponse("no training run yet\n", status_code=404)
    return FileResponse(path, media_type="text/csv", filename=f"{trainer.run['run_name']}_metrics.csv")


def main():
    import argparse

    import uvicorn
    ap = argparse.ArgumentParser(description="Dhaka junction MARL server")
    ap.add_argument("--host", default=CFG["server"]["host"])
    ap.add_argument("--port", type=int, default=int(CFG["server"]["port"]))
    args = ap.parse_args()
    print(f"open http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
