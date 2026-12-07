/* Dhaka junction MARL — live viewer, controls and training charts. Plain JS + Canvas + Chart.js. */
"use strict";

const $ = (id) => document.getElementById(id);

async function api(path, body) {
  const opts = body === undefined
    ? { method: "GET" }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  try {
    const r = await fetch(path, opts);
    return await r.json();
  } catch (e) {
    logEvent(`request ${path} failed: ${e}`);
    return null;
  }
}

function debounce(fn, ms) {
  let t = null;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
const S = {
  init: null,
  geom: null,
  types: [],
  routes: [],
  prev: null,              // previous frame (for interpolation)
  cur: null,               // latest frame
  curAt: 0,
  frameInterval: 50,       // ms, running estimate
  view: { scale: 3, cx: 0, cy: 0 },
  fitted: false,
  mouse: null,             // {x, y} in canvas px
  hover: null,             // hovered vehicle (interpolated object)
  selected: null,          // selected uid
  heat: null,              // congestion heatmap grid
  status: null,
  metrics: [],
  chartsDirty: false,
  viewerPaused: false,
};

const ROUTE_TYPE_LABEL = { left: "left turn", straight: "straight", right: "right turn", uturn: "U-turn" };
const ROAD_NAME = ["N", "E", "S", "W"];

// ---------------------------------------------------------------------------
// WebSocket with automatic reconnection
// ---------------------------------------------------------------------------
let ws = null;
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => setConn("ok");
  ws.onmessage = (ev) => handle(JSON.parse(ev.data));
  ws.onclose = () => { setConn("bad"); setTimeout(connect, 1000); };
  ws.onerror = () => ws.close();
}

function setConn(state) {
  const chip = $("st-conn");
  chip.classList.remove("ok", "bad");
  if (state === "ok") {
    chip.classList.add("ok");
    $("st-conn-text").textContent = "live";
    $("reconnect").classList.add("hidden");
  } else {
    chip.classList.add("bad");
    $("st-conn-text").textContent = "reconnecting…";
    $("reconnect").classList.remove("hidden");
  }
}

function handle(msg) {
  switch (msg.type) {
    case "init": onInit(msg); break;
    case "frame": onFrame(msg); break;
    case "status": onStatus(msg); break;
    case "metrics": onMetrics(msg); break;
    case "event": logEvent(msg.text, false); break;   // server events carry their own time
  }
}

// ---------------------------------------------------------------------------
// Init: geometry, legend, controls
// ---------------------------------------------------------------------------
function onInit(msg) {
  const first = !S.init;
  S.init = msg;
  S.geom = msg.geometry;
  S.types = msg.vehicle_types;
  S.routes = msg.geometry.routes;
  const cells = Math.ceil((2 * S.geom.lend) / HEAT_CELL);
  if (!S.heat || S.heat.n !== cells) S.heat = { n: cells, v: new Float32Array(cells * cells) };
  buildLegend();
  if (first) buildControls();
  syncControls();
  if (!S.fitted) {
    // ?view=centre opens zoomed in on the junction square
    if (new URLSearchParams(location.search).get("view") === "centre") zoomJunction(); else fitView();
    S.fitted = true;
  }
}

function buildLegend() {
  $("legend").innerHTML = S.types.map((t) =>
    `<span class="item"><span class="sw" style="background:${t.color};${t.name === "cng" ? "outline:1.5px solid #0d3b12" : ""}"></span>${typeLabel(t.name)}</span>`
  ).join("");
}

function typeLabel(name) {
  return { rickshaw: "Rickshaw", motorcycle: "Motorcycle", cng: "CNG", car: "Car", bus: "Bus", truck: "Truck" }[name] || name;
}

// ---------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------
function toVehicle(r) {
  return { uid: r[0], type: r[1], x: r[2], y: r[3], h: r[4], v: r[5], route: r[6], t: r[7], reward: r[8], sinceCol: r[9] };
}

function onFrame(msg) {
  const now = performance.now();
  if (S.cur) {
    const dtm = now - S.curAt;
    if (dtm > 5 && dtm < 500) S.frameInterval = 0.9 * S.frameInterval + 0.1 * dtm;
  }
  const map = new Map();
  for (const r of msg.vehicles) map.set(r[0], toVehicle(r));
  S.prev = S.cur;
  S.cur = { msg, map };
  S.curAt = now;
  accumulateHeat(map);
  updateFrameStatus(msg);
}

function interpolated() {
  if (!S.cur) return [];
  const a = S.prev ? Math.min(1, (performance.now() - S.curAt) / S.frameInterval) : 1;
  const out = [];
  for (const v of S.cur.map.values()) {
    const p = S.prev && S.prev.map.get(v.uid);
    if (!p || a >= 1) { out.push(v); continue; }
    let dh = v.h - p.h;
    dh = Math.atan2(Math.sin(dh), Math.cos(dh));
    out.push({ ...v, x: p.x + (v.x - p.x) * a, y: p.y + (v.y - p.y) * a, h: p.h + dh * a });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Canvas rendering
// ---------------------------------------------------------------------------
const canvas = $("sim");
const ctx = canvas.getContext("2d");
const HEAT_CELL = 2.0;   // metres

function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  return { w, h, dpr };
}

function fitView() {
  if (!S.geom) return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  S.view.scale = Math.min(w, h) / (2 * S.geom.lend + 10);
  S.view.cx = 0; S.view.cy = 0;
}

function zoomJunction() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  S.view.scale = Math.min(w, h) / 70;
  S.view.cx = 0; S.view.cy = 0;
}

function worldToScreen(x, y) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  return [w / 2 + (x - S.view.cx) * S.view.scale, h / 2 - (y - S.view.cy) * S.view.scale];
}

function screenToWorld(px, py) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  return [S.view.cx + (px - w / 2) / S.view.scale, S.view.cy - (py - h / 2) / S.view.scale];
}

function setWorldTransform(dpr) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const s = S.view.scale * dpr;
  ctx.setTransform(s, 0, 0, -s, dpr * (w / 2 - S.view.cx * S.view.scale), dpr * (h / 2 + S.view.cy * S.view.scale));
}

function drawRoads() {
  const { hw, lend } = S.geom;
  ctx.fillStyle = "#575c63";
  ctx.fillRect(-lend, -hw, 2 * lend, 2 * hw);
  ctx.fillRect(-hw, -lend, 2 * hw, 2 * lend);
  ctx.fillStyle = "#43474d";                      // darker junction square
  ctx.fillRect(-hw, -hw, 2 * hw, 2 * hw);

  // kerbs
  ctx.strokeStyle = "#9aa0a8";
  ctx.lineWidth = 0.25;
  ctx.beginPath();
  for (const [sx, sy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    ctx.moveTo(sx * hw, sy * lend); ctx.lineTo(sx * hw, sy * hw); ctx.lineTo(sx * lend, sy * hw);
  }
  ctx.stroke();

  // faint dashed centre lines (reference only; traffic is lane-less)
  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.28)";
  ctx.lineWidth = 0.15;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(0, hw); ctx.lineTo(0, lend);
  ctx.moveTo(0, -hw); ctx.lineTo(0, -lend);
  ctx.moveTo(hw, 0); ctx.lineTo(lend, 0);
  ctx.moveTo(-hw, 0); ctx.lineTo(-lend, 0);
  ctx.stroke();
  ctx.restore();
}

function drawRoadLabels() {
  // screen-space labels at the outer end of each road
  const { lend } = S.geom;
  ctx.font = "600 12px -apple-system, Segoe UI, sans-serif";
  ctx.fillStyle = "rgba(229,232,236,0.75)";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const pos = [[0, lend + 4], [lend + 4, 0], [0, -lend - 4], [-lend - 4, 0]];
  pos.forEach(([x, y], i) => {
    const [sx, sy] = worldToScreen(x, y);
    ctx.fillText(ROAD_NAME[i], sx, sy);
  });
}

function vehicleColor(v) { return S.types[v.type] ? S.types[v.type].color : "#ccc"; }

function drawVehicles(list) {
  const minPx = 2.2 / S.view.scale;     // keep tiny vehicles visible when zoomed out
  for (const v of list) {
    const t = S.types[v.type];
    if (!t) continue;
    const L = Math.max(t.length, minPx * 1.6), W = Math.max(t.width, minPx);
    ctx.save();
    ctx.translate(v.x, v.y);
    ctx.rotate(v.h);
    ctx.fillStyle = t.color;
    ctx.fillRect(-L / 2, -W / 2, L, W);
    if (t.name === "cng") {
      ctx.strokeStyle = "#0d3b12"; ctx.lineWidth = Math.max(0.22, 1 / S.view.scale);
    } else {
      ctx.strokeStyle = "rgba(0,0,0,0.65)"; ctx.lineWidth = Math.max(0.1, 0.6 / S.view.scale);
    }
    ctx.strokeRect(-L / 2, -W / 2, L, W);
    // heading indicator: small triangle at the front
    const tl = Math.min(0.9, L * 0.3);
    ctx.fillStyle = "rgba(255,255,255,0.85)";
    ctx.beginPath();
    ctx.moveTo(L / 2 - 0.08, 0);
    ctx.lineTo(L / 2 - tl, W * 0.32);
    ctx.lineTo(L / 2 - tl, -W * 0.32);
    ctx.closePath();
    ctx.fill();
    // brief red flash after a collision
    if (v.sinceCol < 10) {
      const a = 1 - v.sinceCol / 10;
      ctx.fillStyle = `rgba(255,40,40,${0.55 * a})`;
      ctx.fillRect(-L / 2 - 0.4, -W / 2 - 0.4, L + 0.8, W + 0.8);
      ctx.strokeStyle = `rgba(255,70,70,${a})`;
      ctx.lineWidth = Math.max(0.3, 2 / S.view.scale);
      ctx.strokeRect(-L / 2 - 0.4, -W / 2 - 0.4, L + 0.8, W + 0.8);
    }
    if (v.uid === S.selected || (S.hover && S.hover.uid === v.uid)) {
      ctx.strokeStyle = v.uid === S.selected ? "#ffffff" : "#ffd84a";
      ctx.lineWidth = Math.max(0.25, 1.5 / S.view.scale);
      ctx.strokeRect(-L / 2 - 0.35, -W / 2 - 0.35, L + 0.7, W + 0.7);
    }
    ctx.restore();
  }
}

function nearestRouteIndex(pts, x, y) {
  let best = 0, bd = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const d = (pts[i][0] - x) ** 2 + (pts[i][1] - y) ** 2;
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

function drawRoutes(list) {
  ctx.save();
  ctx.lineWidth = Math.max(0.2, 1.2 / S.view.scale);
  ctx.globalAlpha = 0.55;
  for (const v of list) {
    const r = S.routes[v.route];
    if (!r) continue;
    const k = nearestRouteIndex(r.pts, v.x, v.y);
    ctx.strokeStyle = vehicleColor(v);
    ctx.beginPath();
    ctx.moveTo(v.x, v.y);
    for (let i = k; i < r.pts.length; i++) ctx.lineTo(r.pts[i][0], r.pts[i][1]);
    ctx.stroke();
  }
  ctx.restore();
}

function drawRays(list) {
  const rays = S.cur && S.cur.msg.rays;
  if (!rays || rays.uid !== S.selected) return;
  const v = list.find((q) => q.uid === rays.uid);
  if (!v) return;
  const h0 = S.cur.map.get(rays.uid).h;
  ctx.save();
  ctx.lineWidth = Math.max(0.12, 1 / S.view.scale);
  rays.angles.forEach((ang, i) => {
    const a = v.h + (ang - h0);
    const d = rays.dist[i];
    const rd = rays.reading[i];
    const col = rd < 0.15 ? "#ff5a4f" : rd < 0.45 ? "#ffb347" : "#6fe39a";
    ctx.strokeStyle = col;
    ctx.globalAlpha = 0.85;
    ctx.beginPath();
    ctx.moveTo(v.x, v.y);
    ctx.lineTo(v.x + d * Math.cos(a), v.y + d * Math.sin(a));
    ctx.stroke();
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(v.x + d * Math.cos(a), v.y + d * Math.sin(a), Math.max(0.25, 2 / S.view.scale), 0, 2 * Math.PI);
    ctx.fill();
  });
  ctx.restore();
}

function accumulateHeat(map) {
  if (!S.heat || !S.geom) return;
  const { n, v } = S.heat;
  for (let i = 0; i < v.length; i++) v[i] *= 0.997;
  const lend = S.geom.lend;
  for (const veh of map.values()) {
    const t = S.types[veh.type];
    const slow = 1 - Math.min(1, veh.v / Math.max(1, t ? t.max_speed : 10));
    const cx = Math.floor((veh.x + lend) / HEAT_CELL), cy = Math.floor((veh.y + lend) / HEAT_CELL);
    if (cx >= 0 && cy >= 0 && cx < n && cy < n) v[cy * n + cx] += slow;
  }
}

function drawHeat() {
  if (!S.heat) return;
  const { n, v } = S.heat;
  const lend = S.geom.lend;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const val = v[j * n + i];
      if (val < 2) continue;
      ctx.fillStyle = `rgba(255,70,50,${Math.min(0.7, val / 150)})`;
      ctx.fillRect(-lend + i * HEAT_CELL, -lend + j * HEAT_CELL, HEAT_CELL, HEAT_CELL);
    }
  }
}

function hitTest(list, px, py) {
  const [wx, wy] = screenToWorld(px, py);
  const pad = 4 / S.view.scale;
  let best = null, bd = Infinity;
  for (const v of list) {
    const t = S.types[v.type];
    if (!t) continue;
    const dx = wx - v.x, dy = wy - v.y;
    const c = Math.cos(v.h), s = Math.sin(v.h);
    const lx = dx * c + dy * s, ly = -dx * s + dy * c;
    if (Math.abs(lx) <= t.length / 2 + pad && Math.abs(ly) <= t.width / 2 + pad) {
      const d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = v; }
    }
  }
  return best;
}

function updateTooltip(list) {
  const tip = $("tooltip");
  if (!S.mouse) { tip.classList.add("hidden"); S.hover = null; return; }
  const v = hitTest(list, S.mouse.x, S.mouse.y);
  S.hover = v;
  if (!v) { tip.classList.add("hidden"); return; }
  const t = S.types[v.type];
  const r = S.routes[v.route];
  const route = r ? `${ROAD_NAME[r.entry]} → ${ROAD_NAME[r.exit]} (${ROUTE_TYPE_LABEL[r.type] || r.type})` : "–";
  tip.innerHTML =
    `<b>${typeLabel(t.name)}</b> <span class="muted">#${v.uid}</span>` +
    `<div class="row"><span>Speed</span><span>${v.v.toFixed(1)} m/s · ${(v.v * 3.6).toFixed(0)} km/h</span></div>` +
    `<div class="row"><span>Route</span><span>${route}</span></div>` +
    `<div class="row"><span>Time so far</span><span>${v.t.toFixed(1)} s</span></div>` +
    `<div class="row"><span>Total reward</span><span>${v.reward.toFixed(1)}</span></div>`;
  tip.classList.remove("hidden");
  const wrap = $("canvas-wrap");
  let x = S.mouse.x + 14, y = S.mouse.y + 14;
  if (x + tip.offsetWidth > wrap.clientWidth - 8) x = S.mouse.x - tip.offsetWidth - 14;
  if (y + tip.offsetHeight > wrap.clientHeight - 8) y = S.mouse.y - tip.offsetHeight - 14;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}

function render() {
  const { dpr } = resizeCanvas();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#1d2a20";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (S.geom) {
    setWorldTransform(dpr);
    drawRoads();
    if ($("ov-heat").checked) drawHeat();
    const list = interpolated();
    if ($("ov-routes").checked) drawRoutes(list);
    drawVehicles(list);
    if ($("ov-rays").checked) drawRays(list);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawRoadLabels();
    updateTooltip(list);
  }
  requestAnimationFrame(render);
}

// pan / zoom / hover / select
let drag = null;
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const px = e.clientX - rect.left, py = e.clientY - rect.top;
  const [wx, wy] = screenToWorld(px, py);
  const f = Math.exp(-e.deltaY * 0.0015);
  S.view.scale = Math.min(80, Math.max(0.5, S.view.scale * f));
  const [wx2, wy2] = screenToWorld(px, py);
  S.view.cx += wx - wx2;
  S.view.cy += wy - wy2;
}, { passive: false });
canvas.addEventListener("mousedown", (e) => {
  drag = { x: e.clientX, y: e.clientY, moved: false };
  canvas.classList.add("dragging");
});
window.addEventListener("mouseup", (e) => {
  canvas.classList.remove("dragging");
  if (drag && !drag.moved && e.target === canvas) {
    const v = S.hover;
    S.selected = v ? (S.selected === v.uid ? null : v.uid) : null;
    api("/api/viewer", { selected_uid: S.selected });
  }
  drag = null;
});
canvas.addEventListener("mousemove", (e) => {
  const rect = canvas.getBoundingClientRect();
  S.mouse = { x: e.clientX - rect.left, y: e.clientY - rect.top };
  if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    if (drag.moved) {
      S.view.cx -= dx / S.view.scale;
      S.view.cy += dy / S.view.scale;
      drag.x = e.clientX; drag.y = e.clientY;
    }
  }
});
canvas.addEventListener("mouseleave", () => { S.mouse = null; });
canvas.addEventListener("dblclick", fitView);
$("btn-fit").onclick = fitView;
$("btn-zoom-junction").onclick = zoomJunction;

// ---------------------------------------------------------------------------
// Status bar
// ---------------------------------------------------------------------------
function fmtInt(n) {
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e4) return (n / 1e3).toFixed(1) + "k";
  return String(n);
}

function updateFrameStatus(msg) {
  $("st-active").textContent = msg.vehicles.length;
  $("st-speed").textContent = `${msg.speed}×`;
  $("st-simtime").textContent = `${msg.sim_time.toFixed(0)} s`;
  $("st-gridlock").classList.toggle("hidden", !msg.gridlock);
  let pol = { rl: "RL", baseline: "Baseline", random: "Random" }[msg.policy] || msg.policy;
  if (msg.policy === "rl") pol += ` v${msg.rl_version}`;
  if (msg.policy_requested === "rl" && msg.policy !== "rl") pol = "Baseline (no RL snapshot yet)";
  $("st-snapshot").textContent = pol;
  const st = msg.stats || {};
  const parts = [];
  if (st.trips) {
    parts.push(`success ${(100 * st.success_rate).toFixed(0)}%`);
    parts.push(`timeouts ${(100 * st.timeout_rate).toFixed(0)}%`);
    if (st.lost_rate) parts.push(`wrong road ${(100 * st.lost_rate).toFixed(0)}%`);
    parts.push(`collisions/trip ${st.collisions_per_trip.toFixed(2)}`);
  }
  if (st.throughput !== undefined) parts.push(`throughput ${st.throughput.toFixed(1)}/min`);
  $("viewer-stats").textContent = st.trips
    ? `Viewer (last ${st.trips} trips): ${parts.join(" · ")}`
    : "Viewer: no completed trips yet";
}

function onStatus(msg) {
  S.status = msg;
  const t = msg.training || {};
  $("st-stage").textContent = t.stage || "–";
  $("st-steps").textContent = fmtInt(t.env_steps || 0);
  $("st-updates").textContent = fmtInt(t.updates || 0);
  const state = t.state || "idle";
  const msgs = {
    idle: "Trainer idle. Press Start to begin training.",
    starting: "Starting trainer…",
    running: `Training · ${t.fps ? t.fps.toFixed(0) + " env steps/s" : ""} · mode ${t.policy_mode || ""}${t.mappo ? " + MAPPO" : ""}`,
    paused: "Training paused.",
    stopped: "Trainer stopped.",
    finished: "Training finished (reached total_env_steps).",
    error: `Trainer error: ${t.error || ""}`,
  };
  $("train-msg").textContent = msgs[state] || state;
  if (t.gridlock) $("train-msg").textContent += " · gridlock in training envs";
  $("btn-train-start").disabled = state === "running" || state === "paused" || state === "starting";
  $("btn-train-pause").disabled = !(state === "running" || state === "paused");
  $("btn-train-pause").textContent = state === "paused" ? "Resume" : "Pause";
  if (msg.checkpoints) updateCheckpointList(msg.checkpoints);
}

function logEvent(text, stamp = true) {
  const el = $("event-log");
  const d = document.createElement("div");
  d.textContent = stamp ? `${new Date().toTimeString().slice(0, 8)} ${text}` : text;
  el.prepend(d);
  while (el.childNodes.length > 200) el.removeChild(el.lastChild);
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------
const REWARD_SPECS = [
  { key: "progress", label: "Progress", min: 0, max: 3, step: 0.05 },
  { key: "time", label: "Time / step", min: -0.1, max: 0, step: 0.005 },
  { key: "collision", label: "Collision", min: -20, max: 0, step: 0.5 },
  { key: "near_miss", label: "Near miss", min: -1, max: 0, step: 0.01, toggle: "near_miss_enabled" },
  { key: "offroad", label: "Off-road", min: -5, max: 0, step: 0.1 },
  { key: "wrong_side", label: "Wrong side", min: -0.2, max: 0, step: 0.005, toggle: "wrong_side_enabled" },
  { key: "arrival", label: "Arrival", min: 0, max: 30, step: 0.5 },
  { key: "timeout", label: "Timeout", min: -20, max: 0, step: 0.5 },
  { key: "coop_alpha", label: "Coop α", min: 0, max: 1, step: 0.05 },
  { key: "smoothness", label: "Smoothness", min: -0.05, max: 0, step: 0.001, toggle: "smoothness_enabled" },
];

const sendReward = debounce((patch) => api("/api/reward", patch), 250);
const sendTraffic = debounce((patch) => api("/api/traffic", patch), 250);

function buildControls() {
  // speed buttons
  const seg = $("speed-seg");
  seg.innerHTML = "";
  for (const sp of S.init.viewer.speeds) {
    const b = document.createElement("button");
    b.textContent = `${sp}×`;
    b.dataset.speed = sp;
    b.onclick = () => { api("/api/viewer", { speed: sp }); markSpeed(sp); };
    seg.appendChild(b);
  }
  $("viewer-policy").onchange = (e) => api("/api/viewer", { policy: e.target.value });
  $("greedy").onchange = (e) => api("/api/viewer", { greedy: e.target.checked });
  $("follow-stage").onchange = (e) => api("/api/viewer", { follow_stage: e.target.checked });
  $("btn-viewer-pause").onclick = () => {
    S.viewerPaused = !S.viewerPaused;
    $("btn-viewer-pause").textContent = S.viewerPaused ? "Resume viewer" : "Pause viewer";
    api("/api/viewer", { paused: S.viewerPaused });
  };
  $("btn-viewer-reset").onclick = () => { S.heat && S.heat.v.fill(0); api("/api/viewer", { reset: true }); };

  // traffic
  $("arrival").oninput = (e) => {
    const perMin = Number(e.target.value);
    $("arrival-val").textContent = `${perMin} veh/min`;
    $("follow-stage").checked = false;
    sendTraffic({ arrival_rate: perMin / 60 / 4, spawn_mode: "poisson" });
  };
  $("maxactive").oninput = (e) => {
    $("maxactive-val").textContent = e.target.value;
    $("follow-stage").checked = false;
    sendTraffic({ max_active: Number(e.target.value) });
  };
  const mix = $("mix");
  mix.innerHTML = '<p class="muted small">Traffic mix (auto-normalised to 100%)</p>';
  S.types.forEach((t, i) => {
    const row = document.createElement("div");
    row.className = "mixrow";
    row.innerHTML = `<span class="name"><span class="sw" style="background:${t.color}"></span>${typeLabel(t.name)}</span>` +
      `<input type="range" min="0" max="100" step="1" data-type="${t.name}" id="mix-${i}">` +
      `<span class="pct" id="mixpct-${i}"></span>`;
    mix.appendChild(row);
  });
  mix.querySelectorAll("input").forEach((inp) => {
    inp.oninput = () => { updateMixLabels(); $("follow-stage").checked = false; sendTraffic({ mix: currentMix() }); };
  });

  // rewards
  const rw = $("rewards");
  rw.innerHTML = "";
  for (const spec of REWARD_SPECS) {
    const row = document.createElement("div");
    row.className = "rw";
    const tog = spec.toggle ? `<input type="checkbox" id="rwt-${spec.key}" title="enabled">` : "";
    row.innerHTML = `<span class="name">${tog}${spec.label}</span>` +
      `<input type="range" id="rw-${spec.key}" min="${spec.min}" max="${spec.max}" step="${spec.step}">` +
      `<span class="num" id="rwv-${spec.key}"></span>`;
    rw.appendChild(row);
    row.querySelector(`#rw-${spec.key}`).oninput = (e) => {
      const val = Number(e.target.value);
      $(`rwv-${spec.key}`).textContent = fmtWeight(val);
      sendReward({ [spec.key]: val });
    };
    if (spec.toggle) {
      row.querySelector(`#rwt-${spec.key}`).onchange = (e) => sendReward({ [spec.toggle]: e.target.checked });
    }
  }

  // training
  $("btn-train-start").onclick = () => api("/api/train/start", {});
  $("btn-train-pause").onclick = () => {
    const paused = S.status && S.status.training && S.status.training.state === "paused";
    api(paused ? "/api/train/resume" : "/api/train/pause", {});
  };
  $("btn-train-reset").onclick = () => {
    if (confirm("Reset training? This stops the trainer and clears progress (saved checkpoints are kept).")) {
      S.metrics = []; S.chartsDirty = true;
      api("/api/train/reset", {});
    }
  };
  const restartFor = (patch, revert) => {
    if (confirm("Changing this requires restarting training from scratch. Continue?")) {
      S.metrics = []; S.chartsDirty = true;
      api("/api/train/restart", patch);
    } else {
      revert();
    }
  };
  $("policy-mode").onchange = (e) => {
    const prev = (S.status && S.status.training && S.status.training.policy_mode) || S.init.policy_mode || "shared";
    restartFor({ policy_mode: e.target.value }, () => { e.target.value = prev; });
  };
  $("mappo").onchange = (e) => restartFor({ mappo: e.target.checked }, () => { e.target.checked = !e.target.checked; });
  $("curriculum").onchange = (e) => api("/api/train/curriculum", { enabled: e.target.checked });

  // checkpoints
  $("btn-save").onclick = async () => {
    const r = await api("/api/checkpoint/save", {});
    if (r && r.message) logEvent(r.message);
  };
  $("btn-load").onclick = async () => {
    const name = $("ckpt-list").value;
    if (!name) return;
    const r = await api("/api/checkpoint/load", { name });
    if (r && r.message) logEvent(r.message);
  };
}

function fmtWeight(v) { return Math.abs(v) < 0.1 && v !== 0 ? v.toFixed(3) : v.toFixed(2); }

function markSpeed(sp) {
  document.querySelectorAll("#speed-seg button").forEach((b) => b.classList.toggle("on", Number(b.dataset.speed) === Number(sp)));
}

function currentMix() {
  const out = {};
  S.types.forEach((t, i) => { out[t.name] = Number($(`mix-${i}`).value); });
  return out;
}

function updateMixLabels() {
  const m = currentMix();
  const total = Object.values(m).reduce((a, b) => a + b, 0) || 1;
  S.types.forEach((t, i) => { $(`mixpct-${i}`).textContent = `${((100 * m[t.name]) / total).toFixed(0)}%`; });
}

function syncControls() {
  const i = S.init;
  markSpeed(i.viewer.speed);
  $("viewer-policy").value = i.viewer.policy;
  $("greedy").checked = i.viewer.greedy;
  $("follow-stage").checked = i.viewer.follow_stage;
  const perMin = Math.round(i.traffic.arrival_rate * 4 * 60);
  $("arrival").value = perMin;
  $("arrival-val").textContent = `${perMin} veh/min`;
  $("maxactive").value = i.traffic.max_active;
  $("maxactive-val").textContent = i.traffic.max_active;
  S.types.forEach((t, k) => { $(`mix-${k}`).value = Math.round(100 * t.share); });
  updateMixLabels();
  for (const spec of REWARD_SPECS) {
    const v = i.reward_weights[spec.key];
    if (v === undefined) continue;
    $(`rw-${spec.key}`).value = v;
    $(`rwv-${spec.key}`).textContent = fmtWeight(Number(v));
    if (spec.toggle) $(`rwt-${spec.key}`).checked = !!i.reward_weights[spec.toggle];
  }
  if (i.policy_mode) $("policy-mode").value = i.policy_mode;
  if (i.mappo !== undefined) $("mappo").checked = !!i.mappo;
  if (i.curriculum !== undefined) $("curriculum").checked = !!i.curriculum;
}

function updateCheckpointList(list) {
  const sel = $("ckpt-list");
  const key = list.join("|");
  if (sel.dataset.key === key) return;
  const prev = sel.value;
  sel.innerHTML = list.length ? list.map((n) => `<option>${n}</option>`).join("") : "<option value=''>no checkpoints yet</option>";
  if (list.includes(prev)) sel.value = prev;
  sel.dataset.key = key;
}

// ---------------------------------------------------------------------------
// Charts (Chart.js). Palette validated for the dark panel surface (#181c22).
// ---------------------------------------------------------------------------
const C = {
  ink: "#c3c2b7", muted: "#8d96a3", grid: "#2a3038", axis: "#3a404a", surface: "#181c22",
  series: ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"],
};
// Travel time per type: hues chosen to echo each type's canvas colour; order validated
// (adjacent CVD 6.5 -> point styles provide the secondary encoding).
const TYPE_SERIES = [
  { name: "car", color: "#3987e5", point: "circle" },
  { name: "motorcycle", color: "#d95926", point: "rect" },
  { name: "rickshaw", color: "#199e70", point: "triangle" },
  { name: "bus", color: "#e66767", point: "rectRot" },
  { name: "cng", color: "#008300", point: "crossRot" },
  { name: "truck", color: "#c98500", point: "star" },
];
// Reward breakdown: 8 slots in validated order; rarely-used terms fold into "other".
const BREAKDOWN = [
  { key: "progress", label: "Progress" }, { key: "arrival", label: "Arrival" },
  { key: "time", label: "Time" }, { key: "near_miss", label: "Near miss" },
  { key: "collision", label: "Collision" }, { key: "offroad", label: "Off-road" },
  { key: "timeout", label: "Timeout" }, { key: "other", label: "Other (wrong side, coop, smoothness)" },
];

const charts = {};

function baseOptions(yTitle, extra = {}) {
  return {
    animation: false,
    responsive: true,
    maintainAspectRatio: false,
    parsing: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false, labels: { color: C.ink, boxWidth: 10, boxHeight: 10, usePointStyle: true } },
      tooltip: {
        backgroundColor: "rgba(16,19,23,0.95)", borderColor: C.axis, borderWidth: 1,
        titleColor: C.ink, bodyColor: C.ink,
        callbacks: { title: (items) => items.length ? `${fmtInt(Math.round(items[0].parsed.x))} env steps` : "" },
      },
    },
    scales: {
      x: {
        type: "linear", title: { display: true, text: "environment steps", color: C.muted },
        ticks: { color: C.muted, callback: (v) => fmtInt(v), maxTicksLimit: 6 },
        grid: { color: C.grid }, border: { color: C.axis },
      },
      y: {
        title: { display: !!yTitle, text: yTitle, color: C.muted },
        ticks: { color: C.muted, maxTicksLimit: 6 }, grid: { color: C.grid }, border: { color: C.axis },
        ...extra,
      },
    },
  };
}

function line(label, color, extra = {}) {
  return { label, data: [], borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: 0,
    pointHoverRadius: 4, tension: 0.15, spanGaps: true, ...extra };
}

// Small plugin: direct labels at the end of each line (text in ink, not series colour).
// Attached only to the charts that want it.
const endLabels = {
  id: "endLabels",
  afterDatasetsDraw(chart) {
    const { ctx: c } = chart;
    c.save();
    c.font = "11px -apple-system, Segoe UI, sans-serif";
    c.fillStyle = C.ink;
    c.textAlign = "right";
    chart.data.datasets.forEach((ds, i) => {
      const meta = chart.getDatasetMeta(i);
      if (!meta.visible || !meta.data.length) return;
      const p = meta.data[meta.data.length - 1];
      if (!p || isNaN(p.y)) return;
      c.fillText(ds.label, p.x - 4, p.y - 7);
    });
    c.restore();
  },
};

// Dashed vertical marks where the curriculum stage changes, labelled with the new stage.
const stageMarks = {
  id: "stageMarks",
  beforeDatasetsDraw(chart) {
    const marks = S.stageMarks || [];
    if (!marks.length) return;
    const { ctx: c, chartArea: a, scales: { x } } = chart;
    c.save();
    c.strokeStyle = "#4a515c";
    c.fillStyle = C.muted;
    c.setLineDash([4, 4]);
    c.lineWidth = 1;
    c.font = "10px -apple-system, Segoe UI, sans-serif";
    c.textAlign = "left";
    for (const m of marks) {
      const px = x.getPixelForValue(m.x);
      if (px < a.left || px > a.right) continue;
      c.beginPath(); c.moveTo(px, a.top); c.lineTo(px, a.bottom); c.stroke();
      c.fillText(m.name, px + 3, a.top + 10);
    }
    c.restore();
  },
};

function buildCharts() {
  if (typeof Chart === "undefined") return;
  Chart.register(stageMarks);
  Chart.defaults.font.family = "-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  Chart.defaults.color = C.muted;

  charts.reward = new Chart($("ch-reward"), { type: "line",
    data: { datasets: [line("Mean episode reward", C.series[0])] }, options: baseOptions("reward per vehicle") });
  charts.throughput = new Chart($("ch-throughput"), { type: "line",
    data: { datasets: [line("Throughput", C.series[0])] }, options: baseOptions("vehicles / min", { beginAtZero: true }) });
  const travelOpts = baseOptions("seconds", { beginAtZero: true });
  travelOpts.plugins.legend.display = true;
  charts.travel = new Chart($("ch-travel"), { type: "line",
    data: { datasets: TYPE_SERIES.map((t) => line(typeLabel(t.name), t.color,
      { pointStyle: t.point, pointRadius: 3, pointBorderWidth: 1.5, pointBorderColor: t.color })) },
    options: travelOpts });
  charts.collisions = new Chart($("ch-collisions"), { type: "line",
    data: { datasets: [line("Collisions per trip", C.series[0])] }, options: baseOptions("per trip", { beginAtZero: true }) });
  const succOpts = baseOptions("rate", { min: 0, max: 1 });
  succOpts.plugins.legend.display = true;
  charts.success = new Chart($("ch-success"), { type: "line", plugins: [endLabels],
    data: { datasets: [line("Success", C.series[0]), line("Timeout", C.series[1]),
      line("Left route", C.series[2])] }, options: succOpts });
  const bdOpts = baseOptions("reward per trip");
  bdOpts.plugins.legend.display = true;
  bdOpts.scales.x.stacked = true;
  bdOpts.scales.y.stacked = true;
  bdOpts.scales.x.offset = false;
  charts.breakdown = new Chart($("ch-breakdown"), { type: "bar",
    data: { datasets: BREAKDOWN.map((b, i) => ({ label: b.label, data: [], backgroundColor: C.series[i],
      borderColor: C.surface, borderWidth: 1, barPercentage: 1.0, categoryPercentage: 1.0 })) },
    options: bdOpts });

  // Entropy and value loss have different scales: two small panels instead of a dual axis.
  const card = $("ch-health").parentElement;
  card.querySelector("canvas").remove();
  const twin = document.createElement("div");
  twin.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px;flex:1;min-height:0";
  twin.innerHTML = '<div style="position:relative;min-height:0;min-width:0"><canvas id="ch-entropy"></canvas></div>' +
    '<div style="position:relative;min-height:0;min-width:0"><canvas id="ch-vloss"></canvas></div>';
  card.appendChild(twin);
  const eo = baseOptions("policy entropy");
  const vo = baseOptions("value loss", { type: "logarithmic" });
  charts.entropy = new Chart($("ch-entropy"), { type: "line", data: { datasets: [line("Entropy", C.series[0])] }, options: eo });
  charts.vloss = new Chart($("ch-vloss"), { type: "line", data: { datasets: [line("Value loss", C.series[0])] }, options: vo });
}

function onMetrics(msg) {
  if (msg.reset) S.metrics = [];
  S.metrics.push(...msg.rows);
  S.chartsDirty = true;
}

const valid = (v) => v !== null && v !== undefined && !Number.isNaN(v);

// Weighted moving average: each point averages the most recent rows holding at least
// `W` units of weight (e.g. ~150 completed trips). The window restarts when the
// curriculum stage changes, so stage jumps stay visible instead of being blurred.
function smooth(rows, valueFn, weightFn, W) {
  const out = new Array(rows.length).fill(null);
  let j = 0, sv = 0, sw = 0;
  for (let i = 0; i < rows.length; i++) {
    if (i > 0 && rows[i].stage !== rows[i - 1].stage) { j = i; sv = 0; sw = 0; }
    const v = valueFn(rows[i]), w = weightFn(rows[i]);
    if (valid(v) && w > 0) { sv += v * w; sw += w; }
    while (j < i) {
      const vj = valueFn(rows[j]), wj = weightFn(rows[j]);
      if (!valid(vj) || wj <= 0) { j++; continue; }
      if (sw - wj < W) break;
      sv -= vj * wj; sw -= wj; j++;
    }
    out[i] = sw > 0 ? sv / sw : null;
  }
  return out;
}

// Keep at most `maxPts` evenly spaced points (always including the latest).
function thin(rows, ys, maxPts) {
  const n = rows.length;
  const step = Math.max(1, Math.ceil(n / maxPts));
  const out = [];
  for (let i = (n - 1) % step; i < n; i += step) out.push({ x: rows[i].env_steps, y: ys[i] });
  return out;
}

const TRIP_WINDOW = 150;
const byTrips = (r) => r.trips || 0;
const byUpdate = () => 1;

function updateCharts() {
  if (!S.chartsDirty || !charts.reward) return;
  S.chartsDirty = false;
  const rows = S.metrics;
  S.stageMarks = [];
  for (let i = 1; i < rows.length; i++) {
    if (rows[i].stage !== rows[i - 1].stage) S.stageMarks.push({ x: rows[i].env_steps, name: rows[i].stage });
  }
  const tripSeries = (fn, pts = 400) => thin(rows, smooth(rows, fn, byTrips, TRIP_WINDOW), pts);
  const updSeries = (fn, k, pts = 400) => thin(rows, smooth(rows, fn, byUpdate, k), pts);

  charts.reward.data.datasets[0].data = tripSeries((r) => r.mean_trip_reward);
  charts.throughput.data.datasets[0].data = updSeries((r) => r.throughput, 10);
  charts.travel.data.datasets.forEach((ds, i) => {
    const name = TYPE_SERIES[i].name;
    ds.data = tripSeries((r) => r.travel_time && r.travel_time[name], 120);
  });
  charts.collisions.data.datasets[0].data = tripSeries((r) => r.collisions_per_trip);
  charts.success.data.datasets[0].data = tripSeries((r) => r.success_rate);
  charts.success.data.datasets[1].data = tripSeries((r) => r.timeout_rate);
  charts.success.data.datasets[2].data = tripSeries((r) => r.lost_rate);
  charts.breakdown.data.datasets.forEach((ds, i) => {
    const key = BREAKDOWN[i].key;
    ds.data = tripSeries((r) => {
      const c = r.reward_components;
      if (!c) return null;
      return key === "other" ? (c.wrong_side || 0) + (c.coop || 0) + (c.smoothness || 0) : c[key];
    }, 60);
  });
  charts.entropy.data.datasets[0].data = updSeries((r) => r.entropy, 5);
  charts.vloss.data.datasets[0].data = updSeries((r) => (r.value_loss > 0 ? r.value_loss : null), 5);
  for (const ch of Object.values(charts)) ch.update("none");
}

// ---------------------------------------------------------------------------
buildCharts();
setInterval(updateCharts, 2500);
requestAnimationFrame(render);
connect();
