# Warehouse AI Simulation

A digital twin combining NVIDIA Isaac Sim 5.1, Claude AI, and a Streamlit live dashboard.

4 Nova Carter robots autonomously execute pick-jobs dispatched by a nearest-robot assignment engine, plan collision-free routes around racks and dynamic peer positions using A*, and can be controlled via natural language chat or point-and-click sidebar buttons. Claude monitors the warehouse, answers questions, and issues structured commands directly to the simulation.

---

## Features

| # | Feature | Description |
|---|---|---|
| 1 | **Live 2D map** | Top-down Plotly map — racks, obstacles, drop-off zones, robot positions, waypoints, fading path trails |
| 2 | **A\* path planning** | Robots navigate obstacle-free routes using A\* on a 0.4 m occupancy grid; peer positions are live dynamic obstacles included in every plan |
| 3 | **Task queue** | Pick jobs auto-generated every 6 s; assigned to the nearest idle robot by the central Dispatcher every ~1 s |
| 4 | **Collision avoidance** | Priority-based proximity braking + dynamic obstacle routing; paths replan every ~1.5 s with current peer positions; wider detour on sustained block |
| 5 | **Telemetry** | Per-robot battery, distance travelled, idle time; fleet totals |
| 6 | **NL commands** | Claude tool-use pipeline: type `"send robot_2 to Shelf_B"` → sim executes within 2 s |
| 7 | **Anomaly detection** | Stuck / low battery / critical battery / long-block alerts with map markers and banners |
| 8 | **Analytics charts** | Time-series plots: tasks done, battery, distance, blocked events; fleet summary metrics |
| 9 | **Path trails** | Each robot leaves a fading colour trail on the map showing recent movement |
| 10 | **Sidebar controls** | Point-and-click pause/resume/send per robot; one-click Pause All / Resume All; task adder form |
| 11 | **Export CSV** | Download full telemetry history as a CSV file from the Analytics tab |
| 12 | **Sim speed control** | Sidebar slider: 0.25× slow-mo to 4× fast-forward; changes take effect within ~2 s |
| 13 | **Zone assignment** | Lock robots to Zone A (left aisle) or Zone B (right aisle); toggle per robot from sidebar |
| 14 | **Auto-charge** | Robot auto-returns home when battery ≤ 15%; task returned to queue; resumes at 80% |
| 15 | **Task history** | Full session log of completed tasks — robot, source, drop-off, time — in Analytics tab |
| 16 | **Dwell heatmap** | Density contour map of where robots spend the most time — spots bottlenecks instantly |
| 17 | **Efficiency leaderboard** | Per-robot ranking: tasks/hr, utilization %, dist per task, composite score — updates live |
| 18 | **Shift report** | One-click Claude-generated handover report: performance, anomalies, recommendations; downloadable as `.md` |
| 19 | **Task priority** | High / Medium / Low priority per task; robots always claim highest-priority first |
| 20 | **Robot recall** | 🏠 Recall All button — sends every robot home instantly, returns active tasks to queue |
| 21 | **Predictive battery ETA** | "Charge ETA" column in robot table — minutes until auto-charge triggers; ⚠️/🚨 warnings |
| 22 | **Live throughput gauge** | Speedometer in Live View showing fleet tasks/hour (rolling 60 s window); colour zones red/yellow/green |
| 23 | **Smart task relay** | When a robot auto-charges or is redirected, its task is instantly handed to the nearest idle robot |
| 24 | **Relay log** | 🔄 Relay events shown in Command Log panel; leaderboard tracks relays given/received per robot |
| 25 | **Flicker-free live charts** | All Plotly charts update via `Plotly.react()` in self-contained iframes served by a background HTTP server — no DOM remount, no blink |
| 26 | **Nearest-robot dispatching** | Central Dispatcher assigns each task to the idle robot with the shortest distance to the source; zone-aware |
| 27 | **Maintenance model** | After every 5 tasks or 150 m driven a robot auto-parks at home for a 30 s service cooldown; battery recharges during service; dashboard shows live countdown and progress toward next service |
| 28 | **Task deadlines** | Every task gets a TTL (high: 90 s / medium: 180 s / low: 300 s); overdue tasks auto-escalate priority (low→medium→high); dashboard shows live countdown and flags overdue tasks with ⏰ |

---

## Architecture

```
Isaac Sim 5.1
  └── 4 Nova Carter robots (TaskFollower state machine + A* GridPlanner)
  └── CommandProcessor   ← reads commands.json every ~2 s
  └── AnomalyDetector    ← runs in export thread
  └── _task_generator    ← tops up queue + escalates overdue tasks every 6 s
        ↓ writes every 1 s
simulation_state.json    (robots, waypoints, tasks, anomalies, command_log)
commands.json            (pending commands from dashboard)
tasks.json               (full task queue with deadlines)
heatmap_data.json        (accumulated XY samples for heatmap iframe)
analytics_data.json      (time-series data for analytics iframe)
        ↓ reads
Streamlit Dashboard  (localhost:8501)
  ├── Background HTTP server (localhost:8765)
  │     ├── /          → live map iframe (Plotly.js + setInterval)
  │     ├── /heatmap   → dwell heatmap iframe
  │     ├── /analytics → 4-chart analytics iframe
  │     ├── /state.json
  │     ├── /heatmap_data.json
  │     └── /analytics_data.json
  └── Claude API (claude-haiku-4-5-20251001, tool use)
```

---

## Project Files

| File | Description |
|---|---|
| `isaac_sim_warehouse.py` | Isaac Sim 5.1 script — warehouse scene, 4 robots, A\* path planning, task queue, collision avoidance, maintenance model, task deadlines, anomaly detection, command processor |
| `streamlit_app.py` | Live dashboard — flicker-free iframe charts, robot table, sidebar controls, Claude chat, CSV export, task history |
| `ai_assistant.py` | Optional CLI chatbot — answers warehouse questions via Claude API |
| `robot_simulator.py` | Standalone mock — runs without Isaac Sim, produces compatible JSON output |
| `simulation_state.json` | Live state written by the sim every second |
| `commands.json` | Command inbox written by dashboard, consumed by sim |
| `tasks.json` | Full pick-task queue with deadlines (persisted) |
| `heatmap_data.json` | Accumulated robot XY positions for the heatmap iframe |
| `analytics_data.json` | Time-series telemetry for the analytics iframe |
| `sim_speed.json` | Speed multiplier written by dashboard, read by sim every ~2 s |
| `zone_config.json` | Zone assignment config written by dashboard, read by sim every ~2 s |
| `requirements.txt` | Python dependencies |

---

## Requirements

### Hardware
- NVIDIA GPU (RTX recommended for Isaac Sim)

### Software
- NVIDIA Isaac Sim 5.1 installed at `~/isaacsim_5_1/`
- Omniverse Nucleus running (for robot USD assets)
- Python 3.10+
- Anthropic API key

---

## Setup

### 1. Install Python dependencies

```bash
cd ~/ClaudeCode/WarehouseAI\ Sim
pip3 install -r requirements.txt
```

### 2. Set your Anthropic API key

```bash
export ANTHROPIC_API_KEY=your-api-key-here
```

Add to `~/.bashrc` to make it permanent.

---

## Running

**3 steps in order.**

---

### Step 1 — Start Omniverse Launcher (background, once)

Open the **NVIDIA Omniverse Launcher** from your desktop or applications menu and leave it running.

**Why:** Isaac Sim downloads robot USD assets (Nova Carter model) from Nucleus. Without it, Isaac Sim hangs on the first run. After the asset is cached locally you still need the Launcher running because Isaac Sim connects to it at startup.

> If the Launcher is already running from a previous session, skip this step.

---

### Step 2 — Start Isaac Sim (Terminal 1)

```bash
cd ~/isaacsim_5_1
./python.sh ~/ClaudeCode/WarehouseAI\ Sim/isaac_sim_warehouse.py
```

**Why `./python.sh` instead of `python3`:** Isaac Sim ships its own Python interpreter with all `isaacsim.*` packages pre-installed. The system `python3` will crash with `ModuleNotFoundError`.

**What happens on startup:**
- Warehouse floor, 2 rack rows, pillars, crates, and drop-off pads are created
- A\* occupancy grid is built from all scene objects (logged to console: `[planner] grid 31×41 cells`)
- 4 Nova Carter robots spawn at their home positions (Home_1 … Home_4)
- Task queue is seeded with 4 pick jobs (each with a deadline)
- `simulation_state.json` is written every second

**Click Play (▶) in the Isaac Sim viewport** to start physics. The robots will not move until you press Play.

> The first run takes 1–3 min while Nucleus downloads the Nova Carter asset. Subsequent runs are fast.

---

### Step 3 — Start the Streamlit Dashboard (Terminal 2)

```bash
export ANTHROPIC_API_KEY=your-key-here
cd ~/ClaudeCode/WarehouseAI\ Sim
streamlit run streamlit_app.py
```

Open **`http://localhost:8501`** in your browser.

The dashboard also starts a lightweight HTTP server on `localhost:8765` that serves the live chart iframes. This happens automatically — no extra step needed.

---

### Alternative — run without Isaac Sim (mock mode)

```bash
# Terminal 1 — mock sim (no Isaac Sim required)
python3 robot_simulator.py

# Terminal 2 — dashboard
export ANTHROPIC_API_KEY=your-key-here
streamlit run streamlit_app.py
```

`robot_simulator.py` writes the same `simulation_state.json` format. The full dashboard works identically. Speed control and sidebar commands are not executed (the mock ignores `commands.json`), but everything else — map, charts, chat, analytics — is functional for demos and development.

---

## Dashboard Overview

### Live View tab
- **2D map** — live robot positions inside a flicker-free iframe; colour-coded path trails; purple border for robots in maintenance
- **Fleet throughput gauge** — speedometer showing current tasks/hour (rolling 60 s); red < 12, yellow 12–26, green > 26
- **Robot table** — state, target, task, battery, Charge ETA, **Service** (maintenance countdown / progress), distance, idle time per robot
- **Task queue** — pending / assigned / done / **⏰ overdue** counts; per-task **Deadline** countdown; ⏰ prefix on overdue rows
- **Claude chat** — natural language commands and questions
- **Command log** — last 8 commands with success/fail; relay events shown separately with 🔄 icon

### Analytics tab
- **Dwell heatmap** — full-width density contour map (iframe, flicker-free) showing where robots spend the most time; clear button to reset
- **4 time-series charts** — tasks done, battery level, distance travelled, blocked events (iframe, all robots overlaid)
- **Fleet summary metrics** — totals since session start
- **Efficiency leaderboard** — robots ranked 🥇🥈🥉 by composite score; includes relay counts
- **Shift report** — click "Generate Shift Report" → Claude writes a structured markdown handover report; download as `.md`
- **Export CSV** — download all telemetry history for offline analysis
- **Task history table** — full session log of every completed task (newest first)

### Sidebar
- **Pause All / Resume All** — fleet-wide controls
- **Per-robot controls** — individual pause ⏸, resume ▶, and "Send to…" waypoint dropdown
- **Add Task form** — pick source rack, drop-off zone, and priority; submit to inject a task
- **🏠 Recall All** — sends every robot home immediately, returns tasks to queue
- **Zone Assignment** — toggle zones on/off; assign robots to Zone A (left aisle) or Zone B (right aisle)
- **Sim Speed** — slider: 🐢 0.25× slow-mo · ▶ 1× normal · 🚀 4× fast-forward

---

## A\* Path Planning

Each robot computes an obstacle-free route to its target using A\* on a 2D occupancy grid. Peer robot positions are treated as **dynamic obstacles** in every plan — robots route around each other proactively, not just after a collision is imminent.

| Parameter | Value |
|---|---|
| Grid resolution | 0.4 m / cell (31 × 41 cells) |
| Static obstacle inflation | 0.4 m around each object boundary |
| Peer exclusion zone (normal) | 3 × 3 cells (0.8 m clearance per peer) |
| Peer exclusion zone (escape) | 5 × 5 cells (1.6 m clearance) — wider detour when sustained block detected |
| Movement directions | 8-directional (cardinal + diagonal) |
| Path smoothing | Line-of-sight pruning — removes intermediate points the robot can see past directly |
| Replan interval | Every 45 frames (~1.5 s) — refreshes peer positions in the plan while moving |

**How it works:**
1. On startup, all `scene_objects` (racks, pillars, barriers, crates, dock boxes) are added to the static grid, inflated by the robot radius so the robot always has clearance
2. When a robot gets a new target (new task, relay, operator command, charge-home), A\* runs from current position to the target waypoint, with all active peer positions added as temporary 3×3 cell blobs
3. While following a path, the robot replans every ~1.5 s so it reacts to peers that have moved since the last plan — preventing head-on approaches before they become blocks
4. If the robot is still blocked for more than `ESCAPE_FRAMES` (~4 s), it replans again with a larger 5×5 peer exclusion zone, forcing A\* to find a wider detour around the blocker

---

## Task Dispatching

Tasks are assigned by a central `Dispatcher` that runs every 30 simulation frames (~1 s). Robots no longer poll the queue themselves — they wait idle at home until the dispatcher pushes a task to them.

**Assignment algorithm (greedy, per tick):**
1. Collect all pending tasks, sorted by priority (high → medium → low) then FIFO within each priority
2. Collect all idle, unpaused robots
3. For each task in order:
   - Filter robots by zone assignment (if zones are enabled); fall back to all idle robots if none match
   - Pick the robot with the smallest Euclidean distance to the task's source waypoint
   - Atomically claim the task for that robot (`claim_specific`) — race-safe against relay and operator commands
   - Set the robot's state to `PICKING` directly; it plans its A\* route on the next `advance()` call
4. Repeat until no tasks or no idle robots remain

---

## Warehouse Layout

```
Y
+7 ┌──────────────────────────────────────┐
   │  [rack][rack][rack][rack][rack]       │  ← left aisle (y ≈ +5.5)
+3 │  ·  ·  ·  · Rack_A1 Shelf_A Rack_A2 │  ← robot 1/3 corridor
   │  Home_1  Home_3   DropOff_A          │
 0 │  ──────────────────────────────────  │  ← centre
   │  Home_2  Home_4   DropOff_B          │
-3 │  ·  ·  ·  · Rack_B1 Shelf_B Rack_B2 │  ← robot 2/4 corridor
   │  [rack][rack][rack][rack][rack]       │  ← right aisle (y ≈ -5.5)
-7 └──────────────────────────────────────┘
   0                                      10  X
```

### Waypoints

| Name | Position (x, y) | Purpose |
|---|---|---|
| Home_1 … Home_4 | (0, ±0.7 / ±2.0) | Robot home / charge / service positions |
| Rack_A1, Rack_A2 | (2, 3) / (8.5, 3) | Left aisle rack access |
| Shelf_A | (5.5, 3) | Left aisle mid-pick |
| Rack_B1, Rack_B2 | (2, -3) / (8.5, -3) | Right aisle rack access |
| Shelf_B | (5.5, -3) | Right aisle mid-pick |
| DropOff_A / B | (1.5, ±1.0) | Delivery drop-off zones |

---

## Robot State Machine

```
idle ──(task claimed)──► picking ──(at source)──► delivering ──(at drop-off)──► returning
 ▲                           │                         │                              │
 │                           └──────(battery ≤ 15%)────┴──────────────────────────────┤
 │                                        ↓                                           │
 │                                   charging  ──(battery ≥ 80%)──────────────────────┤
 │                                                                                    │
 └──────────────────────────────────── (maintenance expires) ◄── maintenance ◄────────┘
                                                                  (wear threshold hit)

manual      — operator override (send_to command); returns home on arrival
paused      — frozen by operator; resumes on resume command
charging    — auto-triggered at ≤ 15% battery; task returned/relayed; resumes at 80%
maintenance — auto-triggered after 5 tasks or 150 m; 30 s cooldown at home; battery charges
```

Each state transition clears the current A\* path so the robot replans to its new target on the next step.

Maintenance robots are invisible to the Dispatcher (not assigned new tasks) and to the proximity-avoidance system (parked at home, don't block moving peers).

---

## Maintenance Model

Every robot accumulates two wear counters that reset after each service:

| Counter | Threshold | Reset on |
|---|---|---|
| `tasks_since_maint` | 5 tasks | Service complete |
| `dist_since_maint` | 150 m | Service complete |

When either threshold is reached, `maintenance_due` is set. The robot finishes its current trip (delivering → returning → home) then enters **maintenance** instead of idle. It parks at its home waypoint for `MAINT_COOLDOWN_S = 30 s`, recharges at the normal charge rate, then returns to **idle**.

**Dashboard indicators:**
- **Service** column in the robot table shows:
  - `🔧 28s` — live countdown while in maintenance
  - `🔧 due` — threshold hit, waiting to return home
  - `3t / 87m` — current progress toward next service (tasks since last / distance since last)
- **🔧 Maintenance** metric in the Overview panel
- **Purple border** on the robot dot in the live map

---

## Task Deadlines

Each task is created with a deadline based on its priority:

| Priority | TTL | Escalation |
|---|---|---|
| High | 90 s | Flagged ⏰ overdue if still active |
| Medium | 180 s | Escalated to **high** (new 90 s deadline) |
| Low | 300 s | Escalated to **medium** (new 180 s deadline) |

Escalation runs every 6 s inside `_task_generator`. A low-priority task that lingers escalates → medium → high over two cycles before being permanently flagged overdue. Escalated tasks jump ahead of lower-priority peers at the next dispatcher tick.

**Dashboard indicators:**
- **Deadline** column in the Recent Tasks table:
  - `2m 34s` — time remaining for an active task
  - `⏰ overdue` — past deadline and still pending/assigned
  - `✅` — completed (deadline no longer relevant)
- Overdue tasks also get a `⏰` prefix in the **Status** column
- **⏰ Overdue** metric in the Overview panel

---

## Natural Language Commands

Type commands in the chat panel. Claude uses tool-calling to parse them into structured JSON written to `commands.json` and executed by the sim within ~2 s.

| Example | What happens |
|---|---|
| `send robot_1 to Rack_A2` | Robot 1 drops its task (relays if possible) and heads to Rack_A2 via A\* |
| `pause robot_3` | Robot 3 freezes |
| `pause all robots` | All 4 robots stop |
| `resume all robots` | All 4 robots resume |
| `add a task from Shelf_A to DropOff_B` | New pick job added to queue with a 180 s deadline |
| `add a high priority task from Rack_A1 to DropOff_A` | High-priority task with 90 s deadline; claimed before any medium/low |
| `cancel task T0003` | Pending task cancelled |
| `recall all robots` | All robots head home, tasks returned to queue |
| `which robot has the most tasks done?` | Claude answers, no command issued |
| `what anomalies are active?` | Claude reports from live state |

**Quick reference**

```
# Questions
which robot has the most tasks done?
what is the battery level of each robot?
are any robots blocked right now?
which tasks are overdue?

# Move
send robot_1 to Rack_A2

# Stop / start
pause all robots
resume all robots

# Add work
add a task from Shelf_A to DropOff_B
add a high priority task from Rack_B1 to DropOff_A

# Diagnose
which robot should I charge first?
which robot is closest to Shelf_B right now?
```

---

## Anomaly Detection

| Anomaly | Trigger | Level |
|---|---|---|
| **Stuck** | Robot position unchanged > 0.05 m for 12 s (while not idle / paused / in maintenance) | Error |
| **Low battery** | Battery ≤ 20% | Warning |
| **Critical battery** | Battery ≤ 10% | Error |
| **Long block** | Continuously blocked by another robot for > 8 s | Warning |

Anomalies appear as banners at the top of the Live View tab. Affected robots show a **circle-X** marker on the map. Anomalies auto-resolve when the condition clears.

---

## Telemetry

| Field | Description |
|---|---|
| `battery` | Percent (0–100). Drains 0.05%/s moving, 0.01%/s idle, charges 0.20%/s at home or in maintenance |
| `dist_m` | Total metres travelled since start |
| `idle_s` | Total seconds spent idle or blocked |
| `uptime_s` | Seconds since simulation start |
| `tasks_done` | Number of completed pick jobs |
| `tasks_since_maint` | Tasks completed since last maintenance service |
| `dist_since_maint` | Metres driven since last maintenance service |
| `maintenance_due` | Whether wear thresholds have been reached |
| `maint_cooldown_s` | Seconds remaining in current service cooldown (0 when not in maintenance) |

---

## Efficiency Leaderboard

Robots are ranked every second using live telemetry:

| Metric | Formula | Weight |
|---|---|---|
| **Tasks / hr** | tasks_done ÷ (uptime_s ÷ 3600) | 50% |
| **Utilization %** | (1 − idle_s ÷ uptime_s) × 100 | 30% |
| **Dist / task (m)** | dist_m ÷ tasks_done (lower = better) | 20% |

Composite score normalised to 0–100. Robots ranked 🥇🥈🥉.

---

## Smart Task Relay

When a robot can no longer continue its task, the sim hands it off immediately rather than re-queuing.

| Trigger | Action |
|---|---|
| Battery ≤ 15% (auto-charge) | Scan idle peers → pick nearest with battery > 25% → hand task directly |
| Operator `send_to` override | Same scan — redirected robot's task goes to nearest idle peer |
| `recall` command | No relay possible (all going home); tasks returned to queue |

Relay events appear in the Command Log (🔄 icon) and are tracked in the leaderboard (Relays given / Relays recv).

Note: maintenance transitions do **not** trigger a relay — robots finish their current delivery before parking, so tasks are never interrupted by a scheduled service.

---

## Flicker-Free Live Charts

All Plotly charts update without blinking by running in self-contained iframes served from a background HTTP server (`localhost:8765`).

| Chart | URL | Update interval |
|---|---|---|
| Live warehouse map | `/` | 1 s |
| Dwell heatmap | `/heatmap` | 2 s |
| 4 analytics charts | `/analytics` | 1 s |

Each iframe loads once and runs its own `setInterval` loop in JavaScript, calling `Plotly.react()` in-place. Streamlit's `@st.fragment` re-renders never touch the iframe DOM, so there is no canvas flash.

---

## simulation_state.json Format

```json
{
  "robots": [
    {
      "id": "robot_1",
      "position": [3.2, 2.8, 0.0],
      "status": "picking",
      "target": "Shelf_A",
      "task": "T0002",
      "tasks_done": 3,
      "blocked": false,
      "battery": 87.4,
      "dist_m": 42.1,
      "idle_s": 18.0,
      "uptime_s": 120.0,
      "maintenance_due": false,
      "maint_cooldown_s": 0.0,
      "tasks_since_maint": 2,
      "dist_since_maint": 61.3
    }
  ],
  "waypoints": { "Home_1": [0.0, 2.0], "Shelf_A": [5.5, 3.0] },
  "tasks": {
    "pending": 1, "assigned": 3, "done": 12, "overdue": 0,
    "recent": [{
      "id": "T0012", "status": "assigned", "priority": "high",
      "source": "Rack_A1", "dropoff": "DropOff_A",
      "created_at": 1700000000.0, "deadline": 1700000090.0,
      "overdue": false, "completed_at": null
    }]
  },
  "anomalies": [
    { "robot": "robot_3", "type": "low_battery", "message": "robot_3 battery low: 18%", "level": "warning", "resolved": false }
  ],
  "command_log": [{ "type": "pause", "robot": "all", "result": "ok" }],
  "scene_objects": [{ "id": "RackL0_SB", "type": "obstacle", "position": [1.55, 5.5, 0.55], "scale": [1.5, 0.7, 0.05] }],
  "zones": { "enabled": true, "assignments": { "robot_1": "A", "robot_2": "B" } }
}
```

---

## Tunable Constants

All thresholds are single-line constants at the top of `isaac_sim_warehouse.py`:

| Constant | Default | Effect |
|---|---|---|
| `MAINT_TASKS_THRESHOLD` | 5 | Tasks before mandatory service |
| `MAINT_DIST_THRESHOLD` | 150.0 m | Distance before mandatory service |
| `MAINT_COOLDOWN_S` | 30.0 s | Service bay dwell time |
| `TASK_TTL["high"]` | 90 s | Deadline for high-priority tasks |
| `TASK_TTL["medium"]` | 180 s | Deadline for medium-priority tasks |
| `TASK_TTL["low"]` | 300 s | Deadline for low-priority tasks |
| `LOW_BAT_THRESHOLD` | 15.0 % | Battery level that triggers auto-charge |
| `_CHARGE_FULL` | 80.0 % | Battery level to resume work after charging |

---

## Troubleshooting

**"Could not find Isaac Sim assets"**
Start the Omniverse Launcher so Nucleus is running, then retry.

**"No module named 'isaacsim.core.objects'"**
Use the correct import: `from isaacsim.core.api.objects.cuboid import FixedCuboid`

**"No simulation data found" in dashboard**
Make sure `isaac_sim_warehouse.py` is running and has written `simulation_state.json`.

**Robots not moving**
Click the **Play (▶)** button in the Isaac Sim viewport.

**PhysX `copyInternalStateToCache` errors**
Do not call `get_world_pose()` or any articulation API from a background thread. All PhysX calls must happen in the main simulation thread.

**Robots stuck / red dots on map**
Priority-based avoidance means lower-priority robots yield to higher-priority ones. If blocked for > 4 s, the robot automatically replans an A\* route around the blocking peer. If the problem persists, try `resume all robots` in the chat or click **Resume All** in the sidebar.

**All robots going into maintenance at the same time**
This can happen on a fresh run if all 4 robots complete their 5th task in close succession. Raise `MAINT_TASKS_THRESHOLD` or stagger initial task counts if this is disruptive.

**Dashboard charts blinking**
The live charts run in iframes served from `localhost:8765`. If port 8765 is already in use, restart the Streamlit app.

**"ANTHROPIC_API_KEY not set"**
```bash
export ANTHROPIC_API_KEY=your-key-here
```
