"""
Isaac Sim 5.1 warehouse simulation.
4 Nova Carter robots pull pick-jobs from a task queue, navigate
source-rack → drop-off → home, and write simulation_state.json every second.

Run from the Isaac Sim 5.1 directory:
    cd ~/isaacsim_5_1
    ./python.sh ~/ClaudeCode/WarehouseAI\ Sim/isaac_sim_warehouse.py
"""

# ── Bootstrap (must be first) ─────────────────────────────────────────────────
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# ── Imports (after SimulationApp) ─────────────────────────────────────────────
import heapq
import json
import random
import sys
import threading
import time
from pathlib import Path

import carb
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.objects.cuboid import FixedCuboid
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.robot.wheeled_robots.controllers.differential_controller import DifferentialController
from isaacsim.robot.wheeled_robots.robots.wheeled_robot import WheeledRobot
from isaacsim.storage.native import get_assets_root_path

# ── Paths ─────────────────────────────────────────────────────────────────────
STATE_FILE    = Path(__file__).parent / "simulation_state.json"
TASKS_FILE    = Path(__file__).parent / "tasks.json"
COMMANDS_FILE = Path(__file__).parent / "commands.json"
SPEED_FILE    = Path(__file__).parent / "sim_speed.json"
ZONE_FILE     = Path(__file__).parent / "zone_config.json"

# ── Robot USD ─────────────────────────────────────────────────────────────────
CARTER_USD   = "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
WHEEL_JOINTS = ["joint_wheel_left", "joint_wheel_right"]
WHEEL_RADIUS = 0.125
WHEEL_BASE   = 0.413

# ── Warehouse layout ──────────────────────────────────────────────────────────
#   X : 0 → 10   (depth)
#   Y : -7 → +7  (width)
#   Racks at y = ±5.5, robots navigate the central corridor

WAYPOINTS: dict[str, np.ndarray] = {
    # Robot home positions — spread so they never share a spot
    "Home_1":    np.array([0.0,  2.0, 0.0]),
    "Home_2":    np.array([0.0, -2.0, 0.0]),
    "Home_3":    np.array([0.0,  0.7, 0.0]),
    "Home_4":    np.array([0.0, -0.7, 0.0]),
    # Pick locations (left aisle)
    "Rack_A1":   np.array([2.0,  3.0, 0.0]),
    "Shelf_A":   np.array([5.5,  3.0, 0.0]),
    "Rack_A2":   np.array([8.5,  3.0, 0.0]),
    # Pick locations (right aisle)
    "Rack_B1":   np.array([2.0, -3.0, 0.0]),
    "Shelf_B":   np.array([5.5, -3.0, 0.0]),
    "Rack_B2":   np.array([8.5, -3.0, 0.0]),
    # Drop-off zones (two so robots don't stack)
    "DropOff_A": np.array([1.5,  1.0, 0.0]),
    "DropOff_B": np.array([1.5, -1.0, 0.0]),
}

PICK_SOURCES  = ["Rack_A1", "Shelf_A", "Rack_A2", "Rack_B1", "Shelf_B", "Rack_B2"]
DROP_OFFS     = ["DropOff_A", "DropOff_B"]
PRIORITY_ORDER = {"high": 1, "medium": 2, "low": 3}
TASK_TTL       = {"high": 90, "medium": 180, "low": 300}  # seconds to deadline

# Zone definitions — which pick sources belong to each zone
ZONE_SOURCES  = {
    "A": ["Rack_A1", "Shelf_A", "Rack_A2"],
    "B": ["Rack_B1", "Shelf_B", "Rack_B2"],
}

# robot_id → home waypoint key
ROBOT_HOMES = {
    "robot_1": "Home_1",
    "robot_2": "Home_2",
    "robot_3": "Home_3",
    "robot_4": "Home_4",
}

ARRIVAL_THRESHOLD = 0.25   # metres

# Maintenance model — thresholds that trigger a service-bay cooldown
MAINT_TASKS_THRESHOLD = 5      # tasks completed since last service
MAINT_DIST_THRESHOLD  = 150.0  # metres driven since last service
MAINT_COOLDOWN_S      = 30.0   # seconds parked at home during service

# Globals shared across threads
_scene_objects:    list = []
_robot_cache:      dict = {}
_cache_lock  = threading.Lock()
_stop_event  = threading.Event()
_task_queue:      "TaskQueue | None"        = None
_cmd_processor:   "CommandProcessor | None" = None
_anomaly_detector: "AnomalyDetector | None" = None
_zone_config:      dict = {"enabled": False, "assignments": {}}
_relay_log:        list = []
_relay_lock  = threading.Lock()


# ── A* grid planner ───────────────────────────────────────────────────────────
class GridPlanner:
    """2-D A* path planner on an occupancy grid of the warehouse floor.

    Static obstacles (racks, pillars, barriers, crates) are inflated by
    INFLATE metres so robots maintain clearance. Paths are smoothed by
    a line-of-sight pass that removes redundant intermediate points.
    """

    RES     = 0.4    # metres per cell
    XMIN    = -1.0
    XMAX    = 11.0
    YMIN    = -8.0
    YMAX    =  8.0
    INFLATE = 0.40   # robot half-width + clearance margin

    # Minimum object dimension to treat as obstacle (skip thin uprights)
    MIN_DIM = 0.15

    def __init__(self):
        self.nx = int((self.XMAX - self.XMIN) / self.RES) + 1
        self.ny = int((self.YMAX - self.YMIN) / self.RES) + 1
        self._occ = np.zeros((self.nx, self.ny), dtype=bool)

    def add_obstacle(self, px: float, py: float, sx: float, sy: float):
        """Mark inflated axis-aligned box as impassable."""
        if sx < self.MIN_DIM and sy < self.MIN_DIM:
            return  # skip tiny uprights
        x0, x1 = px - sx/2 - self.INFLATE, px + sx/2 + self.INFLATE
        y0, y1 = py - sy/2 - self.INFLATE, py + sy/2 + self.INFLATE
        ix0 = max(0, int((x0 - self.XMIN) / self.RES))
        ix1 = min(self.nx - 1, int((x1 - self.XMIN) / self.RES) + 1)
        iy0 = max(0, int((y0 - self.YMIN) / self.RES))
        iy1 = min(self.ny - 1, int((y1 - self.YMIN) / self.RES) + 1)
        self._occ[ix0:ix1 + 1, iy0:iy1 + 1] = True

    # ── Coordinate helpers ────────────────────────────────────────────────────
    def _w2g(self, x: float, y: float):
        ix = int(round((x - self.XMIN) / self.RES))
        iy = int(round((y - self.YMIN) / self.RES))
        return (max(0, min(self.nx - 1, ix)),
                max(0, min(self.ny - 1, iy)))

    def _g2w(self, ix: int, iy: int):
        return (self.XMIN + ix * self.RES,
                self.YMIN + iy * self.RES)

    def _free_near(self, ix: int, iy: int):
        """BFS to nearest free cell (used when goal/start is inside obstacle)."""
        from collections import deque
        q, seen = deque([(ix, iy)]), {(ix, iy)}
        while q:
            x, y = q.popleft()
            if not self._occ[x, y]:
                return x, y
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (x + dx, y + dy)
                if 0 <= nb[0] < self.nx and 0 <= nb[1] < self.ny and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return ix, iy

    # ── Path planning ─────────────────────────────────────────────────────────
    def plan(self, start: np.ndarray, goal: np.ndarray,
             extra_blocked: "list | None" = None,
             blob_radius: int = 1) -> list:
        """Return smoothed list of (x, y) world-coordinate waypoints.

        extra_blocked: [(x, y), ...] of peer robot positions to treat as
        temporary obstacles. blob_radius controls exclusion zone size:
        1 = 3×3 cells (0.8 m clearance) for normal routing,
        2 = 5×5 cells (1.6 m clearance) for escape replanning.
        """
        sx, sy = self._w2g(float(start[0]), float(start[1]))
        gx, gy = self._w2g(float(goal[0]),  float(goal[1]))

        if self._occ[gx, gy]:
            gx, gy = self._free_near(gx, gy)
        if self._occ[sx, sy]:
            sx, sy = self._free_near(sx, sy)

        # Build temporary blocker set (peer robots as inflated blobs)
        tmp: set = set()
        if extra_blocked:
            r = blob_radius
            for bx, by in extra_blocked:
                ibx, iby = self._w2g(bx, by)
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        nb = (ibx + dx, iby + dy)
                        if 0 <= nb[0] < self.nx and 0 <= nb[1] < self.ny:
                            tmp.add(nb)

        def blocked(ix, iy):
            return self._occ[ix, iy] or (ix, iy) in tmp

        if sx == gx and sy == gy:
            return [(float(goal[0]), float(goal[1]))]

        # A* with 8-directional movement
        DIRS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]

        open_set: list = []
        heapq.heappush(open_set, (0.0, 0.0, sx, sy, None))
        came_from: dict = {}
        g_cost: dict = {(sx, sy): 0.0}

        while open_set:
            _, g, cx, cy, parent = heapq.heappop(open_set)
            key = (cx, cy)
            if key in came_from:
                continue
            came_from[key] = parent

            if cx == gx and cy == gy:
                # Reconstruct path grid → world
                nodes, node = [], key
                while node is not None:
                    nodes.append(node)
                    node = came_from[node]
                nodes.reverse()
                wpts = [self._g2w(ix, iy) for ix, iy in nodes]
                wpts.append((float(goal[0]), float(goal[1])))
                return self._smooth(wpts)

            for dx, dy, cost in DIRS:
                nx_, ny_ = cx + dx, cy + dy
                if 0 <= nx_ < self.nx and 0 <= ny_ < self.ny and not blocked(nx_, ny_):
                    nk = (nx_, ny_)
                    ng = g + cost
                    if ng < g_cost.get(nk, float("inf")):
                        g_cost[nk] = ng
                        h = abs(nx_ - gx) + abs(ny_ - gy)
                        heapq.heappush(open_set, (ng + h, ng, nx_, ny_, key))

        # No path found — go direct (better than stopping)
        return [(float(goal[0]), float(goal[1]))]

    # ── Path smoothing ────────────────────────────────────────────────────────
    def _los(self, p1, p2) -> bool:
        """Bresenham line-of-sight: True if the straight line avoids obstacles."""
        ix1, iy1 = self._w2g(p1[0], p1[1])
        ix2, iy2 = self._w2g(p2[0], p2[1])
        dx, dy = abs(ix2 - ix1), abs(iy2 - iy1)
        sx = 1 if ix2 > ix1 else -1
        sy = 1 if iy2 > iy1 else -1
        err = dx - dy
        x, y = ix1, iy1
        while True:
            if self._occ[x, y]:
                return False
            if x == ix2 and y == iy2:
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy; x += sx
            if e2 < dx:
                err += dx; y += sy

    def _smooth(self, path: list) -> list:
        """Remove waypoints the robot can see past directly."""
        if len(path) <= 2:
            return path
        result = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._los(result[-1], path[j]):
                j -= 1
            result.append(path[j])
            i = j
        return result


# ── Task queue ────────────────────────────────────────────────────────────────
class TaskQueue:
    """Thread-safe pick-task queue backed by tasks.json."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._tasks: list = []
        self._counter = 0
        # Clear stale file from previous run
        self.path.write_text(json.dumps({"tasks": []}, indent=2))

    def add(self, source: str, dropoff: str, priority: str = "medium") -> dict:
        priority = priority if priority in PRIORITY_ORDER else "medium"
        with self._lock:
            self._counter += 1
            now = round(time.time(), 2)
            task = {
                "id":           f"T{self._counter:04d}",
                "status":       "pending",
                "priority":     priority,
                "source":       source,
                "dropoff":      dropoff,
                "assigned_to":  None,
                "created_at":   now,
                "deadline":     round(now + TASK_TTL.get(priority, 180), 2),
                "overdue":      False,
                "completed_at": None,
            }
            self._tasks.append(task)
            self._flush()
            return task

    def claim_next(self, robot_id: str, zone_sources: "list | None" = None) -> "dict | None":
        with self._lock:
            eligible = [
                t for t in self._tasks
                if t["status"] == "pending"
                and (not zone_sources or t["source"] in zone_sources)
            ]
            if not eligible:
                return None
            # Highest priority first, then FIFO within same priority
            best = min(eligible, key=lambda t: (
                PRIORITY_ORDER.get(t.get("priority", "medium"), 2),
                t["created_at"],
            ))
            best["status"]      = "assigned"
            best["assigned_to"] = robot_id
            self._flush()
            return dict(best)

    def complete(self, task_id: str):
        with self._lock:
            for t in self._tasks:
                if t["id"] == task_id:
                    t["status"]       = "done"
                    t["completed_at"] = round(time.time(), 2)
                    break
            self._flush()

    def summary(self) -> dict:
        with self._lock:
            counts = {"pending": 0, "assigned": 0, "done": 0}
            recent = []
            now    = time.time()
            overdue = 0
            for t in self._tasks:
                counts[t["status"]] = counts.get(t["status"], 0) + 1
                if (t["status"] in ("pending", "assigned")
                        and t.get("deadline") and now > t["deadline"]):
                    overdue += 1
            # last 20 tasks for the dashboard
            for t in self._tasks[-20:]:
                recent.append(dict(t))
            return {**counts, "overdue": overdue, "recent": recent}

    def cancel(self, task_id: str):
        with self._lock:
            for t in self._tasks:
                if t["id"] == task_id and t["status"] == "pending":
                    t["status"] = "cancelled"
                    break
            self._flush()

    def peek_pending(self) -> list:
        """Return a priority+FIFO-sorted snapshot of pending tasks (no side effects)."""
        with self._lock:
            pending = [dict(t) for t in self._tasks if t["status"] == "pending"]
        pending.sort(key=lambda t: (
            PRIORITY_ORDER.get(t.get("priority", "medium"), 2),
            t["created_at"],
        ))
        return pending

    def claim_specific(self, task_id: str, robot_id: str) -> "dict | None":
        """Atomically claim a specific pending task for robot_id. Returns None if already taken."""
        with self._lock:
            for t in self._tasks:
                if t["id"] == task_id and t["status"] == "pending":
                    t["status"]      = "assigned"
                    t["assigned_to"] = robot_id
                    self._flush()
                    return dict(t)
        return None

    def return_task(self, task_id: str):
        """Put an assigned task back to pending (robot was redirected)."""
        with self._lock:
            for t in self._tasks:
                if t["id"] == task_id and t["status"] == "assigned":
                    t["status"]      = "pending"
                    t["assigned_to"] = None
                    break
            self._flush()

    def relay_task(self, task_id: str, robot_id: str) -> bool:
        """Directly re-assign a task to a specific robot (bypasses queue order)."""
        with self._lock:
            for t in self._tasks:
                if t["id"] == task_id and t["status"] in ("pending", "assigned"):
                    t["status"]      = "assigned"
                    t["assigned_to"] = robot_id
                    self._flush()
                    return True
        return False

    def escalate_overdue(self) -> list:
        """Escalate past-deadline active tasks; returns list of (id, old_pri, new_pri)."""
        now = time.time()
        escalated = []
        with self._lock:
            for t in self._tasks:
                if t["status"] not in ("pending", "assigned"):
                    continue
                deadline = t.get("deadline")
                if not deadline or now <= deadline:
                    continue
                old_pri = t["priority"]
                if old_pri == "low":
                    t["priority"] = "medium"
                    t["deadline"] = round(now + TASK_TTL["medium"], 2)
                    t["overdue"]  = False
                    escalated.append((t["id"], old_pri, "medium"))
                elif old_pri == "medium":
                    t["priority"] = "high"
                    t["deadline"] = round(now + TASK_TTL["high"], 2)
                    t["overdue"]  = False
                    escalated.append((t["id"], old_pri, "high"))
                else:
                    # Already highest priority — just flag as overdue
                    t["overdue"] = True
            self._flush()
        return escalated

    def _flush(self):
        self.path.write_text(json.dumps({"tasks": self._tasks}, indent=2))


# ── Nearest-robot task dispatcher ─────────────────────────────────────────────
class Dispatcher:
    """Assigns pending tasks to the nearest eligible idle robot.

    Runs every TICK_FRAMES simulation steps. For each pending task (highest
    priority first, then FIFO), it finds the idle robot closest to the task
    source waypoint and directly assigns the task — no robot polling required.
    Zone assignments are respected; if no zone-eligible robot is idle the task
    is assigned to any idle robot as a fallback.
    """

    TICK_FRAMES = 30  # ~1 s at 30 fps

    def __init__(self, followers: list, queue: "TaskQueue"):
        self._followers = followers
        self._queue     = queue
        self._counter   = 0

    def tick(self):
        self._counter += 1
        if self._counter < self.TICK_FRAMES:
            return
        self._counter = 0
        self._dispatch()

    @staticmethod
    def _dist(robot_pos: "np.ndarray", wp_name: str) -> float:
        goal = WAYPOINTS.get(wp_name)
        if goal is None:
            return float("inf")
        dx = float(robot_pos[0]) - float(goal[0])
        dy = float(robot_pos[1]) - float(goal[1])
        return (dx * dx + dy * dy) ** 0.5

    def _dispatch(self):
        idle = [f for f in self._followers
                if f.state == "idle" and not f.paused]
        if not idle:
            return

        pending = self._queue.peek_pending()
        if not pending:
            return

        zone_on = _zone_config.get("enabled", False)
        assigned: set = set()

        for task in pending:
            available = [f for f in idle if id(f) not in assigned]
            if not available:
                break

            # Prefer robots whose zone includes this task's source
            if zone_on:
                zone_match = [
                    f for f in available
                    if task["source"] in (
                        ZONE_SOURCES.get(_zone_config.get("assignments", {}).get(f.robot.name)) or []
                    )
                ]
                candidates = zone_match if zone_match else available
            else:
                candidates = available

            best = min(candidates, key=lambda f: self._dist(f._last_pos, task["source"]))
            claimed = self._queue.claim_specific(task["id"], best.robot.name)
            if claimed:
                best._task      = claimed
                best._target_wp = claimed["source"]
                best._path      = []
                best.state      = "picking"
                assigned.add(id(best))
                carb.log_info(
                    f"[dispatch] {best.robot.name} → task {claimed['id']} "
                    f"source={claimed['source']}  "
                    f"dist={self._dist(best._last_pos, claimed['source']):.1f} m"
                )


# ── Command processor ────────────────────────────────────────────────────────
class CommandProcessor:
    """Reads commands.json from the dashboard and applies them to followers."""

    def __init__(self, path: Path):
        self.path = path
        self._log: list = []
        self.path.write_text(json.dumps({"commands": []}, indent=2))

    def process(self, followers: list, task_queue: TaskQueue):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
            cmds = data.get("commands", [])
            if not cmds:
                return
            # Clear immediately to prevent re-processing
            self.path.write_text(json.dumps({"commands": []}, indent=2))
        except Exception:
            return

        robot_map = {f.robot.name: f for f in followers}

        for cmd in cmds:
            ctype  = cmd.get("type", "")
            result = "unknown_command"

            if ctype == "send_to":
                rid = cmd.get("robot", "")
                wp  = cmd.get("waypoint", "")
                if rid in robot_map and wp in WAYPOINTS:
                    f = robot_map[rid]
                    if f._task:
                        relay = f._find_relay_target(f._task["source"])
                        if relay and task_queue.relay_task(f._task["id"], relay.robot.name):
                            relay._task      = dict(f._task)
                            relay._target_wp = f._task["source"]
                            relay.state      = TaskFollower.PICKING
                            f.relays_given       += 1
                            relay.relays_received += 1
                            with _relay_lock:
                                _relay_log.append({
                                    "from":   rid,
                                    "to":     relay.robot.name,
                                    "task":   f._task["id"],
                                    "reason": "send_to",
                                })
                            carb.log_info(
                                f"[relay] {rid} → {relay.robot.name} "
                                f"task {f._task['id']} (send_to override)"
                            )
                        else:
                            task_queue.return_task(f._task["id"])
                        f._task = None
                    f._target_wp = wp
                    f._path      = []
                    f.state      = TaskFollower.MANUAL
                    f.paused     = False
                    result = "ok"
                else:
                    result = f"bad robot={rid!r} or waypoint={wp!r}"

            elif ctype == "pause":
                targets = list(robot_map.values()) if cmd.get("robot") == "all" \
                          else [robot_map.get(cmd.get("robot", ""))]
                for f in [t for t in targets if t]:
                    f.paused = True
                result = "ok"

            elif ctype == "resume":
                targets = list(robot_map.values()) if cmd.get("robot") == "all" \
                          else [robot_map.get(cmd.get("robot", ""))]
                for f in [t for t in targets if t]:
                    f.paused = False
                result = "ok"

            elif ctype == "add_task":
                src      = cmd.get("source", "")
                drop     = cmd.get("dropoff", "")
                priority = cmd.get("priority", "medium")
                if src in WAYPOINTS and drop in WAYPOINTS:
                    task_queue.add(src, drop, priority=priority)
                    result = "ok"
                else:
                    result = f"bad source={src!r} or dropoff={drop!r}"

            elif ctype == "cancel_task":
                task_queue.cancel(cmd.get("task_id", ""))
                result = "ok"

            elif ctype == "recall":
                # Return all active tasks to queue and send every robot home
                for f in followers:
                    if f._task:
                        task_queue.return_task(f._task["id"])
                        f._task = None
                    f._target_wp = f.home_key
                    f._path      = []
                    f.state      = TaskFollower.MANUAL
                    f.paused     = False
                result = "ok"

            self._log.append({**cmd, "result": result})
            carb.log_info(f"[cmd] {ctype} → {result}")

        self._log = self._log[-30:]

    def recent_log(self) -> list:
        return list(self._log)


# ── Task-driven robot ─────────────────────────────────────────────────────────
class TaskFollower:
    """Pulls jobs from TaskQueue; cycles: idle → picking → delivering → returning."""

    IDLE        = "idle"
    PICKING     = "picking"
    DELIVERING  = "delivering"
    RETURNING   = "returning"
    MANUAL      = "manual"       # operator-commanded waypoint override
    PAUSED      = "paused"
    CHARGING    = "charging"     # auto-return to home; resumes at _CHARGE_FULL %
    MAINTENANCE = "maintenance"  # scheduled service bay cooldown at home

    LOW_BAT_THRESHOLD = 15.0   # % — triggers auto-return
    _CHARGE_FULL      = 80.0   # % — resume work after charging to this level

    # Proximity thresholds (metres)
    STOP_DIST      = 0.55
    SLOW_DIST      = 1.00
    # Frames spent blocked before escape replan kicks in (~4 s at 30 fps)
    ESCAPE_FRAMES  = 120
    # Replan every N frames so paths stay current as peers move (~1.5 s at 30 fps)
    REPLAN_INTERVAL = 45

    def __init__(self, robot: WheeledRobot, home_key: str, queue: TaskQueue):
        self.robot      = robot
        self.home_key   = home_key
        self.queue      = queue
        self.state      = self.IDLE
        self._target_wp = home_key
        self._task: "dict | None" = None
        self._last_pos  = np.zeros(3)
        self._last_dist = 999.0
        self.tasks_done      = 0
        self.relays_given    = 0   # tasks handed to another robot
        self.relays_received = 0   # tasks received from another robot
        self.blocked      = False
        self.paused       = False
        self._blocked_frames  = 0
        self._replan_counter  = 0
        self._priority = int(self.robot.name.split("_")[1])
        self.peers: list = []

        # A* path planning
        self._planner: "GridPlanner | None" = None
        self._path:    list = []   # sequence of (x, y) tuples from planner

        # ── Telemetry ─────────────────────────────────────────────────────────
        self.dist_travelled = 0.0          # metres
        self.idle_time      = 0.0          # seconds

        # ── Maintenance tracking ───────────────────────────────────────────────
        self.tasks_since_maint  = 0
        self.dist_since_maint   = 0.0
        self._maint_due         = False
        self._maint_until: "float | None" = None
        self.battery        = 100.0        # percent (0–100)
        self._start_time    = time.time()
        self._last_tele_pos = np.zeros(3)  # position at last telemetry update
        # Battery rates per second
        self._DRAIN_MOVE    = 0.05         # moving
        self._DRAIN_IDLE    = 0.01         # idle / blocked
        self._CHARGE_RATE   = 0.20         # charging at home while idle
        self._dt            = 1.0 / 60.0  # assumed sim step (~60 fps)

        self.controller = DifferentialController(
            name=f"{robot.name}_ctrl",
            wheel_radius=WHEEL_RADIUS,
            wheel_base=WHEEL_BASE,
            max_linear_speed=0.8,
            max_angular_speed=1.5,
        )

    # ── Navigation helpers ────────────────────────────────────────────────────
    def _target_pos(self) -> np.ndarray:
        return WAYPOINTS[self._target_wp]

    def _yaw_from_quat(self, q: np.ndarray) -> float:
        w, x, y, z = q
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    def _apply(self, cmd: np.ndarray):
        action = self.controller.forward(command=cmd)
        if action is not None:
            self.robot.apply_wheel_actions(action)

    # ── State machine ─────────────────────────────────────────────────────────
    def _on_arrive(self):
        if self.state == self.IDLE:
            pass  # Dispatcher assigns the next task; robot waits here

        elif self.state == self.PICKING:
            self._target_wp = self._task["dropoff"]
            self.state      = self.DELIVERING

        elif self.state == self.DELIVERING:
            self.queue.complete(self._task["id"])
            self.tasks_done        += 1
            self.tasks_since_maint += 1
            if (self.tasks_since_maint >= MAINT_TASKS_THRESHOLD or
                    self.dist_since_maint >= MAINT_DIST_THRESHOLD):
                self._maint_due = True
            self._task      = None
            self._target_wp = self.home_key
            self.state      = self.RETURNING

        elif self.state == self.RETURNING:
            self._target_wp = self.home_key
            if self._maint_due:
                self._maint_until      = time.time() + MAINT_COOLDOWN_S
                self._maint_due        = False
                self.tasks_since_maint = 0
                self.dist_since_maint  = 0.0
                self.state             = self.MAINTENANCE
            else:
                self.state = self.IDLE

        elif self.state == self.MANUAL:
            # Arrived at operator-commanded target — release any held task and go home
            if self._task:
                self.queue.return_task(self._task["id"])
                self._task = None
            self._target_wp = self.home_key
            self.state      = self.IDLE

        elif self.state == self.CHARGING:
            # Arrived home — stay put and charge (battery check handled in advance())
            pass

        # Clear path so advance() replans to the newly set target
        self._path = []

    def _proximity_factor(self, heading: float) -> float:
        """Speed multiplier with priority yielding.

        Idle/charging robots are invisible (parked at home).
        An active robot only yields to higher-priority peers (lower number).
        When blocked longer than ESCAPE_FRAMES, advance() triggers A* replan
        around peer positions instead of the old escape-burst hack.
        """
        if self.state in (self.IDLE, self.CHARGING, self.MAINTENANCE):
            self.blocked = False
            return 1.0

        my    = self._last_pos[:2]
        ahead = np.array([np.cos(heading), np.sin(heading)])
        worst = 1.0

        for peer in self.peers:
            if peer is self or peer.state == self.IDLE:
                continue
            if peer._priority >= self._priority:
                continue

            delta = peer._last_pos[:2] - my
            d = float(np.linalg.norm(delta))
            if d < 0.01:
                continue

            in_front = float(np.dot(ahead, delta / d)) > 0.25

            if d < self.STOP_DIST:
                worst = 0.0
                break
            if d < self.SLOW_DIST and in_front:
                worst = min(worst, 0.25)

        if worst < 1.0:
            self._blocked_frames += 1
            self.blocked = True
        else:
            self._blocked_frames = 0
            self.blocked = False

        return worst

    def _update_telemetry(self, moving: bool):
        """Update distance, idle time, and battery. Called once per sim step."""
        step_dist = float(np.linalg.norm(self._last_pos[:2] - self._last_tele_pos[:2]))
        # Clamp to avoid spikes on teleport/init
        if step_dist < 0.5:
            self.dist_travelled   += step_dist
            self.dist_since_maint += step_dist
            if self.dist_since_maint >= MAINT_DIST_THRESHOLD:
                self._maint_due = True
        self._last_tele_pos = self._last_pos.copy()

        at_home   = self.state in (self.IDLE, self.CHARGING, self.MAINTENANCE)
        is_moving = moving and not self.blocked

        if at_home:
            self.idle_time += self._dt
            # Recharge at home
            self.battery = min(100.0, self.battery + self._CHARGE_RATE * self._dt)
        elif is_moving:
            self.battery = max(0.0, self.battery - self._DRAIN_MOVE * self._dt)
        else:
            self.idle_time += self._dt
            self.battery = max(0.0, self.battery - self._DRAIN_IDLE * self._dt)

    def _find_relay_target(self, source_wp: str) -> "TaskFollower | None":
        """Return the nearest idle peer that has enough battery to take a relay task."""
        source_pos = WAYPOINTS[source_wp][:2]
        best, best_dist = None, float("inf")
        for peer in self.peers:
            if peer is self:
                continue
            if peer.state != self.IDLE or peer.paused or peer._task is not None:
                continue
            if peer.battery <= self.LOW_BAT_THRESHOLD + 10:   # leave margin
                continue
            d = float(np.linalg.norm(peer._last_pos[:2] - source_pos))
            if d < best_dist:
                best_dist, best = d, peer
        return best

    def set_planner(self, planner: "GridPlanner"):
        self._planner = planner

    def _plan_path(self, escape: bool = False):
        """Compute A* route to _target_wp including active peer positions as obstacles.

        escape=True uses a larger peer exclusion blob to find a wider detour
        when the robot has been blocked for an extended time.
        """
        if self._planner is None:
            self._path = []
            return
        goal  = self._target_pos()
        extra = [p._last_pos[:2].tolist()
                 for p in self.peers
                 if p is not self and p.state not in (self.IDLE, self.CHARGING)]
        blob  = 2 if escape else 1
        self._path = self._planner.plan(self._last_pos, goal, extra or None, blob_radius=blob)
        self._replan_counter = 0
        carb.log_info(
            f"[planner] {self.robot.name} → {self._target_wp}  "
            f"path={len(self._path)} pts  escape={escape}"
        )

    def advance(self):
        """Called from main simulation thread only."""
        if self.paused:
            self._apply(np.array([0.0, 0.0]))
            self._update_telemetry(moving=False)
            return

        # ── Auto-charge: interrupt active work when battery is critically low ──
        active_states = (self.PICKING, self.DELIVERING, self.RETURNING)
        if self.battery <= self.LOW_BAT_THRESHOLD and self.state in active_states:
            if self._task:
                relay = self._find_relay_target(self._task["source"])
                if relay and self.queue.relay_task(self._task["id"], relay.robot.name):
                    relay._task      = dict(self._task)
                    relay._target_wp = self._task["source"]
                    relay._path      = []   # relay robot replans its own route
                    relay.state      = self.PICKING
                    self.relays_given    += 1
                    relay.relays_received += 1
                    with _relay_lock:
                        _relay_log.append({
                            "from":   self.robot.name,
                            "to":     relay.robot.name,
                            "task":   self._task["id"],
                            "reason": "low_battery",
                        })
                    carb.log_info(
                        f"[relay] {self.robot.name} → {relay.robot.name} "
                        f"task {self._task['id']} (low battery)"
                    )
                else:
                    self.queue.return_task(self._task["id"])
                self._task = None
            self._target_wp = self.home_key
            self._path      = []
            self.state      = self.CHARGING

        # ── Charging: stay at home until sufficiently charged ─────────────────
        if self.state == self.CHARGING:
            if self.battery >= self._CHARGE_FULL:
                self.state = self.IDLE
            self._apply(np.array([0.0, 0.0]))
            self._update_telemetry(moving=False)
            return

        # ── Maintenance: catch robots that went idle while already due ─────────
        if self._maint_due and self.state == self.IDLE:
            self._maint_until      = time.time() + MAINT_COOLDOWN_S
            self._maint_due        = False
            self.tasks_since_maint = 0
            self.dist_since_maint  = 0.0
            self.state             = self.MAINTENANCE

        # ── Maintenance: park at home for scheduled cooldown ───────────────────
        if self.state == self.MAINTENANCE:
            if time.time() >= self._maint_until:
                self._maint_until = None
                self.state        = self.IDLE
            self._apply(np.array([0.0, 0.0]))
            self._update_telemetry(moving=False)
            return

        pos, orient = self.robot.get_world_pose()
        self._last_pos = pos

        # ── Path planning: compute on new target or periodic peer-aware replan ──
        if not self._path and self._planner and self.state != self.IDLE:
            self._plan_path()
        elif self._path and self._planner and self.state != self.IDLE:
            self._replan_counter += 1
            if self._replan_counter >= self.REPLAN_INTERVAL:
                self._plan_path()

        # ── Path following ────────────────────────────────────────────────────
        if self._path:
            next_pt = np.array(self._path[0])
            diff    = next_pt - pos[:2]
            dist    = float(np.linalg.norm(diff))
            self._last_dist = dist

            if dist < 0.30:                       # intermediate waypoint reached
                self._path.pop(0)
                if not self._path:                # end of A* route — fire state machine
                    self._on_arrive()
                    self._apply(np.array([0.0, 0.0]))
                    self._update_telemetry(moving=False)
                    return
                next_pt = np.array(self._path[0])
                diff    = next_pt - pos[:2]
                dist    = float(np.linalg.norm(diff))
        else:
            # Fallback (no path / no planner): navigate directly to target.
            # IDLE robots at home just wait — Dispatcher will assign the next task.
            diff = self._target_pos()[:2] - pos[:2]
            dist = float(np.linalg.norm(diff))
            self._last_dist = dist
            if dist < ARRIVAL_THRESHOLD and self.state != self.IDLE:
                self._on_arrive()
                self._apply(np.array([0.0, 0.0]))
                self._update_telemetry(moving=False)
                return

        # ── Steering ──────────────────────────────────────────────────────────
        heading   = float(np.arctan2(diff[1], diff[0]))
        yaw       = self._yaw_from_quat(orient)
        angle_err = (heading - yaw + np.pi) % (2 * np.pi) - np.pi

        factor = self._proximity_factor(heading)

        # Blocked too long? Replan with larger peer exclusion zone
        if self.blocked and self._blocked_frames >= self.ESCAPE_FRAMES and self._planner:
            carb.log_info(
                f"[planner] {self.robot.name} escape replan — blocked {self._blocked_frames} frames"
            )
            self._plan_path(escape=True)
            self._blocked_frames = 0

        forward = min(0.5, dist) if abs(angle_err) < 0.6 else 0.0
        forward *= factor
        turn    = float(np.clip(angle_err * 2.0, -1.5, 1.5))
        self._apply(np.array([forward, turn]))
        self._update_telemetry(moving=forward > 0.0)

    def snapshot(self) -> dict:
        """Serialisable snapshot — no PhysX calls."""
        uptime = time.time() - self._start_time
        maint_cooldown = (
            round(max(0.0, self._maint_until - time.time()), 1)
            if self._maint_until else 0.0
        )
        return {
            "id":           self.robot.name,
            "position":     [round(float(v), 3) for v in self._last_pos[:3]],
            "status":       self.PAUSED if self.paused else self.state,
            "target":       self._target_wp,
            "task":         self._task["id"] if self._task else None,
            "tasks_done":      self.tasks_done,
            "relays_given":    self.relays_given,
            "relays_received": self.relays_received,
            "blocked":         self.blocked,
            "battery":         round(self.battery, 1),
            "dist_m":          round(self.dist_travelled, 1),
            "idle_s":          round(self.idle_time, 1),
            "uptime_s":        round(uptime, 1),
            "maintenance_due":   self._maint_due,
            "maint_cooldown_s":  maint_cooldown,
            "tasks_since_maint": self.tasks_since_maint,
            "dist_since_maint":  round(self.dist_since_maint, 1),
        }


# ── Anomaly detector ─────────────────────────────────────────────────────────
class AnomalyDetector:
    """Checks robot snapshots every second for stuck, low-battery, and long-block events."""

    STUCK_DIST      = 0.05   # metres — less than this over STUCK_SECS = stuck
    STUCK_SECS      = 12.0
    LOW_BAT         = 20.0   # percent
    CRITICAL_BAT    = 10.0
    LONG_BLOCK_SECS = 8.0

    def __init__(self):
        self._prev: dict  = {}   # robot_id → last snapshot
        self._since: dict = {}   # robot_id → {anomaly_type: first_seen_time}
        self._active: dict = {}  # robot_id → [anomaly_dict, …]
        self._history: list = [] # all resolved + active (capped at 50)

    def update(self, snapshots: list) -> list:
        """Feed latest snapshots; returns current active anomaly list."""
        now = time.time()

        for snap in snapshots:
            rid    = snap["id"]
            status = snap["status"]
            bat    = snap.get("battery", 100.0)
            pos    = snap.get("position", [0, 0, 0])
            blocked = snap.get("blocked", False)

            prev   = self._prev.get(rid)
            since  = self._since.setdefault(rid, {})
            active = self._active.setdefault(rid, [])

            # ── Stuck detection ───────────────────────────────────────────────
            if prev and status not in ("idle", "paused", "maintenance"):
                moved = float(np.linalg.norm(
                    np.array(pos[:2]) - np.array(prev.get("position", pos)[:2])
                ))
                if moved < self.STUCK_DIST:
                    since.setdefault("stuck", now)
                    age = now - since["stuck"]
                    if age >= self.STUCK_SECS and not self._has(active, "stuck"):
                        a = self._make(rid, "stuck",
                                       f"{rid} has not moved for {age:.0f}s", "error")
                        active.append(a)
                        self._history.append(a)
                else:
                    since.pop("stuck", None)
                    self._resolve(active, "stuck")

            # ── Low / critical battery ────────────────────────────────────────
            if bat <= self.CRITICAL_BAT and not self._has(active, "critical_battery"):
                a = self._make(rid, "critical_battery",
                               f"{rid} battery CRITICAL: {bat:.0f}%", "error")
                active.append(a)
                self._history.append(a)
            elif bat <= self.LOW_BAT and not self._has(active, "low_battery") \
                    and not self._has(active, "critical_battery"):
                a = self._make(rid, "low_battery",
                               f"{rid} battery low: {bat:.0f}%", "warning")
                active.append(a)
                self._history.append(a)
            elif bat > self.LOW_BAT:
                self._resolve(active, "low_battery")
                self._resolve(active, "critical_battery")

            # ── Long block ───────────────────────────────────────────────────
            if blocked:
                since.setdefault("blocked", now)
                age = now - since["blocked"]
                if age >= self.LONG_BLOCK_SECS and not self._has(active, "long_block"):
                    a = self._make(rid, "long_block",
                                   f"{rid} blocked for {age:.0f}s", "warning")
                    active.append(a)
                    self._history.append(a)
            else:
                since.pop("blocked", None)
                self._resolve(active, "long_block")

            self._prev[rid] = snap

        self._history = self._history[-50:]
        return [a for acts in self._active.values() for a in acts]

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _make(self, robot: str, kind: str, msg: str, level: str) -> dict:
        return {
            "robot":   robot,
            "type":    kind,
            "message": msg,
            "level":   level,          # "warning" | "error"
            "time":    round(time.time(), 1),
            "resolved": False,
        }

    def _has(self, active: list, kind: str) -> bool:
        return any(a["type"] == kind and not a["resolved"] for a in active)

    def _resolve(self, active: list, kind: str):
        for a in active:
            if a["type"] == kind:
                a["resolved"] = True
        self._active_clean(active)

    def _active_clean(self, active: list):
        active[:] = [a for a in active if not a["resolved"]]

    def history(self) -> list:
        return list(self._history[-20:])


# ── Background threads ────────────────────────────────────────────────────────
def _export_loop(interval: float = 1.0):
    """Writes state JSON — reads only from caches, never from PhysX."""
    waypoints_out = {name: pos[:2].tolist() for name, pos in WAYPOINTS.items()}
    while not _stop_event.is_set():
        try:
            with _cache_lock:
                robots = list(_robot_cache.values())
            tasks     = _task_queue.summary()        if _task_queue        else {}
            cmd_log   = _cmd_processor.recent_log()  if _cmd_processor     else []
            anomalies = _anomaly_detector.update(robots) if _anomaly_detector else []
            anm_hist  = _anomaly_detector.history()      if _anomaly_detector else []
            STATE_FILE.write_text(json.dumps({
                "robots":          robots,
                "waypoints":       waypoints_out,
                "scene_objects":   _scene_objects,
                "tasks":           tasks,
                "command_log":     cmd_log,
                "anomalies":       anomalies,
                "anomaly_history": anm_hist,
                "zones":           _zone_config,
                "relay_log":       list(_relay_log[-20:]),
            }, indent=2))
        except Exception as exc:
            carb.log_warn(f"[exporter] {exc}")
        time.sleep(interval)


def _task_generator(queue: TaskQueue):
    """Seed initial tasks then keep the queue topped up."""
    for src, drop in zip(PICK_SOURCES[:4], DROP_OFFS * 2):
        queue.add(src, drop, priority="medium")

    while not _stop_event.is_set():
        time.sleep(6.0)
        for tid, old, new in queue.escalate_overdue():
            carb.log_info(f"[deadline] {tid} escalated {old} → {new}")
        pending = queue.summary()["pending"]
        if pending < 2:
            src      = random.choice(PICK_SOURCES)
            drop     = random.choice(DROP_OFFS)
            priority = random.choices(
                ["high", "medium", "low"], weights=[1, 5, 2], k=1
            )[0]
            queue.add(src, drop, priority=priority)
            carb.log_info(f"[task-gen] new task: {src} → {drop} [{priority}]")


# ── Scene geometry ────────────────────────────────────────────────────────────
_ORANGE = np.array([0.90, 0.45, 0.05])
_SILVER = np.array([0.70, 0.70, 0.70])
_DGRAY  = np.array([0.25, 0.25, 0.25])
_WOOD   = np.array([0.72, 0.52, 0.28])
_BLUE   = np.array([0.15, 0.35, 0.80])
_YELLOW = np.array([0.95, 0.82, 0.05])
_GREEN  = np.array([0.20, 0.75, 0.30])


def _cuboid(world, tag, pos, scale, color):
    world.scene.add(FixedCuboid(
        prim_path=f"/World/{tag}", name=tag,
        position=pos, scale=scale, color=color,
    ))
    _scene_objects.append({
        "id": tag, "type": "obstacle",
        "position": [round(float(v), 3) for v in pos],
        "scale":    [round(float(v), 3) for v in scale],
    })


def create_racks(world):
    RACK_ROWS    = [5.5, -5.5]
    UNIT_SPACING = 1.8
    NUM_UNITS    = 5
    START_X      = 0.8
    UNIT_WIDTH   = 1.5
    SHELF_DEPTH  = 0.70

    for row_y in RACK_ROWS:
        side = "L" if row_y > 0 else "R"
        for j in range(NUM_UNITS):
            cx  = START_X + j * UNIT_SPACING
            tag = f"Rack{side}{j}"
            _cuboid(world, f"{tag}_UL", np.array([cx,                    row_y, 1.1]), np.array([0.08, 0.08, 2.2]), _ORANGE)
            _cuboid(world, f"{tag}_UR", np.array([cx + UNIT_WIDTH,       row_y, 1.1]), np.array([0.08, 0.08, 2.2]), _ORANGE)
            _cuboid(world, f"{tag}_SB", np.array([cx + UNIT_WIDTH/2,     row_y, 0.55]), np.array([UNIT_WIDTH, SHELF_DEPTH, 0.05]), _SILVER)
            _cuboid(world, f"{tag}_ST", np.array([cx + UNIT_WIDTH/2,     row_y, 1.45]), np.array([UNIT_WIDTH, SHELF_DEPTH, 0.05]), _SILVER)
            _cuboid(world, f"{tag}_CB", np.array([cx + UNIT_WIDTH/2,     row_y, 0.80]), np.array([0.50, 0.40, 0.45]), _WOOD)
            _cuboid(world, f"{tag}_CT", np.array([cx + UNIT_WIDTH/2,     row_y, 1.70]), np.array([0.45, 0.38, 0.40]), _BLUE)


def create_obstacles(world):
    for px in [0.0, 4.75, 9.5]:
        for py in [4.5, -4.5]:
            _cuboid(world, f"Pillar_{int(px*10):03d}_{'P' if py>0 else 'N'}",
                    np.array([px, py, 1.75]), np.array([0.30, 0.30, 3.50]), _DGRAY)

    for i, (bx, by, bz, wx, wy, wz) in enumerate([
        (-0.6,  1.5, 0.20, 0.60, 0.60, 0.40),
        (-0.6,  1.5, 0.60, 0.60, 0.60, 0.40),
        (-0.6, -1.5, 0.20, 0.60, 0.60, 0.40),
        (-0.6, -1.5, 0.60, 0.60, 0.60, 0.40),
    ]):
        _cuboid(world, f"DockBox_{i}", np.array([bx, by, bz]), np.array([wx, wy, wz]), _WOOD)

    for i, (bx, by, bz, wx, wy, wz, col) in enumerate([
        (3.0,  4.0, 0.20, 0.45, 0.45, 0.40, _BLUE),
        (3.0, -4.0, 0.20, 0.45, 0.45, 0.40, _WOOD),
        (7.0,  4.0, 0.20, 0.50, 0.50, 0.45, _BLUE),
        (7.0, -4.0, 0.20, 0.50, 0.50, 0.45, _WOOD),
        (9.5,  1.5, 0.20, 0.40, 0.40, 0.40, _BLUE),
        (9.5, -1.5, 0.20, 0.40, 0.40, 0.40, _WOOD),
    ]):
        _cuboid(world, f"Crate_{i}", np.array([bx, by, bz]), np.array([wx, wy, wz]), col)

    for i, (bx, by, bz, wx, wy, wz) in enumerate([
        (0.5,  2.5, 0.15, 0.10, 1.20, 0.30),
        (0.5, -2.5, 0.15, 0.10, 1.20, 0.30),
    ]):
        _cuboid(world, f"Barrier_{i}", np.array([bx, by, bz]), np.array([wx, wy, wz]), _YELLOW)

    # Drop-off zone markers (flat green pads on the floor)
    for name, pos in WAYPOINTS.items():
        if name.startswith("DropOff"):
            _cuboid(world, f"Pad_{name}",
                    np.array([pos[0], pos[1], 0.02]),
                    np.array([1.0, 1.0, 0.04]), _GREEN)


# ── Scene setup ───────────────────────────────────────────────────────────────
def build_scene(assets_root: str, queue: TaskQueue):
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    set_camera_view(
        eye=[5.0, -16.0, 11.0],
        target=[5.0, 0.0, 0.0],
        camera_prim_path="/OmniverseKit_Persp",
    )

    create_racks(world)
    create_obstacles(world)

    carter_usd = assets_root + CARTER_USD
    followers  = []

    for robot_id, home_key in ROBOT_HOMES.items():
        robot = world.scene.add(WheeledRobot(
            prim_path=f"/World/{robot_id}",
            name=robot_id,
            wheel_dof_names=WHEEL_JOINTS,
            create_robot=True,
            usd_path=carter_usd,
            position=WAYPOINTS[home_key].copy(),
        ))
        followers.append(TaskFollower(robot, home_key, queue))

    # Wire peer lists for proximity-based collision avoidance
    for f in followers:
        f.peers = followers

    # Build A* occupancy grid from scene objects and give each robot its planner
    planner = GridPlanner()
    for obj in _scene_objects:
        planner.add_obstacle(obj["position"][0], obj["position"][1],
                             obj["scale"][0],    obj["scale"][1])
    for f in followers:
        f.set_planner(planner)
    carb.log_info(
        f"[planner] grid {planner.nx}×{planner.ny} cells  "
        f"({planner.RES} m/cell)  obstacles from {len(_scene_objects)} objects"
    )

    dispatcher = Dispatcher(followers, queue)
    return world, followers, dispatcher


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    global _task_queue, _cmd_processor, _anomaly_detector

    assets_root = get_assets_root_path()
    if assets_root is None:
        carb.log_error("Could not find Isaac Sim assets. Check Nucleus connection.")
        simulation_app.close()
        sys.exit(1)

    _task_queue       = TaskQueue(TASKS_FILE)
    _cmd_processor    = CommandProcessor(COMMANDS_FILE)
    _anomaly_detector = AnomalyDetector()
    world, followers, dispatcher = build_scene(assets_root, _task_queue)
    world.reset()
    for _ in range(10):
        world.step(render=False)

    threading.Thread(target=_export_loop,    daemon=True, name="exporter").start()
    threading.Thread(target=_task_generator, args=(_task_queue,), daemon=True, name="task-gen").start()

    print(f"Warehouse simulation running. State → {STATE_FILE}")
    print(f"Commands file  → {COMMANDS_FILE}")
    print(f"Scene objects: {len(_scene_objects)}  |  Robots: {len(followers)}")
    print("Close the viewport window to stop.\n")

    step      = 0
    sim_speed = 1.0  # read from sim_speed.json; updated every 60 steps

    while simulation_app.is_running():
        world.step(render=True)
        if world.is_playing():
            step += 1

            if step % 60 == 0:
                global _zone_config
                _cmd_processor.process(followers, _task_queue)
                # Re-read speed setting
                try:
                    sim_speed = float(json.loads(SPEED_FILE.read_text()).get("speed", 1.0))
                    sim_speed = max(0.25, min(4.0, sim_speed))
                except Exception:
                    sim_speed = 1.0
                # Re-read zone config
                try:
                    _zone_config = json.loads(ZONE_FILE.read_text())
                except Exception:
                    pass

            # Extra physics steps for fast-forward (no render overhead)
            extra = int(sim_speed) - 1
            for _ in range(extra):
                world.step(render=False)

            for f in followers:
                f.advance()
            dispatcher.tick()
            with _cache_lock:
                for f in followers:
                    snap = f.snapshot()
                    _robot_cache[snap["id"]] = snap

            # Slow-motion: sleep to stretch wall-clock time between render frames
            if sim_speed < 1.0:
                time.sleep((1.0 / sim_speed - 1.0) / 60.0)

    _stop_event.set()
    simulation_app.close()


if __name__ == "__main__":
    main()
