"""
Isaac Sim JSON state exporter.
Run alongside isaac_sim_warehouse.py (or after world.reset()) to stream robot
positions into simulation_state.json every second.

Usage inside Isaac Sim Python environment:
    Import and call start_export(world, followers) from isaac_sim_warehouse.py,
    or run as a standalone Isaac Sim extension script.
"""

import json
import threading
import time
from pathlib import Path

STATE_FILE = Path(__file__).parent / "simulation_state.json"

_stop_event = threading.Event()
_export_thread: threading.Thread | None = None


def _collect(followers) -> dict:
    robots = []
    for follower in followers:
        pos_np, _ = follower.robot.get_world_pose()
        pos = [round(float(v), 3) for v in pos_np[:3]]
        robots.append(
            {
                "id": follower.robot.name,
                "position": pos,
                "status": follower.status,
                "target": follower.current_target_name,
            }
        )
    return {"robots": robots}


def _run_export(followers, interval: float):
    while not _stop_event.is_set():
        try:
            state = _collect(followers)
            STATE_FILE.write_text(json.dumps(state, indent=2))
        except Exception as exc:
            print(f"[state_exporter] Warning: {exc}")
        time.sleep(interval)


def start_export(followers, interval: float = 1.0):
    """Start background thread that writes simulation_state.json every `interval` seconds."""
    global _export_thread
    _stop_event.clear()
    _export_thread = threading.Thread(
        target=_run_export,
        args=(followers, interval),
        daemon=True,
        name="state-exporter",
    )
    _export_thread.start()
    print(f"[state_exporter] Exporting to {STATE_FILE} every {interval}s")


def stop_export():
    """Signal the exporter thread to stop."""
    _stop_event.set()
    if _export_thread is not None:
        _export_thread.join(timeout=3.0)
    print("[state_exporter] Stopped.")
