"""
Standalone robot simulator — mimics Isaac Sim output without requiring Isaac Sim.
Writes simulation_state.json every second with two robots moving between waypoints.
"""

import json
import math
import signal
import sys
import time
from pathlib import Path

STATE_FILE = Path(__file__).parent / "simulation_state.json"

WAYPOINTS = {
    "Dock":    [0.0, 0.0, 0.0],
    "Shelf_A": [5.0, 3.0, 0.0],
    "Shelf_B": [5.0, -3.0, 0.0],
}

ROBOT_ROUTES = {
    "robot_1": ["Dock", "Shelf_A", "Dock"],
    "robot_2": ["Dock", "Shelf_B", "Dock"],
}

TRAVEL_TIME = 5.0   # seconds per leg
DWELL_TIME  = 1.5   # seconds at each waypoint


def interpolate(a: list, b: list, t: float) -> list:
    return [round(a[i] + (b[i] - a[i]) * t, 3) for i in range(3)]


class RobotState:
    def __init__(self, robot_id: str, route: list[str]):
        self.robot_id = robot_id
        self.route = route
        self.leg_index = 0          # current route segment
        self.leg_start = time.time()
        self.at_waypoint = True
        self.dwell_start = time.time()

    def update(self) -> dict:
        now = time.time()
        route = self.route
        n = len(route)

        if self.at_waypoint:
            elapsed = now - self.dwell_start
            if elapsed >= DWELL_TIME:
                # start moving to next waypoint
                self.leg_index = (self.leg_index + 1) % n
                self.leg_start = now
                self.at_waypoint = False

            wp = route[self.leg_index]
            pos = WAYPOINTS[wp]
            next_wp = route[(self.leg_index + 1) % n]
            return {
                "id": self.robot_id,
                "position": pos[:],
                "status": "idle",
                "target": next_wp,
            }

        else:
            elapsed = now - self.leg_start
            t = min(elapsed / TRAVEL_TIME, 1.0)
            prev_wp = route[(self.leg_index - 1) % n]
            curr_wp = route[self.leg_index]
            pos = interpolate(WAYPOINTS[prev_wp], WAYPOINTS[curr_wp], t)

            if t >= 1.0:
                self.at_waypoint = True
                self.dwell_start = now

            next_wp = route[(self.leg_index + 1) % n]
            return {
                "id": self.robot_id,
                "position": pos,
                "status": "moving",
                "target": curr_wp,
            }


def run():
    robots = [
        RobotState("robot_1", ROBOT_ROUTES["robot_1"]),
        RobotState("robot_2", ROBOT_ROUTES["robot_2"]),
    ]

    def handle_stop(sig, frame):
        print("\nSimulator stopped.")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    print(f"Robot simulator running. Writing to {STATE_FILE}")
    print("Press Ctrl+C to stop.\n")

    while True:
        state = {"robots": [r.update() for r in robots]}
        STATE_FILE.write_text(json.dumps(state, indent=2))

        for r in state["robots"]:
            pos = r["position"]
            print(
                f"  {r['id']}: {r['status']:6s} → {r['target']:7s}  "
                f"pos=({pos[0]:5.2f}, {pos[1]:5.2f}, {pos[2]:4.1f})"
            )
        print()

        time.sleep(1.0)


if __name__ == "__main__":
    run()
