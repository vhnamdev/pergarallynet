"""Local, expiring wheel-command handoff from the reunion terminal to a rover adapter."""

import json
from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path

from .footprint import Footprint
from .pose_feed import POSE_MAX_AGE_TICKS, TICK_NS, PoseReading, write_snapshot
from .rejoin_election import SOURCE_TIMEOUT_TICKS
from .simulation import MAX_WHEEL_SPEED_MPS, WheelCommand

COMMAND_MAX_AGE_TICKS = 3
ZERO_WHEELS = WheelCommand(0.0, 0.0)


@dataclass(frozen=True)
class DriveIntent:
    wheels: WheelCommand
    separation_m: float | None
    source_age_s: float | None

    @property
    def pursuing(self) -> bool:
        return self.separation_m is not None


def write_intent(path: Path, tick: int, run_id: int, wheels: WheelCommand = ZERO_WHEELS, *,
                 pose: PoseReading | None = None, mark: Footprint | None = None,
                 session_open: bool = True) -> None:
    pursuit = pose is not None and mark is not None
    write_snapshot(path, {
        "version": 1, "vehicle": "ugv-5", "run_id": run_id, "tick": tick,
        "state": "drive" if pursuit else "hold" if session_open else "closed",
        "left_mps": wheels.left_mps, "right_mps": wheels.right_mps,
        "pose_tick": pose.tick if pursuit else None,
        "source_tick": mark.tick if pursuit else None,
        "separation_m": hypot(mark.x_m - pose.pose.x_m, mark.y_m - pose.pose.y_m) if pursuit else None,
    })


def read_intent(path: Path, tick: int, run_id: int) -> DriveIntent | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(value, dict) or value.get("version") != 1
                or value.get("vehicle") != "ugv-5" or value.get("run_id") != run_id):
            return None
        stamp = value["tick"]
        if type(stamp) is not int or not 0 <= tick - stamp <= COMMAND_MAX_AGE_TICKS:
            return None
        if value["state"] == "hold":
            return DriveIntent(ZERO_WHEELS, None, None)
        if value["state"] != "drive":
            return None
        pose_tick, source_tick = value["pose_tick"], value["source_tick"]
        if (type(pose_tick) is not int or not 0 <= tick - pose_tick
                or type(source_tick) is not int or not 0 <= tick - source_tick):
            return None
        if tick - pose_tick > POSE_MAX_AGE_TICKS or tick - source_tick >= SOURCE_TIMEOUT_TICKS:
            return DriveIntent(ZERO_WHEELS, None, None)
        left, right, separation = (value[key] for key in ("left_mps", "right_mps", "separation_m"))
        if not all(type(number) in (int, float) and isfinite(number) for number in (left, right, separation)):
            return None
        if separation < 0 or max(abs(left), abs(right)) > MAX_WHEEL_SPEED_MPS:
            return None
        return DriveIntent(WheelCommand(left, right), separation, (tick - source_tick + 1) * TICK_NS / 1e9)
    except (OSError, ValueError, KeyError, OverflowError):
        return None
