"""The shared local pose file consumed by the reunion terminal."""

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from .simulation import DT, Pose

TICK_NS = round(DT * 1e9)
POSE_MAX_AGE_TICKS = 5


@dataclass(frozen=True)
class PoseReading:
    tick: int
    pose: Pose
    yaw_rate_rad_s: float


def read_pose(path: Path, frame_id: str, tick: int) -> PoseReading | None:
    """Read an atomically replaced pose snapshot in the configured shared frame."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("frame_id") != frame_id or value.get("valid") is False:
            return None
        stamp = value["tick"]
        values = [value[key] for key in ("x_m", "y_m", "heading_rad", "yaw_rate_rad_s")]
        if (type(stamp) is not int or not 0 <= tick - stamp <= POSE_MAX_AGE_TICKS
                or not all(type(number) in (int, float) and isfinite(number) for number in values)):
            return None
    except (OSError, ValueError, KeyError, OverflowError):
        return None
    return PoseReading(stamp, Pose(*values[:3]), values[3])


def write_snapshot(path: Path, snapshot: dict) -> None:
    file = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", mode="w", encoding="utf-8", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            json.dump(snapshot, file, allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
