"""Score a 4+1 trial from timestamped local poses, recovery logs and PX4 setpoints."""

import argparse
import json
from bisect import bisect_left
from collections import Counter
from math import ceil, hypot, isfinite
from pathlib import Path

from .mesh_preflight import FOLLOWER, MISSION_ROVERS
from .simulation import DT


def read_log(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or any(not isinstance(row, dict) or type(row.get("tick")) is not int
                       or not isinstance(row.get("event"), str) for row in rows):
        raise ValueError(f"{path} is missing timestamped experiment events")
    return rows


class PoseSeries:
    def __init__(self, rows):
        points = {}
        for row in rows:
            if row["event"] != "pose_sample":
                continue
            tick, x_m, y_m = row["measurement_tick"], row["x_m"], row["y_m"]
            if type(tick) is not int or not all(isfinite(value) for value in (x_m, y_m)):
                raise ValueError("pose samples must have integer timestamps and finite coordinates")
            points[tick] = x_m, y_m
        self.points = points
        self.ticks = sorted(points)

    def at(self, tick: int, max_gap_ticks: int) -> tuple[float, float] | None:
        if tick in self.points:
            return self.points[tick]
        index = bisect_left(self.ticks, tick)
        if index == 0 or index == len(self.ticks):
            return None
        before, after = self.ticks[index - 1:index + 1]
        if after - before > max_gap_ticks:
            return None
        fraction = (tick - before) / (after - before)
        a, b = self.points[before], self.points[after]
        return (a[0] + fraction * (b[0] - a[0]), a[1] + fraction * (b[1] - a[1]))


def elapsed(start, end):
    return None if start is None or end is None else round((end - start) * DT, 4)


def first_tick(rows, name):
    return next((row["tick"] for row in rows if row["event"] == name), None)


def score(follower, mission_logs, px4, *, radius_m, dwell_ticks, horizon_ticks, max_gap_ticks) -> dict:
    header = follower[0]
    if (header["event"] != "terminal_started" or header.get("vehicle") != FOLLOWER
            or header.get("role") != "preview"):
        raise ValueError("follower log must start with the R5 preview terminal header")
    if header.get("method") not in ("pergarallynet", "kf_cv"):
        raise ValueError("follower log must include the selected controller method")
    run_id, frame_id = header["run_id"], header["frame_id"]
    poses = {FOLLOWER: PoseSeries(follower)}
    for rows in mission_logs:
        source = rows[0]
        vehicle = source.get("vehicle")
        if (source["event"] != "terminal_started" or source.get("role") != "source"
                or vehicle not in MISSION_ROVERS or vehicle in poses):
            raise ValueError("mission logs must have a distinct R1 through R4 header")
        if source.get("run_id") != run_id or source.get("frame_id") != frame_id:
            raise ValueError("rover logs must share the same run ID and coordinate frame")
        poses[vehicle] = PoseSeries(rows)

    start = header["tick"]
    deadline = start + horizon_ticks
    outcomes = {
        "run_id": run_id, "method": header["method"], "seed": header.get("seed"), "frame_id": frame_id,
        "radius_m": radius_m, "dwell_s": elapsed(0, dwell_ticks), "horizon_s": elapsed(0, horizon_ticks),
        "pose_gap_s": elapsed(0, max_gap_ticks),
        "request_to_first_ack_s": elapsed(first_tick(follower, "request_sent"), first_tick(follower, "ack_accepted")),
        "terminal_to_first_ack_s": elapsed(start, first_tick(follower, "ack_accepted")),
        "terminal_to_first_beacon_s": elapsed(start, first_tick(follower, "beacon_accepted")),
        "terminal_to_first_preview_s": elapsed(start, first_tick(follower, "preview_started")),
        "sources_selected": [row["source"] for row in follower if row["event"] == "source_selected"],
        "failovers": [],
    }
    lost = None
    for row in follower:
        if row["event"] == "source_lost":
            if lost is not None:
                outcomes["failovers"].append({"former": lost["source"], "next": None, "resume_s": None})
            lost = row
        if lost is not None and row["event"] == "preview_started":
            outcomes["failovers"].append({"former": lost["source"], "next": row["source"],
                                          "resume_s": elapsed(lost["tick"], row["tick"])})
            lost = None
    if lost is not None:
        outcomes["failovers"].append({"former": lost["source"], "next": None, "resume_s": None})

    if px4 is not None:
        if px4[0]["event"] != "bridge_started" or any(row.get("run_id") != run_id for row in px4):
            raise ValueError("PX4 log must have a bridge header and matching run ID")
    motion = next((
        row["tick"] for row in (px4 or [])
        if row["event"] == "setpoint" and (row.get("mode_active") or row.get("offboard"))
        and (row["forward_mps"] != 0 or row.get("yaw_ned_rad_s", 0) != 0)
        and start <= row["tick"] <= deadline
    ), None)
    outcomes.update(terminal_to_first_motion_setpoint_s=elapsed(start, motion),
                    terminal_to_reunion_s=None, motion_setpoint_to_reunion_s=None,
                    reunion_source=None, min_separation_m=None, pose_pair_coverage=None,
                    pose_pair_coverage_by_source={})
    if motion is None:
        outcomes["status"] = "preview_only" if px4 is None else "no_motion_setpoint"
        return outcomes

    ended = first_tick(follower, "terminal_stopped")
    bridge_stopped = first_tick(px4, "stream_stopped")
    stop_tick = min(ended if ended is not None else follower[-1]["tick"],
                    bridge_stopped if bridge_stopped is not None else px4[-1]["tick"], deadline)
    switches = iter(sorted((row for row in follower if row["event"] in (
        "source_selected", "source_lost", "preview_started",
    )),
                           key=lambda row: row["tick"]))
    next_switch = next(switches, None)
    source_id = inside_since = None
    eligible_by_source: Counter[str] = Counter()
    paired_by_source: Counter[str] = Counter()
    closest = None
    for tick in range(motion, stop_tick + 1):
        while next_switch is not None and next_switch["tick"] <= tick:
            source_id = next_switch["source"] if next_switch["event"] == "preview_started" else None
            inside_since = None
            next_switch = next(switches, None)
        if source_id is None:
            continue
        eligible_by_source[source_id] += 1
        follower_xy = poses[FOLLOWER].at(tick, max_gap_ticks)
        source_xy = poses[source_id].at(tick, max_gap_ticks) if source_id in poses else None
        if follower_xy is None or source_xy is None:
            inside_since = None
            continue
        paired_by_source[source_id] += 1
        distance = hypot(follower_xy[0] - source_xy[0], follower_xy[1] - source_xy[1])
        closest = distance if closest is None else min(closest, distance)
        if distance > radius_m:
            inside_since = None
            continue
        if inside_since is None:
            inside_since = tick
        if tick - inside_since >= dwell_ticks and outcomes["reunion_source"] is None:
            outcomes.update(terminal_to_reunion_s=elapsed(start, tick),
                            motion_setpoint_to_reunion_s=elapsed(motion, tick), reunion_source=source_id)
    outcomes["min_separation_m"] = round(closest, 4) if closest is not None else None
    eligible, paired = eligible_by_source.total(), paired_by_source.total()
    outcomes["pose_pair_coverage"] = round(paired / eligible, 4) if eligible else None
    outcomes["pose_pair_coverage_by_source"] = {
        source: round(paired_by_source[source] / count, 4) for source, count in eligible_by_source.items()
    }
    if outcomes["reunion_source"] is not None:
        outcomes["status"] = "rejoined"
    elif stop_tick < deadline or paired < eligible or not eligible:
        outcomes["status"] = "indeterminate"
    else:
        outcomes["status"] = "timeout"
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follower-log", type=Path, required=True)
    parser.add_argument("--mission-logs", type=Path, nargs="*", default=[])
    parser.add_argument("--px4-log", type=Path)
    parser.add_argument("--radius-m", type=float, required=True)
    parser.add_argument("--dwell-s", type=float, required=True)
    parser.add_argument("--horizon-s", type=float, default=75.0)
    parser.add_argument("--max-pose-gap-s", type=float, default=0.3)
    args = parser.parse_args()
    if not all(isfinite(value) and value > 0 for value in (args.radius_m, args.dwell_s, args.horizon_s,
                                                            args.max_pose_gap_s)):
        parser.error("scoring thresholds must be finite and positive")
    if ceil(args.dwell_s / DT) > round(args.horizon_s / DT):
        parser.error("dwell time must fit within the scoring horizon")
    try:
        results = score(read_log(args.follower_log), [read_log(path) for path in args.mission_logs],
                        read_log(args.px4_log) if args.px4_log is not None else None, radius_m=args.radius_m,
                        dwell_ticks=ceil(args.dwell_s / DT), horizon_ticks=round(args.horizon_s / DT),
                        max_gap_ticks=round(args.max_pose_gap_s / DT))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
