"""Preview four-wheel skid-steer commands or run one bounded maneuver in PX4 SITL."""

import argparse
import json
import re
import time
from math import isfinite
from pathlib import Path

from .px4_rover import bounded_setpoint, run_registered
from .simulation import WheelCommand

PULSES = {
    "forward": (1, 0),
    "reverse": (-1, 0),
    "left": (0, -1),
    "right": (0, 1),
    "stop": (0, 0),
}
WHEEL_NAMES = ("front_left", "rear_left", "front_right", "rear_right")


def plan(action: str, track_m: float, speed_mps: float, turn_rad_s: float,
         wheel_limit: float, yaw_limit: float) -> tuple[dict[str, float], tuple[float, float]]:
    forward_sign, yaw_sign = PULSES[action]
    forward = forward_sign * speed_mps
    yaw_ned = yaw_sign * turn_rad_s
    half_difference = track_m * yaw_ned / 2
    target = WheelCommand(forward + half_difference, forward - half_difference)
    speed, yaw = bounded_setpoint(target, track_m, wheel_limit, yaw_limit)
    left, right = speed + track_m * yaw / 2, speed - track_m * yaw / 2
    return dict(zip(WHEEL_NAMES, (left, left, right, right))), (speed, yaw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=PULSES)
    parser.add_argument("--track-m", type=float, required=True)
    parser.add_argument("--speed-mps", type=float, default=0.22)
    parser.add_argument("--turn-rad-s", type=float, default=0.55)
    parser.add_argument("--wheel-limit-mps", type=float, default=0.30)
    parser.add_argument("--yaw-limit-rad-s", type=float, default=0.75)
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--sitl-only", action="store_true", help="Execute in an isolated PX4 simulator")
    parser.add_argument("--registered-executable", type=Path)
    parser.add_argument("--namespace")
    parser.add_argument("--system-id", type=int)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()

    if not all(isfinite(x) and x > 0 for x in (
        args.track_m, args.speed_mps, args.turn_rad_s, args.wheel_limit_mps, args.yaw_limit_rad_s
    )):
        parser.error("track, command magnitudes and limits must be finite and positive")
    if not 0 < args.duration <= 5:
        parser.error("pulse duration must be greater than 0 and at most 5 seconds")
    wheels, setpoint = plan(args.action, args.track_m, args.speed_mps, args.turn_rad_s,
                            args.wheel_limit_mps, args.yaw_limit_rad_s)
    print(json.dumps({
        "execution": "sitl" if args.sitl_only else "preview", "action": args.action,
        "nominal_wheels_mps": wheels, "forward_mps": setpoint[0], "yaw_ned_rad_s": setpoint[1],
        "duration_s": args.duration,
    }, indent=2), flush=True)
    if not args.sitl_only:
        return
    if args.action == "stop":
        parser.error("stop an active SITL pulse with Ctrl+C in its terminal")
    if (args.registered_executable is None or args.log is None
            or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", args.namespace or "")
            or args.system_id is None or not 1 <= args.system_id <= 255):
        parser.error("SITL requires the registered executable, log, namespace and system ID")
    args.registered_executable = args.registered_executable.resolve()
    args.run_id = time.time_ns()
    try:
        result = run_registered(args, lambda _: setpoint, pulse_s=args.duration)
    except OSError as error:
        parser.error(str(error))
    raise SystemExit(result)


if __name__ == "__main__":
    main()
