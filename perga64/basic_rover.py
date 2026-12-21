"""Preview front-steered rover commands or run one bounded maneuver in PX4 SITL."""

import argparse
import json
import re
import time
from math import isfinite
from pathlib import Path

from .px4_rover import run_registered

PULSES = {
    "forward": (1, 0),
    "reverse": (-1, 0),
    "left": (1, -1),
    "right": (1, 1),
    "stop": (0, 0),
}

def plan(action: str, speed_mps: float, turn_deg: float, max_steer_deg: float,
         speed_limit_mps: float) -> tuple[float, float]:
    direction, steering_sign = PULSES[action]
    speed = direction * min(speed_mps, speed_limit_mps)
    steering = steering_sign * min(turn_deg, max_steer_deg) / max_steer_deg
    return speed, steering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=PULSES)
    parser.add_argument("--max-steer-deg", type=float, required=True, help="Steering angle matching PX4 RA_MAX_STR_ANG")
    parser.add_argument("--speed-mps", type=float, default=0.22)
    parser.add_argument("--turn-deg", type=float, default=15.0)
    parser.add_argument("--speed-limit-mps", type=float, default=0.30)
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--sitl-only", action="store_true", help="Execute in an isolated PX4 simulator")
    parser.add_argument("--registered-executable", type=Path)
    parser.add_argument("--namespace")
    parser.add_argument("--system-id", type=int)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()

    if not all(isfinite(x) and x > 0 for x in (
        args.max_steer_deg, args.speed_mps, args.turn_deg, args.speed_limit_mps
    )):
        parser.error("command magnitudes and limits must be finite and positive")
    if args.max_steer_deg >= 90:
        parser.error("maximum steering angle must be below 90 degrees")
    if not 0 < args.duration <= 5:
        parser.error("pulse duration must be greater than 0 and at most 5 seconds")
    setpoint = plan(args.action, args.speed_mps, args.turn_deg, args.max_steer_deg, args.speed_limit_mps)
    print(json.dumps({
        "execution": "sitl" if args.sitl_only else "preview", "action": args.action,
        "forward_mps": setpoint[0], "steering_deg": setpoint[1] * args.max_steer_deg,
        "steering_normalized": setpoint[1],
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
        result = run_registered(args, lambda _: setpoint, pulse_s=args.duration, ackermann=True)
    except OSError as error:
        parser.error(str(error))
    raise SystemExit(result)


if __name__ == "__main__":
    main()
