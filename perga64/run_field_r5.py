"""Start one R5 trial and collect its terminal and optional PX4 adapter logs."""

import argparse
import json
import os
import signal
import subprocess
import sys
from math import isfinite
from pathlib import Path
from time import sleep, time_ns

from .mesh_preflight import load_roster
from .pose_feed import write_snapshot

PX4_OPTIONS = (
    "namespace", "system_id", "wheelbase_m", "wheel_limit_mps", "yaw_limit_rad_s",
    "standoff_m", "location_margin_m", "source_speed_mps",
)

ACKERMANN_OPTIONS = ("ackermann_wheelbase_m", "ackermann_max_steer_deg", "ackermann_crawl_mps")


def commands(config_path: Path, output: Path, run_id: int, method: str, seed: int,
             duration_s: float, drive: bool) -> tuple[list[str], list[str] | None]:
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("R5 configuration must be a JSON object")
    paths = {}
    for key in ("roster", "pose"):
        value = config.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"configuration is missing {key}")
        paths[key] = config_path.parent / value
    load_roster(paths["roster"])
    frame = config.get("frame_id")
    if not isinstance(frame, str) or not 1 <= len(frame) <= 100:
        raise ValueError("frame_id must contain 1 to 100 characters")
    terminal = [
        sys.executable, "-m", "perga64.mesh_rejoin", "--roster", str(paths["roster"]),
        "--pose", str(paths["pose"]), "--frame-id", frame, "--log", str(output / "ugv-5-rejoin.jsonl"),
        "--duration", str(duration_s), "preview", "--method", method, "--seed", str(seed),
        "--run-id", str(run_id),
    ]
    handoff = config.get("mission_handoff")
    if handoff is not None and not drive:
        raise ValueError("automatic mission handoff requires SITL drive")
    if not drive:
        return terminal, None
    px4 = config.get("px4")
    if not isinstance(px4, dict) or any(key not in px4 for key in PX4_OPTIONS):
        raise ValueError("drive requires all R5 PX4 parameters in the px4 configuration object")
    if px4.get("sitl_only") is not True:
        raise ValueError("PX4 actuation requires px4.sitl_only=true for simulation")
    interpreter = px4.get("python", sys.executable)
    if not isinstance(interpreter, str) or not interpreter:
        raise ValueError("px4.python must be a Python executable path")
    intent_path = str(output / "wheel-command.json")
    terminal.extend(("--command-out", intent_path))
    adapter = [
        interpreter, "-m", "perga64.px4_rover", "--command-file", intent_path,
        "--run-id", str(run_id), "--log", str(output / "ugv-5-px4-setpoints.jsonl"), "--sitl-only",
    ]
    executable = px4.get("registered_executable")
    if isinstance(executable, str) and executable:
        executable = (config_path.parent / executable).resolve()
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError("px4.registered_executable must be an executable file")
        adapter.extend(("--registered-executable", str(executable)))
    elif px4.get("legacy_offboard") is True and executable is None:
        adapter.append("--request-offboard")
    else:
        raise ValueError("SITL drive requires px4.registered_executable or explicit px4.legacy_offboard=true")
    ackermann = any(key in px4 for key in ACKERMANN_OPTIONS)
    if ackermann and ("--registered-executable" not in adapter or any(key not in px4 for key in ACKERMANN_OPTIONS)):
        raise ValueError("Ackermann drive requires all three geometry options and the registered executable")
    if handoff is not None:
        if not isinstance(handoff, dict) or not ackermann:
            raise ValueError("automatic mission handoff requires an Ackermann SITL configuration")
        endpoint = handoff.get("link")
        radius, dwell = handoff.get("radius_m", 1.5), handoff.get("dwell_s", 0.5)
        if (not isinstance(endpoint, str) or not endpoint.startswith("udpin:127.0.0.1:")
                or any(type(value) not in (int, float) or not isfinite(value) or value <= 0
                       for value in (radius, dwell)) or dwell < 0.2):
            raise ValueError("mission handoff requires a dedicated loopback MAVLink link and valid radius/dwell")
        terminal.extend(("--mission-link", endpoint, "--mission-system-id", str(px4["system_id"]),
                         "--reunion-radius-m", str(radius), "--reunion-dwell-s", str(dwell),
                         "--handoff-ready", str(output / "mission-handoff.ready")))
    for key in PX4_OPTIONS + (ACKERMANN_OPTIONS if ackermann else ()):
        value = px4[key]
        if type(value) not in (int, float, str) or (isinstance(value, float) and not isfinite(value)):
            raise ValueError(f"invalid px4.{key}")
        adapter.extend(("--" + key.replace("_", "-"), str(value)))
    return terminal, adapter


def stop_process(process, timeout=2) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        process.send_signal(signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)


def launch(terminal_args, adapter_args) -> int:
    adapter = terminal = None
    registered = adapter_args is not None and "--registered-executable" in adapter_args
    result = 1
    try:
        if adapter_args is not None:
            adapter = subprocess.Popen(adapter_args, start_new_session=True)
        terminal = subprocess.Popen(terminal_args, start_new_session=True)
        ready = (Path(terminal_args[terminal_args.index("--handoff-ready") + 1])
                 if "--handoff-ready" in terminal_args else None)
        while terminal.poll() is None:
            if adapter is not None and adapter.poll() is not None:
                if registered and ready is not None and adapter.returncode == 0 and ready.with_suffix(".pending").is_file():
                    if not ready.exists():
                        ready.touch()
                else:
                    break
            sleep(0.1)
        if terminal.poll() is None:
            print("R5 PX4 adapter exited before the terminal", file=sys.stderr)
        else:
            result = terminal.returncode
    except KeyboardInterrupt:
        result = 130
    finally:
        stop_process(terminal)
        if adapter is not None and adapter.poll() is None and not registered:
            # Give the legacy adapter time to observe the closed command file.
            sleep(0.45)
        stop_process(adapter, timeout=12 if registered else 2)
    if registered and adapter.returncode != 0:
        print("R5 PX4 adapter did not confirm release", file=sys.stderr)
        return 1
    return result


def request_shutdown(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--method", choices=("pergarallynet", "kf_cv"), default="pergarallynet")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--duration", type=float, default=75.0,
                        help="Maximum rejoining time in seconds, before mission tracking")
    parser.add_argument("--drive", action="store_true", help="Start the PX4 adapter for a SITL trial")
    args = parser.parse_args()
    if args.run_id <= 0 or not isfinite(args.duration) or args.duration <= 0:
        parser.error("run ID and finite duration must be positive")
    seed = args.seed if args.seed is not None else time_ns()
    try:
        args.output = args.output.resolve()
        terminal, adapter = commands(args.config, args.output, args.run_id, args.method, seed, args.duration, args.drive)
        args.output.mkdir()
    except (ValueError, OSError) as error:
        parser.error(str(error))
    manifest = {
        "run_id": args.run_id, "method": args.method, "seed": seed, "drive": args.drive,
        "start_utc_ns": time_ns(), "terminal_command": terminal, "px4_command": adapter,
    }
    write_snapshot(args.output / "run.json", manifest)
    signal.signal(signal.SIGTERM, request_shutdown)
    try:
        result = launch(terminal, adapter)
    except OSError as error:
        print(str(error), file=sys.stderr)
        result = 1
    write_snapshot(args.output / "run.json", {**manifest, "end_utc_ns": time_ns(), "exit_code": result})
    raise SystemExit(result)


if __name__ == "__main__":
    main()
