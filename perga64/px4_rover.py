"""Publish R5 speed and yaw-rate setpoints to a namespaced PX4 1.17 differential rover."""

import argparse
import json
import re
import signal
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from math import atan2, copysign, isfinite, radians, tan
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns, sleep, time_ns

from .drive_feed import DriveIntent, read_intent
from .pose_feed import TICK_NS
from .simulation import MAX_WHEEL_SPEED_MPS, WheelCommand

STATUS_MAX_AGE_NS = 600_000_000
PRIME_NS = 1_200_000_000
MODE_TIMEOUT_NS = 3_000_000_000
STOP = (0.0, 0.0)


@dataclass(frozen=True)
class RoverLimits:
    wheelbase_m: float
    wheel_mps: float
    yaw_rad_s: float
    standoff_m: float
    location_margin_m: float
    source_speed_mps: float

    def setpoint(self, intent: DriveIntent) -> tuple[float, float]:
        if not intent.pursuing:
            return STOP
        lower_separation = (intent.separation_m - self.location_margin_m
                            - self.source_speed_mps * intent.source_age_s)
        if lower_separation <= self.standoff_m:
            return STOP
        return bounded_setpoint(intent.wheels, self.wheelbase_m, self.wheel_mps, self.yaw_rad_s)


@dataclass(frozen=True)
class AckermannGeometry:
    axle_spacing_m: float
    max_steer_rad: float
    crawl_mps: float

    def from_twist(self, speed: float, yaw_ned: float) -> tuple[float, float]:
        if yaw_ned == 0.0:
            return speed, 0.0
        min_turn_radius = self.axle_spacing_m / tan(self.max_steer_rad)
        if abs(speed) < self.crawl_mps and abs(speed) < abs(yaw_ned) * min_turn_radius:
            # A turn-in-place command becomes a short forward arc unless reverse
            # was requested. A zero twist from the stop guard stays zero.
            speed = copysign(self.crawl_mps, speed) if speed != 0.0 else self.crawl_mps
        angle = atan2(self.axle_spacing_m * yaw_ned, abs(speed))
        if speed < 0.0:
            angle = -angle
        return speed, max(-1.0, min(1.0, angle / self.max_steer_rad))


def bounded_setpoint(wheels: WheelCommand, track_m: float, wheel_limit: float,
                     yaw_limit: float) -> tuple[float, float]:
    left, right = wheels.left_mps, wheels.right_mps
    forward = (left + right) / 2
    yaw_ned = (left - right) / track_m
    if not isfinite(yaw_ned):
        return STOP
    scale = max(1.0, max(abs(left), abs(right)) / min(wheel_limit, MAX_WHEEL_SPEED_MPS),
                abs(yaw_ned) / yaw_limit)
    return forward / scale, yaw_ned / scale


def run_ros(args, limits: RoverLimits, output) -> None:
    import rclpy
    from px4_msgs.msg import OffboardControlMode, RoverAttitudeSetpoint, RoverRateSetpoint
    from px4_msgs.msg import RoverSpeedSetpoint, VehicleCommand, VehicleStatus
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    def audit(event, **details):
        if output is not None:
            print(json.dumps({"tick": time_ns() // TICK_NS, "run_id": args.run_id,
                              "event": event, **details}), file=output)

    class Bridge(Node):
        def __init__(self):
            super().__init__("perga_r5_rover_bridge")
            prefix = f"/{args.namespace}/fmu"
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                             durability=DurabilityPolicy.VOLATILE)
            self.mode = self.create_publisher(OffboardControlMode, f"{prefix}/in/offboard_control_mode", qos)
            self.speed = self.create_publisher(RoverSpeedSetpoint, f"{prefix}/in/rover_speed_setpoint", qos)
            self.rate = self.create_publisher(RoverRateSetpoint, f"{prefix}/in/rover_rate_setpoint", qos)
            self.attitude = self.create_publisher(RoverAttitudeSetpoint, f"{prefix}/in/rover_attitude_setpoint", qos)
            self.command = self.create_publisher(VehicleCommand, f"{prefix}/in/vehicle_command", qos)
            self.create_subscription(VehicleStatus, f"{prefix}/out/vehicle_status_v1", self.on_status, qos)
            self.status = None
            self.status_ns = 0
            self.primed_ns = self.requested_ns = None
            self.offboard = self.latched = False
            self.create_timer(0.1, self.cycle)

        def on_status(self, status):
            if status.system_id == args.system_id and status.vehicle_type == VehicleStatus.VEHICLE_TYPE_ROVER:
                if self.status is not None and status.timestamp < self.status.timestamp:
                    self.halt("PX4 timestamp moved backwards")
                self.status, self.status_ns = status, monotonic_ns()

        def setpoints(self, forward, yaw_ned):
            timestamp = self.get_clock().now().nanoseconds // 1_000
            self.attitude.publish(RoverAttitudeSetpoint(timestamp=timestamp, yaw_setpoint=float("nan")))
            self.speed.publish(RoverSpeedSetpoint(timestamp=timestamp, speed_body_x=forward, speed_body_y=float("nan")))
            self.rate.publish(RoverRateSetpoint(timestamp=timestamp, yaw_rate_setpoint=yaw_ned))
            audit("setpoint", forward_mps=forward, yaw_ned_rad_s=yaw_ned, offboard=self.offboard)

        def heartbeat(self):
            timestamp = self.get_clock().now().nanoseconds // 1_000
            self.mode.publish(OffboardControlMode(timestamp=timestamp, velocity=True))

        def halt(self, reason):
            if not self.latched:
                if self.offboard and self.status is not None and self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                    self.setpoints(*STOP)
                self.latched = True
                self.get_logger().warning(f"Setpoint stream stopped: {reason}")
                audit("stream_stopped", reason=reason)

        def cycle(self):
            if self.latched:
                return
            now = monotonic_ns()
            status = self.status
            healthy = (status is not None and now - self.status_ns <= STATUS_MAX_AGE_NS
                       and status.arming_state == VehicleStatus.ARMING_STATE_ARMED and not status.failsafe)
            intent = read_intent(args.command_file, time_ns() // TICK_NS, args.run_id)
            if not healthy or intent is None:
                if self.offboard or self.requested_ns is not None:
                    self.halt("vehicle status or local command unavailable")
                self.primed_ns = None
                return
            if status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                if self.primed_ns is None or now - self.primed_ns < PRIME_NS:
                    self.halt("Offboard was entered without a primed R5 bridge")
                    return
                if not self.offboard:
                    self.get_logger().info("R5 entered Offboard")
                    audit("offboard_entered")
                self.offboard = True
                self.setpoints(*limits.setpoint(intent))
                self.heartbeat()
                return
            if self.offboard:
                self.halt("PX4 left Offboard")
                return
            if self.requested_ns is not None and now - self.requested_ns >= MODE_TIMEOUT_NS:
                self.halt("PX4 did not confirm Offboard")
                return
            if status.nav_state != VehicleStatus.NAVIGATION_STATE_AUTO_LOITER or limits.setpoint(intent) == STOP:
                self.primed_ns = None
                return
            if self.primed_ns is None:
                self.primed_ns = now
            self.setpoints(*STOP)
            self.heartbeat()
            if args.request_offboard and self.requested_ns is None and now - self.primed_ns >= PRIME_NS:
                timestamp = self.get_clock().now().nanoseconds // 1_000
                self.command.publish(VehicleCommand(timestamp=timestamp, command=VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                                                   param1=1.0, param2=6.0, target_system=args.system_id,
                                                   target_component=1, source_system=args.system_id,
                                                   source_component=191, from_external=True))
                self.requested_ns = now
                self.get_logger().info("Requested Offboard for the armed R5 in Hold")
                audit("offboard_requested", system_id=args.system_id)

    rclpy.init()
    node = Bridge()
    audit("bridge_started", namespace=args.namespace, system_id=args.system_id)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.halt("bridge shutdown")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def run_registered(args, setpoint_for_tick, *, pulse_s: float | None = None, ackermann=False) -> int:
    # The native mode only sees locally validated, bounded commands.
    with TemporaryDirectory(prefix="perga-r5-") as directory:
        feed = Path(directory) / "setpoint"
        pending = feed.with_suffix(".tmp")
        with args.log.open("x", encoding="utf-8"):
            pass
        stopping = False

        def request_stop(*_):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        command = [
            str(args.registered_executable), "--sitl-only", args.namespace,
            str(args.system_id), str(args.run_id), str(feed), str(args.log),
        ]
        if ackermann:
            command.append("--ackermann")
        with subprocess.Popen(command) as mode:
            started = monotonic()
            deadline = None
            timed_out = False
            try:
                while not stopping and mode.poll() is None:
                    if pulse_s is not None:
                        now = monotonic()
                        if deadline is None:
                            if '"event":"registered_mode_entered"' in args.log.read_text(encoding="utf-8"):
                                deadline = now + pulse_s
                            elif now - started >= 18:
                                timed_out = True
                                break
                        elif now >= deadline:
                            break
                    tick = time_ns() // TICK_NS
                    setpoint = setpoint_for_tick(tick)
                    if setpoint is None:
                        feed.unlink(missing_ok=True)
                    else:
                        speed, steering = setpoint
                        pending.write_text(f"{args.run_id} {tick} {speed} {steering}\n", encoding="ascii")
                        pending.replace(feed)
                    sleep(0.025)
                if mode.poll() is not None:
                    if (pulse_s is not None and not stopping and not mode.returncode
                            and (deadline is None or monotonic() < deadline)):
                        print("PX4 released the registered mode before the pulse ended", file=sys.stderr)
                        return 1
                    return mode.returncode
            finally:
                feed.unlink(missing_ok=True)
                if mode.poll() is None:
                    feed.with_suffix(".stop").touch()
                    # Let PX4 observe zero speed and confirm Hold before the mode exits.
                    try:
                        mode.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        mode.terminate()
                        try:
                            mode.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            mode.kill()
                            mode.wait()
            if mode.returncode:
                print("Registered PX4 mode exited without confirmed release", file=sys.stderr)
            if timed_out:
                print("PX4 did not enter the registered mode", file=sys.stderr)
            return mode.returncode or int(timed_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sitl-only", action="store_true", help="Confirm this adapter is connected to a simulator")
    parser.add_argument("--command-file", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--namespace", required=True, help="Dedicated ROS 2 namespace for R5")
    parser.add_argument("--system-id", type=int, required=True)
    parser.add_argument("--wheelbase-m", type=float, required=True, help="Virtual wheel track for the differential policy outputs")
    parser.add_argument("--wheel-limit-mps", type=float, required=True)
    parser.add_argument("--yaw-limit-rad-s", type=float, required=True)
    parser.add_argument("--standoff-m", type=float, required=True, help="Minimum spacing including braking allowance")
    parser.add_argument("--location-margin-m", type=float, required=True, help="Combined position error allowance")
    parser.add_argument("--source-speed-mps", type=float, required=True, help="Upper bound on the source rover's speed")
    parser.add_argument("--log", type=Path, help="Write PX4 setpoints and mode decisions as JSONL")
    parser.add_argument("--ackermann-wheelbase-m", type=float, help="Physical front-to-rear axle spacing")
    parser.add_argument("--ackermann-max-steer-deg", type=float, help="Steering limit matching PX4 RA_MAX_STR_ANG")
    parser.add_argument("--ackermann-crawl-mps", type=float, help="Arc speed for otherwise infeasible pivot commands")
    parser.add_argument("--registered-executable", type=Path, help="Built ROS 2 registered mode executable for SITL")
    parser.add_argument("--request-offboard", action="store_true", help="Request R5 Offboard once from armed Hold")
    args = parser.parse_args()
    if not args.sitl_only:
        parser.error("PX4 actuation is available only for SITL testing")
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", args.namespace):
        parser.error("provide a single nonempty ROS namespace for R5")
    if args.run_id <= 0 or not 1 <= args.system_id <= 255:
        parser.error("run ID and PX4 system ID must be positive, and system ID must be at most 255")
    values = (args.wheelbase_m, args.wheel_limit_mps, args.yaw_limit_rad_s, args.standoff_m,
              args.location_margin_m, args.source_speed_mps)
    if not all(isfinite(value) and value > 0 for value in values):
        parser.error("rover geometry, limits and allowances must be finite and positive")
    ackermann = None
    steering_values = (args.ackermann_wheelbase_m, args.ackermann_max_steer_deg, args.ackermann_crawl_mps)
    if any(value is not None for value in steering_values):
        if args.registered_executable is None:
            parser.error("Ackermann drive requires the registered PX4 adapter")
        if not all(value is not None and isfinite(value) and value > 0 for value in steering_values):
            parser.error("Ackermann drive requires positive finite wheelbase, steering limit and crawl speed")
        if args.ackermann_max_steer_deg >= 90:
            parser.error("Ackermann steering limit must be below 90 degrees")
        if args.ackermann_crawl_mps > min(args.wheel_limit_mps, MAX_WHEEL_SPEED_MPS):
            parser.error("Ackermann crawl speed exceeds the configured speed limit")
        ackermann = AckermannGeometry(args.ackermann_wheelbase_m, radians(args.ackermann_max_steer_deg),
                                      args.ackermann_crawl_mps)
    if args.registered_executable is not None:
        if args.log is None or args.request_offboard:
            parser.error("registered mode requires --log and cannot request Offboard")
        limits = RoverLimits(*values)

        def from_rejoin(tick):
            intent = read_intent(args.command_file, tick, args.run_id)
            if intent is None:
                return None
            twist = limits.setpoint(intent)
            return ackermann.from_twist(*twist) if ackermann is not None else twist

        raise SystemExit(run_registered(args, from_rejoin, ackermann=ackermann is not None))
    try:
        context = args.log.open("x", encoding="utf-8", buffering=1) if args.log is not None else nullcontext()
        with context as output:
            run_ros(args, RoverLimits(*values), output)
    except ImportError as error:
        parser.error(f"source ROS 2 and the matching PX4 v1.17 px4_msgs workspace: {error}")


if __name__ == "__main__":
    main()
