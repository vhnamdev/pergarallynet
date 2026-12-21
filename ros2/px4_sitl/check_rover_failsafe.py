"""Fault-inject the R5 adapter on an isolated Gazebo rover and observe PX4 over MAVLink."""

import argparse
import json
import math
import os
import select
import signal
import socket
import struct
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep, time_ns

from pymavlink import mavutil

from perga64.drive_feed import write_intent
from perga64.footprint import Footprint
from perga64.pose_feed import TICK_NS, PoseReading
from perga64.simulation import Pose, WheelCommand


def px4_mode(heartbeat):
    mode = heartbeat.custom_mode
    return (mode >> 16) & 255, (mode >> 24) & 255


HOLD = (4, 3)
RETURN = (4, 5)


class Relay:
    def __init__(self, socket_, agent_port):
        self.socket = socket_
        self.agent = ("127.0.0.1", agent_port)
        self.client = None
        self.blocked = False
        self.dropped = [0, 0]
        self.socket.setblocking(False)

    def run(self, stop):
        while not stop.is_set():
            readable, _, _ = select.select([self.socket], [], [], 0.05)
            if not readable:
                continue
            packet, sender = self.socket.recvfrom(65535)
            from_agent = sender == self.agent
            if not from_agent:
                self.client = sender
            if self.blocked:
                self.dropped[int(from_agent)] += 1
            elif from_agent:
                if self.client is not None:
                    self.socket.sendto(packet, self.client)
            else:
                self.socket.sendto(packet, self.agent)


def command(link, number, *args):
    parameters = [*args, *([0] * (7 - len(args)))]
    link.mav.command_long_send(1, 1, number, 0, *parameters)


def observe(args, stack):
    identity = json.loads(subprocess.check_output(["docker", "inspect", args.container], text=True))[0]
    if (not identity["State"]["Running"] or identity["HostConfig"]["NetworkMode"] != "host"
            or "gz_r1_rover" not in identity["Config"]["Cmd"][-1]
            or f"PX4_UXRCE_DDS_PORT={args.relay_port}" not in identity["Config"]["Env"]
            or f"PX4_UXRCE_DDS_NS={args.namespace}" not in identity["Config"]["Env"]
            or "PX4_PARAM_COM_RVR_EXT_HLD=1" not in identity["Config"]["Env"]):
        raise RuntimeError("Start the dedicated patched Gazebo container before running this test")

    relay_socket = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
    relay_socket.bind(("127.0.0.1", args.relay_port))
    relay = Relay(relay_socket, args.agent_port)
    stop_relay = Event()
    relay_thread = Thread(target=relay.run, args=(stop_relay,))
    relay_thread.start()
    stack.callback(relay_thread.join)
    stack.callback(stop_relay.set)
    link = mavutil.mavlink_connection("udpin:127.0.0.1:14550", source_system=255)
    stack.callback(link.close)

    args.output.mkdir()
    intent = args.output / "wheel-command.json"
    state = {}
    modes = []
    last_tick = None
    child = None

    def pump(timeout, predicate, feed=False):
        nonlocal last_tick
        end = monotonic() + timeout
        while monotonic() < end:
            for _ in range(80):
                sample = link.recv_match(blocking=False)
                if sample is None:
                    break
                if sample.get_srcSystem() != 1 or sample.get_srcComponent() != 1:
                    continue
                kind = sample.get_type()
                if kind == "PARAM_VALUE" and sample.param_id != "COM_RVR_EXT_HLD":
                    continue
                state[kind] = (sample, monotonic())
                if kind == "HEARTBEAT":
                    modes.append((monotonic(), px4_mode(sample)))
            tick = time_ns() // TICK_NS
            if feed and tick != last_tick:
                write_intent(intent, tick, 10, WheelCommand(0.26, 0.20),
                             pose=PoseReading(tick, Pose(0.0, 0.0, 0.0), 0.0),
                             mark=Footprint(tick, 6.0, 0.0))
                last_tick = tick
            if predicate():
                return True
            sleep(0.01)
        return False

    def mode():
        return px4_mode(state["HEARTBEAT"][0])

    def speed():
        sample, received = state.get("LOCAL_POSITION_NED", (None, 0))
        return math.hypot(sample.vx, sample.vy) if monotonic() - received < 0.25 else math.inf

    mav = mavutil.mavlink
    assert pump(35, lambda: "HEARTBEAT" in state and "LOCAL_POSITION_NED" in state), "MAVLink missing"
    assert state["HEARTBEAT"][0].type == mav.MAV_TYPE_GROUND_ROVER, "expected a rover"
    link.mav.param_request_read_send(1, 1, b"COM_RVR_EXT_HLD", -1)
    assert pump(4, lambda: "PARAM_VALUE" in state), "PX4 did not report the Hold opt-in"
    parameter = state["PARAM_VALUE"][0]
    assert parameter.param_type == mav.MAV_PARAM_TYPE_INT32
    assert struct.unpack("<i", struct.pack("<f", parameter.param_value))[0] == 1, "PX4 Hold opt-in disabled"

    command(link, mav.MAV_CMD_DO_SET_MODE, 1, *HOLD)
    assert pump(6, lambda: mode() == HOLD), "failed to select Hold"
    assert pump(45, lambda: state["HEARTBEAT"][0].system_status == mav.MAV_STATE_STANDBY), "rover not ready"
    try:
        child = subprocess.Popen([
            sys.executable, "-m", "perga64.px4_rover", "--sitl-only",
            "--registered-executable", str(args.executable.resolve()), "--system-id", "1",
            "--namespace", args.namespace, "--command-file", str(intent), "--run-id", "10",
            "--wheelbase-m", "0.32", "--wheel-limit-mps", "0.35",
            "--yaw-limit-rad-s", "0.8", "--standoff-m", "0.65", "--location-margin-m", "0.25",
            "--source-speed-mps", "0.3", "--log", str(args.output / "px4-setpoints.jsonl"),
        ], start_new_session=True)
        log = args.output / "px4-setpoints.jsonl"
        assert pump(35, lambda: log.exists() and log.stat().st_size > 0), (
            "registered mode did not start", child.poll())
        command(link, mav.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        assert pump(6, lambda: state["HEARTBEAT"][0].base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED), "failed to arm SITL rover"
        assert pump(20, lambda: mode()[0] == 4 and 11 <= mode()[1] <= 18 and speed() >= 0.12,
                    feed=True), ("rover did not move in its external mode", mode(), speed(), child.poll())
        speed_before_fault = speed()
        fault_time = monotonic()
        if args.fault == "pi-loss":
            os.killpg(child.pid, signal.SIGKILL)
        else:
            relay.blocked = True
        reached_hold = pump(4, lambda: mode() == HOLD, feed=args.fault == "dds-loss")
        hold_s = monotonic() - fault_time
        assert reached_hold, ("PX4 failed to enter Hold", mode(), speed())
        settled = None

        def stopped():
            nonlocal settled
            now = monotonic()
            if speed() >= 0.10:
                settled = None
            elif settled is None:
                settled = now
            return settled is not None and now - settled >= 1

        assert pump(5, stopped, feed=args.fault == "dds-loss"), ("rover failed to stop", speed())
        stop_s = monotonic() - fault_time
        restored_at = None
        if args.fault == "dds-loss":
            assert child.poll() is None, "controller unexpectedly stopped before DDS restoration"
            assert all(relay.dropped), ("relay did not block both directions", relay.dropped)
            restored_at = monotonic()
            relay.blocked = False
            assert pump(12, lambda: child.poll() == 0, feed=True), "controller did not observe Hold after reconnect"
        pump(3, lambda: False)
        observed = {value for received, value in modes if received >= fault_time}
        assert RETURN not in observed and mode() == HOLD and speed() < 0.10, (observed, mode(), speed())
        if restored_at is not None:
            after_restore = {value for received, value in modes if received >= restored_at}
            assert after_restore == {HOLD}, ("R5 left Hold after DDS restoration", after_restore)
        return {"fault": args.fault, "hold_observed_s": round(hold_s, 3),
                "stop_confirmed_s": round(stop_s, 3), "speed_before_fault_mps": round(speed_before_fault, 3),
                "final_speed_mps": round(speed(), 3), "return_observed": False,
                "blocked_dds_datagrams": relay.dropped, "hold_after_dds_restore": restored_at is not None}
    finally:
        if child is not None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        command(link, mav.MAV_CMD_COMPONENT_ARM_DISARM, 0)
        pump(1.5, lambda: not state["HEARTBEAT"][0].base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fault", choices=("pi-loss", "dds-loss"))
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--namespace", default="perga_real_sitl")
    parser.add_argument("--relay-port", type=int, default=18883)
    parser.add_argument("--agent-port", type=int, default=18884)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run this fault test with assertions enabled")
    with ExitStack() as stack:
        report = observe(args, stack)
    result = json.dumps(report, indent=2)
    (args.output / "report.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
