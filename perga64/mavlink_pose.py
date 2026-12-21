"""Publish a shared ENU pose snapshot from a read-only MAVLink stream."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from math import cos, isfinite, pi, radians, sin, sqrt
from pathlib import Path
from time import monotonic, time_ns

from .pose_feed import POSE_MAX_AGE_TICKS, TICK_NS, write_snapshot
from .simulation import wrap_angle

MAX_POSE_AGE_NS = POSE_MAX_AGE_TICKS * TICK_NS
MAX_CLOCK_AGE_NS = 10_000_000_000
MAX_FIX_AGE_NS = 3_000_000_000
MAX_POSE_PAIR_MS = 100
MAVLINK_TYPES = ["SYSTEM_TIME", "GPS_RAW_INT", "GLOBAL_POSITION_INT", "ATTITUDE"]
WGS84_A_M = 6_378_137.0
WGS84_E2 = 6.6943799901413165e-3


def surface_ecef(lat, lon):
    radius = WGS84_A_M / sqrt(1 - WGS84_E2 * sin(lat) ** 2)
    return (radius * cos(lat) * cos(lon), radius * cos(lat) * sin(lon),
            radius * (1 - WGS84_E2) * sin(lat))


@dataclass(frozen=True)
class EnuFrame:
    latitude_e7: int
    longitude_e7: int

    def __post_init__(self):
        if not -900_000_000 <= self.latitude_e7 <= 900_000_000:
            raise ValueError("origin latitude is outside WGS84 range")
        if not -1_800_000_000 <= self.longitude_e7 <= 1_800_000_000:
            raise ValueError("origin longitude is outside WGS84 range")

    @classmethod
    def from_degrees(cls, latitude: float, longitude: float):
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("origin coordinates are outside WGS84 range")
        return cls(round(latitude * 1e7), round(longitude * 1e7))

    @property
    def frame_id(self) -> str:
        return f"wgs84-enu:{self.latitude_e7}:{self.longitude_e7}"

    def project(self, latitude_e7: int, longitude_e7: int) -> tuple[float, float]:
        lat, lon = radians(self.latitude_e7 / 1e7), radians(self.longitude_e7 / 1e7)
        target = surface_ecef(radians(latitude_e7 / 1e7), radians(longitude_e7 / 1e7))
        origin = surface_ecef(lat, lon)
        dx, dy, dz = (a - b for a, b in zip(target, origin, strict=True))
        east = -sin(lon) * dx + cos(lon) * dy
        north = -sin(lat) * (cos(lon) * dx + sin(lon) * dy) + cos(lat) * dz
        return east, north


class PoseDecoder:
    """Merge position and attitude from one autopilot with a recent UTC clock and GNSS fix."""

    def __init__(self, frame: EnuFrame, system_id: int, component_id: int = 1):
        self.frame = frame
        self.endpoint = system_id, component_id
        self._clock = None
        self._fix = None
        self._position = None
        self._attitude = None

    def ingest(self, message, received_ns: int) -> bool:
        if (message.get_srcSystem(), message.get_srcComponent()) != self.endpoint:
            return False
        kind = message.get_type()
        if kind == "SYSTEM_TIME":
            self._update_clock(message, received_ns)
        elif kind == "GPS_RAW_INT":
            self._fix = (received_ns, 3 <= message.fix_type <= 8)
        elif kind == "GLOBAL_POSITION_INT":
            if self._position is None or message.time_boot_ms >= self._position.time_boot_ms:
                self._position = message
        elif kind == "ATTITUDE":
            if self._attitude is None or message.time_boot_ms >= self._attitude.time_boot_ms:
                self._attitude = message
        return True

    def _update_clock(self, message, received_ns: int) -> None:
        emitted_ns = message.time_unix_usec * 1_000
        offset_ns = emitted_ns - message.time_boot_ms * 1_000_000
        if self._clock is not None:
            previous_boot_ms, previous_offset_ns, _ = self._clock
            if message.time_boot_ms < previous_boot_ms or abs(offset_ns - previous_offset_ns) >= TICK_NS:
                self._fix = self._position = self._attitude = None
        if emitted_ns <= 0 or not -TICK_NS < received_ns - emitted_ns <= MAX_POSE_AGE_NS:
            self._clock = None
            self._fix = self._position = self._attitude = None
        else:
            self._clock = (message.time_boot_ms, offset_ns, received_ns)

    def clock_and_fix_valid(self, now_ns: int) -> bool:
        if self._clock is None or self._fix is None:
            return False
        _, _, clock_received_ns = self._clock
        fix_received_ns, has_fix = self._fix
        return (has_fix and 0 <= now_ns - fix_received_ns <= MAX_FIX_AGE_NS
                and 0 <= now_ns - clock_received_ns <= MAX_CLOCK_AGE_NS)

    def snapshot(self, now_ns: int) -> dict | None:
        if not self.clock_and_fix_valid(now_ns) or self._position is None or self._attitude is None:
            return None
        _, offset_ns, _ = self._clock
        position, attitude = self._position, self._attitude
        if abs(position.time_boot_ms - attitude.time_boot_ms) > MAX_POSE_PAIR_MS:
            return None
        oldest_ns = offset_ns + min(position.time_boot_ms, attitude.time_boot_ms) * 1_000_000
        newest_ns = offset_ns + max(position.time_boot_ms, attitude.time_boot_ms) * 1_000_000
        if not 0 <= now_ns - newest_ns <= now_ns - oldest_ns <= MAX_POSE_AGE_NS:
            return None
        if (not -900_000_000 <= position.lat <= 900_000_000
                or not -1_800_000_000 <= position.lon <= 1_800_000_000
                or not isfinite(attitude.yaw) or not isfinite(attitude.yawspeed)):
            return None

        east, north = self.frame.project(position.lat, position.lon)
        return {
            "frame_id": self.frame.frame_id,
            "tick": oldest_ns // TICK_NS,
            "x_m": east,
            "y_m": north,
            "heading_rad": wrap_angle(pi / 2 - attitude.yaw),
            "yaw_rate_rad_s": -attitude.yawspeed,
        }


def telemetry(connection, duration_s: float | None):
    stop_at = None if duration_s is None else monotonic() + duration_s
    while stop_at is None or monotonic() < stop_at:
        message = connection.recv_match(type=MAVLINK_TYPES, blocking=True, timeout=0.05)
        yield message, time_ns()


def check_stream(connection, decoder: PoseDecoder, duration_s: float) -> dict:
    """Observe whether the configured read-only input can produce usable pose samples."""
    received = Counter()
    valid_ticks = set()
    latest = None
    ignored = 0
    for message, now_ns in telemetry(connection, duration_s):
        if message is not None:
            if decoder.ingest(message, now_ns):
                received[message.get_type()] += 1
            else:
                ignored += 1
        latest = decoder.snapshot(now_ns)
        if latest is not None:
            valid_ticks.add(latest["tick"])
    return {
        "system_id": decoder.endpoint[0], "component_id": decoder.endpoint[1],
        "frame_id": decoder.frame.frame_id, "seconds": duration_s,
        "received_messages": {kind: received[kind] for kind in MAVLINK_TYPES},
        "ignored_other_endpoints": ignored,
        "missing_messages": [kind for kind in MAVLINK_TYPES if not received[kind]],
        "valid_pose_ticks": len(valid_ticks), "valid_at_end": latest is not None,
    }


def publish(connection, decoder: PoseDecoder, output: Path, duration_s: float | None) -> None:
    unavailable = {"frame_id": decoder.frame.frame_id, "valid": False}
    previous = None
    write_snapshot(output, unavailable)
    try:
        for message, now_ns in telemetry(connection, duration_s):
            if message is not None:
                decoder.ingest(message, now_ns)
            current = decoder.snapshot(now_ns)
            if (current is None and previous is not None and decoder.clock_and_fix_valid(now_ns)
                    and 0 <= now_ns - previous["tick"] * TICK_NS <= MAX_POSE_AGE_NS):
                continue
            if current != previous:
                write_snapshot(output, current or unavailable)
                previous = current
    finally:
        write_snapshot(output, unavailable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mavlink", required=True, help="Passive MAVLink telemetry input such as udpin:127.0.0.1:14610")
    parser.add_argument("--system-id", required=True, type=int)
    parser.add_argument("--component-id", type=int, default=1)
    parser.add_argument("--latitude", required=True, type=float, help="Shared ENU origin latitude in degrees")
    parser.add_argument("--longitude", required=True, type=float, help="Shared ENU origin longitude in degrees")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", action="store_true", help="Report observed messages and usable poses without writing a file")
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    if not all(1 <= ident <= 255 for ident in (args.system_id, args.component_id)):
        parser.error("system and component IDs must be between 1 and 255")
    if args.duration is not None and (not isfinite(args.duration) or args.duration <= 0):
        parser.error("duration must be finite and positive")
    if not args.mavlink.startswith("udpin:"):
        parser.error("use a dedicated routed UDP telemetry input (udpin:host:port)")
    try:
        frame = EnuFrame.from_degrees(args.latitude, args.longitude)
    except ValueError as error:
        parser.error(str(error))
    try:
        from pymavlink import mavutil
    except ImportError:
        parser.error("install pymavlink to receive MAVLink telemetry")
    connection = mavutil.mavlink_connection(args.mavlink)
    decoder = PoseDecoder(frame, args.system_id, args.component_id)
    try:
        if args.check:
            report = check_stream(connection, decoder, args.duration or 10.0)
            print(json.dumps(report, indent=2))
            if not report["valid_pose_ticks"] or not report["valid_at_end"]:
                raise SystemExit(1)
        else:
            print(f"Listening for system {args.system_id}, component {args.component_id}; frame {frame.frame_id}",
                  flush=True)
            publish(connection, decoder, args.output, args.duration)
    except KeyboardInterrupt:
        pass
    finally:
        connection.close()


if __name__ == "__main__":
    main()
