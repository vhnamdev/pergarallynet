"""PX4 mission progress over a dedicated local MAVLink 2 connection."""

import os
import sys
from dataclasses import dataclass

from .waypoint_status import WaypointStatus

MISSION = (4, 4)
HOLD = (4, 3)
COMPANION_SYSTEM = 254
COMPANION_COMPONENT = 191
MISSION_MAX_AGE_TICKS = 30
PROGRESS_MAX_AGE_TICKS = 5
PROGRESS_PERIOD_TICKS = 2


@dataclass(frozen=True)
class MissionIndex:
    plan_id: int
    count: int
    seq: int

    def __post_init__(self):
        if (any(type(field) is not int for field in (self.plan_id, self.count, self.seq))
                or not 0 < self.plan_id <= 0xFFFFFFFF or not 0 <= self.seq < self.count < 65535):
            raise ValueError("mission progress requires a nonzero plan ID and valid waypoint index")

    def same_plan(self, other):
        return self.plan_id == other.plan_id and self.count == other.count


def px4_plan_id(message):
    """Read the MAVLink 2 mission_id extension even with an older dialect."""
    if hasattr(message, "mission_id"):
        return message.mission_id
    frame = message.get_msgbuf()
    if len(frame) < 12 or frame[0] != 0xFD:
        return 0
    payload = frame[10:10 + frame[1]]
    # MISSION_CURRENT has six bytes before the little-endian mission ID.
    # MAVLink 2 may trim zero bytes at the end of the payload.
    return int.from_bytes(payload[6:10], "little")


class MissionLink:
    """Read one Pixhawk and select a verified waypoint without writing the plan."""

    def __init__(self, endpoint, system_id):
        from pymavlink import mavutil

        if mavutil.mavlink.WIRE_PROTOCOL_VERSION != "2.0":
            raise RuntimeError("start Perga with MAVLINK20=1 to read mission IDs")
        self.mav = mavutil.mavlink
        self.link = mavutil.mavlink_connection(endpoint, source_system=COMPANION_SYSTEM,
                                               source_component=COMPANION_COMPONENT)
        self.system_id = system_id
        self.last_heartbeat = -10
        self.heartbeat = None
        self.current = None
        self.waypoint_status = None

    def track_waypoints(self, path):
        self.waypoint_status = WaypointStatus(path, self.system_id, self.mav.MAV_MISSION_TYPE_MISSION)

    def publish_waypoints(self):
        if self.waypoint_status is not None:
            try:
                self.waypoint_status.publish()
            except OSError as error:
                print(f"R5 waypoint snapshot could not be saved: {error}", file=sys.stderr)

    def close(self):
        self.link.close()

    def poll(self, tick):
        if tick - self.last_heartbeat >= 10:
            self.link.mav.heartbeat_send(self.mav.MAV_TYPE_ONBOARD_CONTROLLER,
                                         self.mav.MAV_AUTOPILOT_INVALID, 0, 0, self.mav.MAV_STATE_ACTIVE)
            self.last_heartbeat = tick
        for _ in range(128):
            message = self.link.recv_match(blocking=False)
            if message is None:
                break
            if message.get_srcSystem() != self.system_id or message.get_srcComponent() != 1:
                continue
            name = message.get_type()
            if name == "HEARTBEAT":
                self.heartbeat = (tick, message)
            elif name == "MISSION_CURRENT":
                self.current = (tick, message)
                if self.waypoint_status is not None:
                    local = self.waypoint(tick)
                    self.waypoint_status.observe(None if local is None else local[1],
                                                 complete=message.mission_state == self.mav.MISSION_STATE_COMPLETE)
            elif self.waypoint_status is not None:
                if name in ("MISSION_COUNT", "MISSION_ITEM_INT"):
                    if (message.target_system, message.target_component) == (COMPANION_SYSTEM, COMPANION_COMPONENT):
                        self.waypoint_status.receive(name, message, tick, self.link.mav)
                elif name == "MISSION_ITEM_REACHED" and (local := self.waypoint(tick)) is not None:
                    if 0 <= message.seq < local[1].count:
                        self.waypoint_status.reached.add(message.seq)
        if self.waypoint_status is not None:
            self.waypoint_status.request(tick, self.link.mav)
            self.publish_waypoints()

    def armed_mode(self, tick):
        if self.heartbeat is None or tick - self.heartbeat[0] > MISSION_MAX_AGE_TICKS:
            return None
        message = self.heartbeat[1]
        if (message.type != self.mav.MAV_TYPE_GROUND_ROVER
                or not message.base_mode & self.mav.MAV_MODE_FLAG_SAFETY_ARMED
                or message.system_status != self.mav.MAV_STATE_ACTIVE):
            return None
        return (message.custom_mode >> 16) & 255, (message.custom_mode >> 24) & 255

    def waypoint(self, tick, *, active=False):
        if self.current is None or tick - self.current[0] > MISSION_MAX_AGE_TICKS:
            return None
        stamp, message = self.current
        if active and (self.armed_mode(tick) != MISSION or message.mission_state != self.mav.MISSION_STATE_ACTIVE):
            return None
        try:
            return stamp, MissionIndex(px4_plan_id(message), message.total, message.seq)
        except (AttributeError, ValueError):
            return None

    def select(self, seq):
        self.current = None
        self.link.mav.mission_set_current_send(self.system_id, 1, seq)

    def request_mode(self, mode):
        self.link.mav.command_long_send(self.system_id, 1, self.mav.MAV_CMD_DO_SET_MODE,
                                        0, 1, *mode, 0, 0, 0, 0)


def open_mission_link(endpoint, system_id):
    if endpoint is None:
        return None
    # pymavlink selects its wire version at first import.
    os.environ["MAVLINK20"] = "1"
    return MissionLink(endpoint, system_id)
