"""Read-only mission item cache and a waypoint status snapshot for R5."""

from math import isfinite

from .pose_feed import write_snapshot

REQUEST_RETRY_TICKS = 5
MAX_ITEM_ATTEMPTS = 4
NAV_WAYPOINT = 16
MISSION_ACCEPTED = 0
GLOBAL_FRAMES = {0, 3, 5, 6, 10, 11}


def mission_count_id(message):
    if hasattr(message, "opaque_id"):
        return message.opaque_id
    frame = message.get_msgbuf()
    if len(frame) > 12 and frame[0] == 0xFD:
        payload = frame[10:10 + frame[1]]
        return int.from_bytes(payload[5:9], "little")
    return 0


class WaypointStatus:
    def __init__(self, path, system_id, mission_type):
        self.path = path
        self.system_id = system_id
        self.mission_type = mission_type
        self.plan = None
        self.complete = False
        self.items = {}
        self.reached = set()
        self.skipped = set()
        self.download_started = False
        self.next_request = 0
        self.attempts = 0
        self.last_snapshot = None

    def observe(self, index, *, complete=False):
        if index is None or self.plan is None or not self.plan.same_plan(index):
            self.items.clear()
            self.reached.clear()
            self.skipped.clear()
            self.download_started = False
            self.next_request = 0
            self.attempts = 0
        self.plan = index
        self.complete = index is not None and complete
        if self.complete and index.seq == index.count - 1:
            self.reached.add(index.seq)

    def request(self, tick, mav):
        if self.plan is None or self.next_request > tick or len(self.items) == self.plan.count:
            return
        if self.download_started and self.attempts >= MAX_ITEM_ATTEMPTS:
            self.items.clear()
            self.download_started = False
            self.attempts = 0
        if self.download_started:
            mav.mission_request_int_send(self.system_id, 1, len(self.items), self.mission_type)
            self.attempts += 1
        else:
            mav.mission_request_list_send(self.system_id, 1, self.mission_type)
        self.next_request = tick + REQUEST_RETRY_TICKS

    def receive(self, name, msg, tick, mav):
        if self.plan is None or getattr(msg, "mission_type", 0) != self.mission_type:
            return
        if name == "MISSION_COUNT":
            if (self.next_request and not self.download_started
                    and msg.count == self.plan.count and mission_count_id(msg) == self.plan.plan_id):
                self.download_started = True
                self.next_request = tick
        elif (self.download_started and name == "MISSION_ITEM_INT"
              and msg.seq == len(self.items) < self.plan.count):
            position = None
            if msg.command == NAV_WAYPOINT and msg.frame in GLOBAL_FRAMES:
                position = {"lat_deg": msg.x / 1e7, "lon_deg": msg.y / 1e7,
                            "alt_m": msg.z if isfinite(msg.z) else None}
            self.items[msg.seq] = {"command": msg.command, "frame": msg.frame, "position": position}
            self.next_request = tick
            self.attempts = 0
            if len(self.items) == self.plan.count:
                mav.mission_ack_send(self.system_id, 1, MISSION_ACCEPTED, self.mission_type)

    def record_handoff(self, previous, selected, active):
        self.observe(active)
        if previous.same_plan(active) and selected.same_plan(active):
            self.skipped.update(range(previous.seq, selected.seq))

    def snapshot(self):
        if self.plan is None:
            return {"plan_id": None, "active_item": None, "remaining_items": None,
                    "mission_complete": False, "download_complete": False, "waypoints": {}}
        plan = self.plan
        rows = {}
        for seq in range(plan.count):
            item = self.items.get(seq, {"command": None, "frame": None, "position": None})
            if seq in self.reached:
                status = "reached"
            elif not self.complete and seq == plan.seq:
                status = "active"
            elif seq in self.skipped:
                status = "skipped_on_rejoin"
            else:
                status = "previous" if seq < plan.seq else "pending"
            rows[str(seq + 1)] = {**item, "status": status}
        return {"plan_id": plan.plan_id, "active_item": None if self.complete else plan.seq + 1,
                "remaining_items": 0 if self.complete else plan.count - plan.seq, "mission_complete": self.complete,
                "download_complete": len(self.items) == plan.count, "waypoints": rows}

    def publish(self):
        snapshot = self.snapshot()
        if snapshot != self.last_snapshot:
            write_snapshot(self.path, snapshot)
            self.last_snapshot = snapshot
