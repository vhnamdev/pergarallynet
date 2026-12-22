"""Bumpless handoff from PergaRallyNet to an already uploaded PX4 mission."""

from math import hypot

from .mission_progress import HOLD, MISSION, PROGRESS_MAX_AGE_TICKS


class MissionHandoff:
    def __init__(self, link, radius_m, dwell_ticks):
        self.link = link
        self.radius_m = radius_m
        self.dwell_ticks = dwell_ticks
        self.candidate = None
        self.last_sample = self.near_since = None
        self.previous = None
        self.target = None
        self.resume_current = None
        self.deadline = self.select_tick = self.resume_tick = None

    def observe(self, tick, progress, pose):
        if progress is None or pose is None or tick - progress.footprint.tick > PROGRESS_MAX_AGE_TICKS:
            self.candidate = self.last_sample = self.near_since = None
            return False
        local = self.link.waypoint(tick)
        mode = self.link.armed_mode(tick)
        mark = progress.footprint
        key = progress.session, progress.mission
        is_external = mode is not None and mode[0] == 4 and 11 <= mode[1] <= 18
        if (not is_external or local is None or not local[1].same_plan(progress.mission)
                or progress.mission.seq < local[1].seq
                or hypot(mark.x_m - pose.pose.x_m, mark.y_m - pose.pose.y_m) > self.radius_m):
            self.candidate = self.last_sample = self.near_since = None
            return False
        if self.candidate != key or mark.tick - self.last_sample > PROGRESS_MAX_AGE_TICKS:
            self.candidate, self.near_since = key, mark.tick
        self.last_sample = mark.tick
        if mark.tick - self.near_since < self.dwell_ticks:
            return False
        self.previous = local[1]
        self.target = progress.mission
        self.deadline = tick + 100
        return True

    def advance(self, tick, progress, adapter_released):
        """Return a terminal result or None while waiting for hold, confirmation or mode."""
        mode = self.link.armed_mode(tick)
        local = self.link.waypoint(tick)
        if (self.resume_tick is not None and mode == MISSION and local is not None
                and local[1].same_plan(self.target) and local[1].seq >= self.target.seq):
            self.resume_current = local[1]
            return "mission_resumed"
        if tick >= self.deadline:
            if self.resume_tick is not None and mode != HOLD:
                self.link.request_mode(HOLD)
            return "handoff_timeout"
        if self.resume_tick is not None or not adapter_released or mode != HOLD:
            return None
        if progress is None or tick - progress.footprint.tick > PROGRESS_MAX_AGE_TICKS or local is None:
            return None
        if not local[1].same_plan(progress.mission) or progress.mission.seq < local[1].seq:
            return "handoff_mission_mismatch"
        if self.target != progress.mission:
            self.target = progress.mission
            self.select_tick = None
        if self.select_tick is None:
            self.link.select(self.target.seq)
            self.select_tick = tick
        elif local[0] > self.select_tick and local[1] == self.target:
            self.link.request_mode(MISSION)
            self.resume_tick = tick
        return None


def main():
    """Pause the local R5 PX4 mission from the Perga terminal."""
    import argparse
    from time import monotonic, sleep

    from .mission_progress import open_mission_link

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("action", choices=("hold",))
    parser.add_argument("--sitl-only", action="store_true")
    parser.add_argument("--link", required=True, help="Dedicated local MAVLink 2 endpoint")
    parser.add_argument("--system-id", required=True, type=int, help="Local R5 PX4 system ID")
    args = parser.parse_args()
    if (not args.sitl_only or not args.link.startswith("udpin:127.0.0.1:")
            or not 1 <= args.system_id <= 255):
        parser.error("Hold requires a dedicated SITL loopback link and the R5 PX4 system ID")
    link = open_mission_link(args.link, args.system_id)
    start = monotonic()
    requested = False
    try:
        while (tick := int((monotonic() - start) * 10)) < 80:
            link.poll(tick)
            mode = link.armed_mode(tick)
            if mode == HOLD:
                print("PX4 R5 confirmed Hold")
                return
            if not requested and mode == MISSION:
                link.request_mode(HOLD)
                requested = True
            sleep(0.05)
    finally:
        link.close()
    parser.exit(1, "PX4 R5 did not confirm armed Hold\n")


if __name__ == "__main__":
    main()
