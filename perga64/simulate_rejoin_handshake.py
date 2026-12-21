"""Exercise the reunion handshake and final checkpoints on a deterministic link."""

import argparse
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import torch

from .footprint import BEACON_TICKS, MAX_AGE_TICKS, Footprint
from .rejoin_handshake import BeaconSource, PositionBeacon, RejoinAck, RejoinReceiver, RejoinRequest, Session
from .rejoin_runtime import RejoinController
from .simulation import DT, EPISODE_TICKS, REUNION_RADIUS_M, Pose, advance_pose


@dataclass(frozen=True)
class LinkFaults:
    drop_acks: int | None = 0
    beacon_delay_ticks: int = 0
    duplicate_beacon: bool = False


FAULTS = {
    "clean": LinkFaults(),
    "ack-loss": LinkFaults(drop_acks=1),
    "late-beacon": LinkFaults(beacon_delay_ticks=BEACON_TICKS + 5),
    "duplicate-beacon": LinkFaults(duplicate_beacon=True),
    "combined": LinkFaults(drop_acks=1, beacon_delay_ticks=BEACON_TICKS + 5, duplicate_beacon=True),
    "no-ack": LinkFaults(drop_acks=None),
}
RUNS = Path(__file__).parent / "runs" / "final-10init"
LEADER_SPEED_MPS = 0.25
START_GAP_M = 6.0
Packet = RejoinRequest | RejoinAck | PositionBeacon


def simulate(controller: RejoinController, faults: LinkFaults = FAULTS["clean"], *,
             operator_enable_tick: int | None = 5) -> dict:
    """Run a moving leader and a stopped follower on the same 0.1 s simulation clock."""
    receiver = RejoinReceiver(Session("ugv-5", "ugv-4", 1))
    source = BeaconSource("ugv-4")
    inbox: dict[int, deque[Packet]] = defaultdict(deque)
    trace: list[dict] = []
    pose = Pose(0.0, 0.0, 0.0)
    yaw_rate = 0.0
    start_tick = reunion_tick = first_beacon_tick = None
    closest = START_GAP_M
    sent_acks = 0
    pending: list[Footprint] = []

    def record(tick, event, **details):
        trace.append({"tick": tick, "event": event, **details})

    def send(packet: Packet, tick: int):
        nonlocal sent_acks
        if isinstance(packet, RejoinAck):
            sent_acks += 1
            if faults.drop_acks is None or sent_acks <= faults.drop_acks:
                record(tick, "ack_dropped")
                return
        delay = 0
        if isinstance(packet, PositionBeacon) and packet.footprint.tick == BEACON_TICKS:
            delay = faults.beacon_delay_ticks
            if faults.duplicate_beacon:
                inbox[tick + delay + 2].append(packet)
                record(tick, "duplicate_scheduled", measurement_tick=packet.footprint.tick)
            if delay:
                record(tick, "beacon_delayed", measurement_tick=packet.footprint.tick,
                       arrival_tick=tick + delay)
        inbox[tick + delay].append(packet)

    def sample(tick: int):
        beacon = source.sample(tick, START_GAP_M + LEADER_SPEED_MPS * tick * DT, 0.0)
        if beacon is not None:
            send(beacon, tick)

    for tick in range(EPISODE_TICKS):
        if receiver.timed_out(tick):
            record(tick, "discovery_timeout")
            break
        if tick == operator_enable_tick:
            record(tick, "operator_enabled")
        request = receiver.request(tick)
        if request is not None:
            record(tick, "request_sent")
            send(request, tick)
        sample(tick)
        while inbox[tick]:
            packet = inbox[tick].popleft()
            if isinstance(packet, RejoinRequest):
                for response in source.on_request(packet, tick):
                    send(response, tick)
                sample(tick)
            elif isinstance(packet, RejoinAck):
                record(tick, receiver.on_ack(packet, tick))
            else:
                event, mark = receiver.on_beacon(packet, tick)
                record(tick, event, measurement_tick=packet.footprint.tick)
                if mark is not None:
                    pending.append(mark)
                    if first_beacon_tick is None:
                        first_beacon_tick = tick
        del inbox[tick]

        if start_tick is None:
            if (operator_enable_tick is None or tick < operator_enable_tick
                    or not receiver.has_fresh_beacon(tick)):
                continue
            start_tick = tick
            record(tick, "pursuit_started")

        arrivals = [mark for mark in pending if tick - mark.tick < MAX_AGE_TICKS]
        pending.clear()
        decision = controller.step(tick, pose, yaw_rate, arrivals)
        pose, applied, yaw_rate = advance_pose(pose, decision.command)
        record(tick, "control", source=decision.source, left_mps=applied.left_mps,
               right_mps=applied.right_mps, forwarded_ticks=[mark.tick for mark in arrivals],
               cache_ticks=[mark.tick for mark in controller.cache])
        distance = hypot(START_GAP_M + LEADER_SPEED_MPS * (tick + 1) * DT - pose.x_m, pose.y_m)
        closest = min(closest, distance)
        if distance <= REUNION_RADIUS_M:
            reunion_tick = tick + 1
            record(reunion_tick, "reunited")
            break

    return {
        "summary": {
            "requests": sum(row["event"] == "request_sent" for row in trace),
            "ack_tick": receiver.ack_tick,
            "first_beacon_tick": first_beacon_tick,
            "start_tick": start_tick,
            "reunion_tick": reunion_tick,
            "pursuit_time_s": None if reunion_tick is None else round((reunion_tick - start_tick) * DT, 1),
            "closest_m": round(closest, 4),
            "events": dict(Counter(row["event"] for row in trace)),
            "decisions": dict(Counter(row["source"] for row in trace if row["event"] == "control")),
        },
        "trace": trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*FAULTS, "all"), default="all")
    parser.add_argument("--policy-dir", type=Path, default=RUNS / "policy-seed-1")
    parser.add_argument("--forecaster", type=Path, default=RUNS / "forecaster-seed-1" / "forecaster.pt")
    parser.add_argument("--trace", type=Path, help="Write the full event and wheel command traces as JSON")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = FAULTS if args.case == "all" else (args.case,)
    results = {name: simulate(RejoinController(args.policy_dir, args.forecaster), FAULTS[name])
               for name in cases}
    print(json.dumps({name: result["summary"] for name, result in results.items()}, indent=2))
    if args.trace is not None:
        args.trace.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
