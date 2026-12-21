"""Rejoin a four-rover mission using a randomly selected beacon source."""

import argparse
import json
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from math import dist, hypot
from pathlib import Path
from random import Random

import torch

from .rejoin_election import OFFER_TICKS, SOURCE_TIMEOUT_TICKS, SourceElection, SourceOffer
from .rejoin_handshake import BeaconSource, RejoinAck, RejoinReceiver
from .rejoin_runtime import KalmanRejoinController, RejoinController
from .rejoin_udp import Packet, UdpPeer, packet_sender
from .simulate_rejoin_handshake import RUNS
from .simulation import DT, EPISODE_TICKS, REUNION_RADIUS_M, Pose, advance_pose

ROSTER = ("ugv-1", "ugv-2", "ugv-3", "ugv-4")
GOAL = (30.0, 0.0)
MISSION_SPEED_MPS = 0.25


@dataclass
class MissionRover:
    x_m: float
    y_m: float
    online: bool

    def advance(self) -> None:
        dx, dy = GOAL[0] - self.x_m, GOAL[1] - self.y_m
        remaining = hypot(dx, dy)
        if self.online and remaining:
            fraction = min(1.0, MISSION_SPEED_MPS * DT / remaining)
            self.x_m += fraction * dx
            self.y_m += fraction * dy


def simulate_fleet(make_controller: Callable[[], RejoinController | KalmanRejoinController], *, seed: int,
                   crash_at: int | None = None, offline: Iterable[str] = (),
                   relay: Callable[[str, Packet], Packet] | None = None) -> dict:
    """Model a terminal trigger at tick 0 and an optional crash of the selected source."""
    offline = set(offline)
    if offline - set(ROSTER):
        raise ValueError("offline IDs must belong to the mission roster")
    rovers = {name: MissionRover(6.0 + 0.3 * index, (index - 1.5) * 0.6, name not in offline)
              for index, name in enumerate(ROSTER)}
    election = SourceElection("ugv-5", ROSTER, Random(seed))
    trace = []
    follower = Pose(0.0, 0.0, 0.0)
    yaw = 0.0
    receiver = publisher = controller = None
    source_id = previous_source = None
    last_measurement = last_packet = retired_packet = None
    deadline = 0
    reunion_tick = None

    def deliver(destination, packet):
        return packet if relay is None else relay(destination, packet)

    def record(tick, event, **details):
        trace.append({"tick": tick, "event": event, **details})

    def discover(tick):
        nonlocal deadline
        probe = election.begin()
        offers = []
        for name, rover in rovers.items():
            if rover.online:
                query = deliver(name, probe)
                reply = deliver("ugv-5", SourceOffer(query, name))
                election.on_offer(reply)
                offers.append(name)
        record(tick, "probe", round_id=probe.round_id, replies=offers)
        deadline = tick + OFFER_TICKS

    record(0, "terminal_trigger")
    discover(0)
    for tick in range(EPISODE_TICKS):
        if tick == crash_at and source_id is not None:
            rovers[source_id].online = False
            record(tick, "source_crashed", source=source_id)

        if receiver is not None and (
            receiver.timed_out(tick)
            or (last_measurement is not None and tick - last_measurement >= SOURCE_TIMEOUT_TICKS)
            or (receiver.ack_tick is not None and last_measurement is None
                and tick - receiver.ack_tick >= SOURCE_TIMEOUT_TICKS)
        ):
            record(tick, "source_lost", source=source_id)
            previous_source, retired_packet = source_id, last_packet
            receiver = publisher = controller = None
            source_id = last_measurement = last_packet = None
            yaw = 0.0
            discover(tick)

        if election.probe is not None and tick == deadline:
            session = election.choose(previous_source=previous_source)
            if session is None:
                record(tick, "no_source_available")
                discover(tick)
            else:
                source_id = session.leader_id
                receiver = RejoinReceiver(session, start_tick=tick)
                publisher = BeaconSource(source_id)
                record(tick, "source_selected", source=source_id, round_id=session.request_id)

        marks = []
        if receiver is not None and rovers[source_id].online:
            rover = rovers[source_id]
            packets = []
            request = receiver.request(tick)
            if request is not None:
                packets.extend(publisher.on_request(deliver(source_id, request), tick))
            beacon = publisher.sample(tick, rover.x_m, rover.y_m)
            if beacon is not None:
                packets.append(beacon)
            if retired_packet is not None:
                # Deliver a queued packet from the previous publisher in the new session.
                packets.append(retired_packet)
                retired_packet = None
            for packet in packets:
                packet = deliver("ugv-5", packet)
                if isinstance(packet, RejoinAck):
                    record(tick, receiver.on_ack(packet, tick), source=source_id)
                else:
                    event, mark = receiver.on_beacon(packet, tick)
                    record(tick, event, source=packet.session.leader_id,
                           measurement_tick=packet.footprint.tick)
                    if mark is not None:
                        marks.append(mark)
                        if last_measurement is None or mark.tick > last_measurement:
                            last_packet, last_measurement = packet, mark.tick
        if marks and controller is None:
            controller = make_controller()
            record(tick, "pursuit_started", source=source_id)
        if controller is not None:
            decision = controller.step(tick, follower, yaw, marks)
            follower, applied, yaw = advance_pose(follower, decision.command)
            record(tick, "control", source=source_id, policy=decision.source,
                   cache_ticks=[mark.tick for mark in controller.cache],
                   left_mps=applied.left_mps, right_mps=applied.right_mps,
                   follower_pose=[follower.x_m, follower.y_m, follower.heading_rad])

        for rover in rovers.values():
            rover.advance()
        if controller is not None and rovers[source_id].online:
            rover = rovers[source_id]
            if dist((follower.x_m, follower.y_m), (rover.x_m, rover.y_m)) <= REUNION_RADIUS_M:
                reunion_tick = tick + 1
                record(reunion_tick, "reunited", source=source_id)
                break

    return {
        "seed": seed,
        "reunion_tick": reunion_tick,
        "trace": trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--method", choices=("pergarallynet", "kf_cv"), default="pergarallynet")
    parser.add_argument("--crash-at", type=int, metavar="TICK",
                        help="Simulate the current source going offline at this 0.1 s tick")
    parser.add_argument("--offline", nargs="*", choices=ROSTER, default=[])
    parser.add_argument("--udp-loopback", action="store_true",
                        help="Route every protocol packet through one UDP socket per simulated rover")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ExitStack() as stack:
        relay = None
        if args.udp_loopback:
            peers = {
                name: stack.enter_context(UdpPeer(("127.0.0.1", 0)))
                for name in (*ROSTER, "ugv-5")
            }
            roster = {name: peer.address for name, peer in peers.items()}

            def relay(destination, packet):
                peers[packet_sender(packet)].send(packet, roster[destination])
                return peers[destination].receive(roster)

        def controller():
            if args.method == "kf_cv":
                return KalmanRejoinController()
            return RejoinController(RUNS / "policy-seed-1", RUNS / "forecaster-seed-1" / "forecaster.pt")

        result = simulate_fleet(
            controller,
            seed=args.seed, crash_at=args.crash_at, offline=args.offline, relay=relay,
        )
        result["method"] = args.method
    print(json.dumps({**result, "trace": [row for row in result["trace"] if row["event"] != "control"]},
                     indent=2))
    if args.trace is not None:
        args.trace.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
