"""Run the reunion protocol between Pi terminals and log wheel-command previews."""

import argparse
import json
from itertools import chain
from math import isfinite
from pathlib import Path
from random import Random
from time import monotonic_ns, sleep, time_ns

from .drive_feed import write_intent
from .mesh_preflight import FOLLOWER, MISSION_ROVERS, load_roster
from .pose_feed import TICK_NS, read_pose
from .rejoin_election import OFFER_TICKS, SOURCE_TIMEOUT_TICKS, SourceElection, SourceOffer, SourceProbe
from .rejoin_handshake import (
    BeaconSource, PositionBeacon, RejoinAck, RejoinReceiver, RejoinRequest, SourceKeepalive,
)
from .rejoin_udp import UdpPeer

RUNS = Path(__file__).parent / "runs" / "final-10init"
KEEPALIVE_TICKS = 20
PUBLISH_LEASE_TICKS = 60
RECEIVE_RESERVE_NS = 20_000_000


def cycles(duration_s):
    """Use a Unix tick origin and a monotonic clock for scheduling within one run."""
    anchor = monotonic_ns()
    unix_offset = time_ns() - anchor
    end = None if duration_s is None else anchor + round(duration_s * 1e9)
    while end is None or monotonic_ns() < end:
        tick = (monotonic_ns() + unix_offset) // TICK_NS
        edge = (tick + 1) * TICK_NS - unix_offset
        yield tick, edge - RECEIVE_RESERVE_NS
        remaining = edge - monotonic_ns()
        if remaining > 0:
            sleep(remaining / 1e9)


def receive_window(peer, roster, deadline_ns):
    while (remaining := deadline_ns - monotonic_ns()) > 0:
        try:
            yield peer.receive(roster, timeout_s=remaining / 1e9)
        except TimeoutError:
            break
        except ValueError:
            continue


def send(peer, roster, destination, packet, tick, log):
    try:
        peer.send(packet, roster[destination])
    except OSError as error:
        log(tick, "send_error", peer=destination, error=str(error))


def log_pose(log, tick, reading, previous_tick):
    if reading is None or (previous_tick is not None and reading.tick <= previous_tick):
        return previous_tick
    pose = reading.pose
    log(tick, "pose_sample", measurement_tick=reading.tick, x_m=pose.x_m, y_m=pose.y_m,
        heading_rad=pose.heading_rad, yaw_rate_rad_s=reading.yaw_rate_rad_s)
    return reading.tick


def run_source(peer, roster, vehicle_id, pose_path, frame_id, duration, log):
    publisher = None
    last_request_id = 0
    lease_end = 0
    last_pose_tick = None
    for tick, deadline in cycles(duration):
        reading = read_pose(pose_path, frame_id, tick)
        last_pose_tick = log_pose(log, tick, reading, last_pose_tick)
        if publisher is not None and tick >= lease_end:
            log(tick, "publisher_lease_expired", request_id=last_request_id)
            publisher = None
        for packet in receive_window(peer, roster, deadline):
            if isinstance(packet, SourceProbe) and packet.follower_id == FOLLOWER and reading is not None:
                send(peer, roster, FOLLOWER, SourceOffer(packet, vehicle_id), tick, log)
                continue
            if not isinstance(packet, (RejoinRequest, SourceKeepalive)):
                continue
            session = packet.session
            if session.follower_id != FOLLOWER or session.leader_id != vehicle_id:
                continue
            if isinstance(packet, SourceKeepalive):
                if publisher is not None and session == publisher.session:
                    lease_end = tick + PUBLISH_LEASE_TICKS
                continue
            if reading is None or session.request_id < last_request_id:
                continue
            if session.request_id > last_request_id:
                publisher = BeaconSource(vehicle_id)
                last_request_id = session.request_id
                log(tick, "publisher_selected", request_id=last_request_id)
            if publisher is not None:
                lease_end = tick + PUBLISH_LEASE_TICKS
                for reply in publisher.on_request(packet, tick):
                    send(peer, roster, FOLLOWER, reply, tick, log)
        if publisher is not None and reading is not None:
            beacon = publisher.sample(tick, reading.pose.x_m, reading.pose.y_m,
                                      measurement_tick=reading.tick, frame_id=frame_id)
            if beacon is not None:
                send(peer, roster, FOLLOWER, beacon, tick, log)
                log(tick, "beacon_sent", measurement_tick=reading.tick)


def run_follower(peer, roster, pose_path, frame_id, duration, seed, controller, log, command_out=None, run_id=None):
    election = SourceElection(FOLLOWER, MISSION_ROVERS, Random(seed), first_round_id=time_ns())
    previous_source = receiver = last_measurement = latest_mark = active_tick = None
    next_discovery = next_keepalive = 0
    last_pose_tick = None
    pending_beacon = None
    for tick, deadline in cycles(duration):
        if receiver is None and election.probe is None and tick >= next_discovery:
            probe = election.begin()
            next_discovery = tick + OFFER_TICKS
            log(tick, "probe", round_id=probe.round_id)
            for vehicle_id in MISSION_ROVERS:
                send(peer, roster, vehicle_id, probe, tick, log)

        marks = []
        queued = (pending_beacon,) if pending_beacon is not None else ()
        pending_beacon = None
        for packet in chain(queued, receive_window(peer, roster, deadline)):
            if isinstance(packet, SourceOffer):
                election.on_offer(packet)
            elif receiver is not None and isinstance(packet, RejoinAck):
                log(tick, receiver.on_ack(packet, tick), source=packet.session.leader_id)
            elif receiver is not None and isinstance(packet, PositionBeacon):
                if packet.frame_id != frame_id:
                    log(tick, "wrong_frame", source=packet.session.leader_id)
                    continue
                if (packet.session == receiver.session and receiver.ack_tick is not None
                        and packet.footprint.tick == tick + 1):
                    if pending_beacon is None:
                        pending_beacon = packet
                        log(tick, "beacon_waiting_for_tick", source=packet.session.leader_id,
                            measurement_tick=packet.footprint.tick)
                    continue
                event, mark = receiver.on_beacon(packet, tick)
                log(tick, event, source=packet.session.leader_id, measurement_tick=packet.footprint.tick,
                    x_m=packet.footprint.x_m, y_m=packet.footprint.y_m)
                if mark is not None:
                    marks.append(mark)
                    if last_measurement is None or mark.tick > last_measurement:
                        last_measurement, latest_mark = mark.tick, mark

        if receiver is None and election.probe is not None and tick >= next_discovery:
            session = election.choose(previous_source=previous_source)
            if session is None:
                log(tick, "no_source_available")
                next_discovery = tick + KEEPALIVE_TICKS
            else:
                receiver = RejoinReceiver(session, start_tick=tick)
                log(tick, "source_selected", source=session.leader_id, request_id=session.request_id)
        reading = read_pose(pose_path, frame_id, tick)
        last_pose_tick = log_pose(log, tick, reading, last_pose_tick)
        if receiver is None:
            if command_out is not None:
                write_intent(command_out, tick, run_id)
            continue

        source_id = receiver.session.leader_id
        reference_tick = last_measurement if last_measurement is not None else receiver.ack_tick
        beacon_timed_out = reference_tick is not None and tick - reference_tick >= SOURCE_TIMEOUT_TICKS
        if receiver.timed_out(tick) or beacon_timed_out:
            log(tick, "source_lost", source=source_id)
            log(tick, "hold", reason="source_unavailable")
            previous_source, receiver, last_measurement, active_tick = source_id, None, None, None
            latest_mark = pending_beacon = None
            next_discovery = tick + 1
            if command_out is not None:
                write_intent(command_out, tick, run_id)
            continue
        request = receiver.request(tick)
        if request is not None:
            log(tick, "request_sent", source=source_id, request_id=request.session.request_id)
            send(peer, roster, source_id, request, tick, log)
        elif receiver.ack_tick is not None and tick >= next_keepalive:
            send(peer, roster, source_id, SourceKeepalive(receiver.session), tick, log)
            next_keepalive = tick + KEEPALIVE_TICKS

        if active_tick is not None and (reading is None or tick != active_tick + 1):
            log(tick, "hold", reason="pose_unavailable" if reading is None else "missed_control_tick")
            active_tick = None
        if reading is None or (active_tick is None and not marks):
            if command_out is not None:
                write_intent(command_out, tick, run_id)
            continue
        if active_tick is None:
            controller.reset()
            log(tick, "preview_started", source=source_id)
        decision = controller.step(tick, reading.pose, reading.yaw_rate_rad_s, marks)
        active_tick = tick
        if command_out is not None:
            write_intent(command_out, tick, run_id, decision.command, pose=reading, mark=latest_mark)
        log(tick, "command_preview", source=source_id, policy=decision.source,
            left_mps=decision.command.left_mps, right_mps=decision.command.right_mps,
            pose_tick=reading.tick, cache_ticks=[mark.tick for mark in controller.cache])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("--pose", required=True, type=Path, help="Local pose snapshot (JSON)")
    parser.add_argument("--frame-id", required=True)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--duration", type=float, help="Maximum runtime in seconds")
    commands = parser.add_subparsers(dest="role", required=True)
    source = commands.add_parser("source")
    source.add_argument("vehicle_id", choices=MISSION_ROVERS)
    source.add_argument("--run-id", type=int, help="Use the same positive run ID on all five rovers")
    follower = commands.add_parser("preview")
    follower.add_argument("--seed", type=int)
    follower.add_argument("--method", choices=("pergarallynet", "kf_cv"), default="pergarallynet")
    follower.add_argument("--policy-dir", type=Path, default=RUNS / "policy-seed-1")
    follower.add_argument("--forecaster", type=Path, default=RUNS / "forecaster-seed-1" / "forecaster.pt")
    follower.add_argument("--command-out", type=Path, help="Atomic local wheel-command handoff for a rover adapter")
    follower.add_argument("--run-id", type=int, help="Use the same positive run ID in the rover adapter")
    args = parser.parse_args()
    if args.duration is not None and (not isfinite(args.duration) or args.duration <= 0):
        parser.error("duration must be finite and positive")
    if not args.frame_id or len(args.frame_id) > 100:
        parser.error("frame ID must contain 1 to 100 characters")
    try:
        roster = load_roster(args.roster)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    vehicle = args.vehicle_id if args.role == "source" else FOLLOWER
    controller = None
    method = getattr(args, "method", None)
    seed = getattr(args, "seed", None)
    run_id = getattr(args, "run_id", None)
    if run_id is not None and run_id <= 0:
        parser.error("run ID must be positive")
    run_id = run_id or time_ns()
    if args.role == "preview":
        import torch

        from .rejoin_runtime import KalmanRejoinController, RejoinController

        torch.set_num_threads(1)
        controller = (RejoinController(args.policy_dir, args.forecaster)
                      if method == "pergarallynet" else KalmanRejoinController())
        seed = seed if seed is not None else time_ns()
    with UdpPeer(roster[vehicle]) as peer, args.log.open("x", encoding="utf-8", buffering=1) as file:
        def log(tick, event, **details):
            print(json.dumps({"tick": tick, "event": event, "vehicle": vehicle, **details}), file=file)

        log(time_ns() // TICK_NS, "terminal_started", role=args.role, frame_id=args.frame_id,
            run_id=run_id, method=method, seed=seed)
        try:
            if controller is None:
                run_source(peer, roster, vehicle, args.pose, args.frame_id, args.duration, log)
            else:
                run_follower(peer, roster, args.pose, args.frame_id, args.duration, seed, controller, log,
                             args.command_out, run_id)
        except KeyboardInterrupt:
            pass
        finally:
            if controller is not None and args.command_out is not None:
                write_intent(args.command_out, time_ns() // TICK_NS, run_id, session_open=False)
            log(time_ns() // TICK_NS, "terminal_stopped")


if __name__ == "__main__":
    main()
