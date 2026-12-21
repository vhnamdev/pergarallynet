"""Measure UDP probe replies from the four mission rovers before a field run."""

import argparse
import json
from ipaddress import IPv4Address
from pathlib import Path
from statistics import median
from time import monotonic, time_ns

from .rejoin_election import SourceOffer, SourceProbe
from .rejoin_udp import Address, UdpPeer

FOLLOWER = "ugv-5"
MISSION_ROVERS = ("ugv-1", "ugv-2", "ugv-3", "ugv-4")
POLL_S = 0.05


def load_roster(path: Path) -> dict[str, Address]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {*MISSION_ROVERS, FOLLOWER}:
        raise ValueError("roster must contain ugv-1 through ugv-5")
    roster = {}
    for name, value in raw.items():
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{name} needs [IPv4 address, UDP port]")
        host, port = value
        if not isinstance(host, str) or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"invalid address for {name}")
        roster[name] = str(IPv4Address(host)), port
    if len(set(roster.values())) != len(roster):
        raise ValueError("robot UDP endpoints must be distinct")
    return roster


def respond(roster: dict[str, Address], vehicle_id: str) -> None:
    with UdpPeer(roster[vehicle_id], timeout_s=POLL_S) as peer:
        print(f"{vehicle_id} listening on {peer.address[0]}:{peer.address[1]}", flush=True)
        try:
            while True:
                try:
                    probe = peer.receive(roster)
                except (TimeoutError, ValueError):
                    continue
                if isinstance(probe, SourceProbe) and probe.follower_id == FOLLOWER:
                    peer.send(SourceOffer(probe, vehicle_id), roster[FOLLOWER])
        except KeyboardInterrupt:
            return


def measure(roster: dict[str, Address], rounds: int, window_s: float) -> dict:
    rtts = {name: [] for name in MISSION_ROVERS}
    send_errors = {name: 0 for name in MISSION_ROVERS}
    first_id = time_ns()
    with UdpPeer(roster[FOLLOWER], timeout_s=min(POLL_S, window_s)) as peer:
        for round_id in range(first_id, first_id + rounds):
            probe = SourceProbe(FOLLOWER, round_id)
            sent = {}
            for name in MISSION_ROVERS:
                sent_at = monotonic()
                try:
                    peer.send(probe, roster[name])
                except OSError:
                    send_errors[name] += 1
                else:
                    sent[name] = sent_at
            deadline = monotonic() + window_s
            replied = set()
            while len(replied) < len(sent) and monotonic() < deadline:
                try:
                    offer = peer.receive(roster)
                except (TimeoutError, ValueError):
                    continue
                now = monotonic()
                if (now <= deadline and isinstance(offer, SourceOffer) and offer.probe == probe
                        and offer.vehicle_id in sent and offer.vehicle_id not in replied):
                    rtts[offer.vehicle_id].append(round((now - sent[offer.vehicle_id]) * 1000, 3))
                    replied.add(offer.vehicle_id)
    return {
        name: {
            "received": len(samples),
            "sent": rounds,
            "send_errors": send_errors[name],
            "median_rtt_ms": median(samples) if samples else None,
            "rtt_ms": samples,
        }
        for name, samples in rtts.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    listen = commands.add_parser("respond")
    listen.add_argument("vehicle_id", choices=MISSION_ROVERS)
    probe = commands.add_parser("probe")
    probe.add_argument("--rounds", type=int, default=10)
    probe.add_argument("--window", type=float, default=0.3, help="Reply window in seconds")
    args = parser.parse_args()
    try:
        roster = load_roster(args.roster)
    except (OSError, ValueError) as err:
        parser.error(str(err))
    if args.command == "respond":
        respond(roster, args.vehicle_id)
    else:
        if args.rounds <= 0 or not 0 < args.window < float("inf"):
            parser.error("probe rounds and the finite reply window must be positive")
        print(json.dumps(measure(roster, args.rounds, args.window), indent=2))


if __name__ == "__main__":
    main()
