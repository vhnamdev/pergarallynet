"""Measure peer reachability, UDP round-trip delay and relative clock offsets."""

import argparse
import json
from dataclasses import dataclass
from ipaddress import IPv4Address
from math import isfinite
from pathlib import Path
from statistics import median
from time import monotonic_ns, sleep, time_ns

from .rejoin_election import SourceOffer, SourceProbe
from .rejoin_udp import Address, UdpPeer

FOLLOWER = "ugv-5"
MISSION_ROVERS = ("ugv-1", "ugv-2", "ugv-3", "ugv-4")
POLL_S = 0.05
NS_PER_MS = 1_000_000
CLOCK_STEP_NS = 2 * NS_PER_MS


@dataclass(frozen=True)
class ClockEstimate:
    lower_ns: int
    upper_ns: int

    @property
    def offset_ms(self) -> float:
        return (self.lower_ns + self.upper_ns) / (2 * NS_PER_MS)

    @property
    def uncertainty_ms(self) -> float:
        return (self.upper_ns - self.lower_ns) / (2 * NS_PER_MS)

    @property
    def absolute_bound_ms(self) -> float:
        return max(abs(self.lower_ns), abs(self.upper_ns)) / NS_PER_MS


def estimate_clock(sent_ns: int, remote_times_ns: tuple[int, int], received_ns: int,
                   elapsed_ns: int) -> ClockEstimate | None:
    """Bound the peer's offset relative to R5 with nonnegative path delays."""
    peer_received_ns, peer_sent_ns = remote_times_ns
    if abs(received_ns - sent_ns - elapsed_ns) > CLOCK_STEP_NS or peer_sent_ns < peer_received_ns:
        return None
    lower, upper = peer_sent_ns - received_ns, peer_received_ns - sent_ns
    return ClockEstimate(lower, upper) if lower <= upper else None


def summarize_clock(estimates: list[ClockEstimate], budget_ms: float | None) -> dict:
    best = min(estimates, key=lambda sample: sample.uncertainty_ms, default=None)
    worst = max((sample.absolute_bound_ms for sample in estimates), default=None)
    status = "unmeasured"
    if best is not None:
        if budget_ms is None:
            status = "measured"
        elif any(sample.lower_ns > budget_ms * NS_PER_MS or sample.upper_ns < -budget_ms * NS_PER_MS
                 for sample in estimates):
            status = "outside_budget"
        elif worst <= budget_ms:
            status = "within_budget"
        else:
            status = "inconclusive"
    return {
        "clock_samples": len(estimates),
        "clock_offset_ms": round(best.offset_ms, 3) if best is not None else None,
        "clock_uncertainty_ms": round(best.uncertainty_ms, 3) if best is not None else None,
        "max_abs_clock_bound_ms": round(worst, 3) if worst is not None else None,
        "clock_budget_ms": budget_ms,
        "clock_status": status,
    }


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
                received_ns = time_ns()
                if isinstance(probe, SourceProbe) and probe.follower_id == FOLLOWER:
                    try:
                        peer.send(SourceOffer(probe, vehicle_id, (received_ns, time_ns())), roster[FOLLOWER])
                    except OSError:
                        continue
        except KeyboardInterrupt:
            return


def measure(roster: dict[str, Address], rounds: int, window_s: float, *,
            clock_budget_ms: float | None = None, interval_s: float = 0.0) -> dict:
    rtts = {name: [] for name in MISSION_ROVERS}
    clock_samples = {name: [] for name in MISSION_ROVERS}
    send_errors = {name: 0 for name in MISSION_ROVERS}
    first_id = time_ns()
    with UdpPeer(roster[FOLLOWER], timeout_s=min(POLL_S, window_s)) as peer:
        for index in range(rounds):
            round_id = first_id + index
            probe = SourceProbe(FOLLOWER, round_id)
            sent = {}
            for name in MISSION_ROVERS:
                sent_at, sent_ns = monotonic_ns(), time_ns()
                try:
                    peer.send(probe, roster[name])
                except OSError:
                    send_errors[name] += 1
                else:
                    sent[name] = sent_at, sent_ns
            deadline = monotonic_ns() + round(window_s * 1e9)
            replied = set()
            while len(replied) < len(sent) and monotonic_ns() < deadline:
                try:
                    offer = peer.receive(roster)
                except (TimeoutError, ValueError):
                    continue
                now, received_ns = monotonic_ns(), time_ns()
                if (now <= deadline and isinstance(offer, SourceOffer) and offer.probe == probe
                        and offer.vehicle_id in sent and offer.vehicle_id not in replied):
                    sent_at, sent_ns = sent[offer.vehicle_id]
                    elapsed_ns = now - sent_at
                    rtts[offer.vehicle_id].append(round(elapsed_ns / NS_PER_MS, 3))
                    if offer.clock_times_ns is not None:
                        estimate = estimate_clock(sent_ns, offer.clock_times_ns, received_ns, elapsed_ns)
                        if estimate is not None:
                            clock_samples[offer.vehicle_id].append(estimate)
                    replied.add(offer.vehicle_id)
            if interval_s > 0 and index + 1 < rounds:
                sleep(interval_s)
    return {
        name: {
            "received": len(samples),
            "sent": rounds,
            "send_errors": send_errors[name],
            "median_rtt_ms": median(samples) if samples else None,
            "rtt_ms": samples,
            **summarize_clock(clock_samples[name], clock_budget_ms),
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
    probe.add_argument("--interval", type=float, default=0.0, help="Seconds between probe rounds")
    probe.add_argument("--max-clock-error-ms", type=float, help="Require all peers within this relative clock budget")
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
        if not isfinite(args.interval) or args.interval < 0:
            parser.error("probe interval must be finite and nonnegative")
        budget = args.max_clock_error_ms
        if budget is not None and (not isfinite(budget) or budget <= 0):
            parser.error("clock budget must be finite and positive")
        report = measure(roster, args.rounds, args.window, clock_budget_ms=budget, interval_s=args.interval)
        print(json.dumps(report, indent=2))
        if budget is not None and any(peer["clock_status"] != "within_budget" for peer in report.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
