"""IPv4 UDP transport for reunion packets on an existing IP network."""

import json
from socket import AF_INET, SOCK_DGRAM, socket

from .footprint import Footprint
from .rejoin_election import SourceOffer, SourceProbe
from .mission_progress import MissionIndex
from .rejoin_handshake import MissionProgress, PositionBeacon, RejoinAck, RejoinRequest, Session, SourceKeepalive

Packet = SourceProbe | SourceOffer | RejoinRequest | RejoinAck | PositionBeacon | SourceKeepalive | MissionProgress
Address = tuple[str, int]
MAX_PACKET_BYTES = 1024


def packet_sender(packet: Packet) -> str:
    if isinstance(packet, SourceProbe):
        return packet.follower_id
    if isinstance(packet, SourceOffer):
        return packet.vehicle_id
    if isinstance(packet, (RejoinRequest, SourceKeepalive)):
        return packet.session.follower_id
    return packet.session.leader_id


def encode(packet: Packet) -> bytes:
    if isinstance(packet, SourceProbe):
        fields = ["probe", packet.follower_id, packet.round_id]
    elif isinstance(packet, SourceOffer):
        fields = ["offer", packet.probe.follower_id, packet.probe.round_id, packet.vehicle_id]
        if packet.clock_times_ns is not None:
            fields.extend(packet.clock_times_ns)
    else:
        if isinstance(packet, RejoinRequest):
            kind = "request"
        elif isinstance(packet, SourceKeepalive):
            kind = "keepalive"
        else:
            kind = "ack"
        session = packet.session
        fields = [kind, session.follower_id, session.request_id, session.leader_id]
        if isinstance(packet, PositionBeacon):
            fields[0] = "beacon"
            mark = packet.footprint
            fields.extend((mark.tick, mark.x_m, mark.y_m))
            if packet.frame_id is not None:
                fields.append(packet.frame_id)
        if isinstance(packet, MissionProgress):
            fields[0] = "mission_progress"
            mark, mission = packet.footprint, packet.mission
            fields.extend((mark.tick, mark.x_m, mark.y_m, packet.frame_id,
                           mission.plan_id, mission.count, mission.seq))
    return json.dumps([1, *fields], allow_nan=False, separators=(",", ":")).encode("utf-8")


def decode(data: bytes) -> Packet:
    if len(data) > MAX_PACKET_BYTES:
        raise ValueError("reunion datagram is oversized")
    record = json.loads(data)
    if not isinstance(record, list) or len(record) < 4 or type(record[0]) is not int or record[0] != 1:
        raise ValueError("invalid reunion packet header")
    _, kind, follower, epoch, *rest = record
    if not isinstance(follower, str) or not follower or type(epoch) is not int or epoch < 1:
        raise ValueError("invalid follower or round ID")
    probe = SourceProbe(follower, epoch)
    if kind == "probe" and not rest:
        return probe
    if not rest or not isinstance(rest[0], str) or not rest[0] or rest[0] == follower:
        raise ValueError("invalid responding vehicle ID")
    source = rest[0]
    session = Session(follower, source, epoch)
    if kind == "offer" and len(rest) == 3:
        received, sent = rest[1:]
        if type(received) is int and type(sent) is int and 0 < received <= sent < 2**63:
            return SourceOffer(probe, source, (received, sent))
        raise ValueError("invalid clock timestamps in source offer")
    if len(rest) == 1:
        if kind == "offer":
            return SourceOffer(probe, source)
        if kind == "request":
            return RejoinRequest(session)
        if kind == "ack":
            return RejoinAck(session)
        if kind == "keepalive":
            return SourceKeepalive(session)
    if kind == "beacon" and len(rest) in (4, 5):
        _, tick, x_m, y_m, *frame = rest
        if type(tick) is int and tick >= 0 and all(
            type(value) in (int, float) and -float("inf") < value < float("inf") for value in (x_m, y_m)
        ) and (not frame or isinstance(frame[0], str) and bool(frame[0])):
            return PositionBeacon(session, Footprint(tick, x_m, y_m), frame[0] if frame else None)
    if kind == "mission_progress" and len(rest) == 8:
        _, tick, x_m, y_m, frame, plan_id, count, seq = rest
        if (type(tick) is int and tick >= 0 and isinstance(frame, str) and frame
                and all(type(v) in (int, float) and -float("inf") < v < float("inf") for v in (x_m, y_m))):
            return MissionProgress(session, Footprint(tick, x_m, y_m), frame, MissionIndex(plan_id, count, seq))
    raise ValueError("invalid reunion packet payload")


class UdpPeer:
    """Send and receive packets using a roster of robot IPv4 addresses and ports."""

    def __init__(self, bind: Address, timeout_s: float = 0.2):
        self._socket = socket(AF_INET, SOCK_DGRAM)
        try:
            self._socket.bind(bind)
            self._socket.settimeout(timeout_s)
        except (OSError, ValueError):
            self._socket.close()
            raise
        self.address: Address = self._socket.getsockname()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._socket.close()

    def send(self, packet: Packet, destination: Address) -> None:
        self._socket.sendto(encode(packet), destination)

    def receive(self, roster: dict[str, Address], *, timeout_s: float | None = None) -> Packet:
        if timeout_s is not None:
            self._socket.settimeout(timeout_s)
        data, address = self._socket.recvfrom(MAX_PACKET_BYTES + 1)
        packet = decode(data)
        if roster.get(packet_sender(packet)) != address:
            raise ValueError("sender does not match the configured peer address")
        return packet
