"""Transport-independent reunion discovery for a follower and one beacon source."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

from .footprint import BEACON_TICKS, MAX_AGE_TICKS, Footprint
from .mission_progress import MissionIndex


@dataclass(frozen=True)
class Session:
    follower_id: str
    leader_id: str
    request_id: int


@dataclass(frozen=True)
class RejoinRequest:
    session: Session


@dataclass(frozen=True)
class RejoinAck:
    session: Session


@dataclass(frozen=True)
class SourceKeepalive:
    session: Session


@dataclass(frozen=True)
class PositionBeacon:
    session: Session
    footprint: Footprint
    frame_id: str | None = None


@dataclass(frozen=True)
class MissionProgress:
    session: Session
    footprint: Footprint
    frame_id: str
    mission: MissionIndex


class BeaconSource:
    """Serve one reunion session without restarting the beacon clock on a retry."""

    def __init__(self, leader_id: str):
        self.leader_id = leader_id
        self.session: Session | None = None
        self._latest: PositionBeacon | None = None
        self._next_tick = 0

    def on_request(self, request: RejoinRequest, tick: int) -> tuple[RejoinAck | PositionBeacon, ...]:
        if request.session.leader_id != self.leader_id:
            return ()
        if self.session is None:
            self.session = request.session
            self._next_tick = tick
        if request.session != self.session:
            return ()
        ack = RejoinAck(request.session)
        return (ack,) if self._latest is None else (ack, self._latest)

    def sample(self, tick: int, x_m: float, y_m: float, *, measurement_tick: int | None = None,
               frame_id: str | None = None) -> PositionBeacon | None:
        if self.session is None or tick < self._next_tick:
            return None
        self._next_tick = tick + BEACON_TICKS
        stamp = tick if measurement_tick is None else measurement_tick
        self._latest = PositionBeacon(self.session, Footprint(stamp, x_m, y_m), frame_id)
        return self._latest


class RejoinReceiver:
    """Retry discovery, then accept fresh samples from the acknowledged session."""

    def __init__(self, session: Session, *, start_tick: int = 0,
                 retry_ticks: int = 10, timeout_ticks: int = 50):
        if not 0 < retry_ticks < timeout_ticks:
            raise ValueError("retry interval must be positive and shorter than discovery timeout")
        self.session = session
        self.ack_tick: int | None = None
        self._next_request = start_tick
        self._deadline = start_tick + timeout_ticks
        self._retry_ticks = retry_ticks
        self._seen: set[int] = set()

    def timed_out(self, tick: int) -> bool:
        return self.ack_tick is None and tick >= self._deadline

    def request(self, tick: int) -> RejoinRequest | None:
        if self.ack_tick is not None or self.timed_out(tick) or tick < self._next_request:
            return None
        self._next_request = tick + self._retry_ticks
        return RejoinRequest(self.session)

    def on_ack(self, ack: RejoinAck, tick: int) -> str:
        if ack.session != self.session:
            return "wrong_session"
        if self.timed_out(tick):
            return "ack_after_timeout"
        if self.ack_tick is not None:
            return "duplicate_ack"
        self.ack_tick = tick
        return "ack_accepted"

    def on_beacon(self, beacon: PositionBeacon, tick: int) -> tuple[str, Footprint | None]:
        if beacon.session != self.session:
            return "wrong_session", None
        if self.ack_tick is None:
            return "before_ack", None
        mark = beacon.footprint
        if (not isinstance(mark.tick, Integral) or not 0 <= mark.tick <= tick
                or not all(map(isfinite, (mark.x_m, mark.y_m)))):
            return "invalid_beacon", None
        if tick - mark.tick >= MAX_AGE_TICKS:
            return "expired_beacon", None
        self._seen = {stamp for stamp in self._seen if tick - stamp < MAX_AGE_TICKS}
        if mark.tick in self._seen:
            return "duplicate_beacon", None
        self._seen.add(mark.tick)
        return "beacon_accepted", mark

    def has_fresh_beacon(self, tick: int) -> bool:
        return bool(self._seen) and tick - max(self._seen) < MAX_AGE_TICKS
