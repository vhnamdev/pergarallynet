"""Choose a temporary beacon source from replies to a fresh discovery round."""

from collections.abc import Iterable
from dataclasses import dataclass
from random import Random

from .footprint import BEACON_TICKS
from .rejoin_handshake import Session

OFFER_TICKS = 3
SOURCE_TIMEOUT_TICKS = 3 * BEACON_TICKS


@dataclass(frozen=True)
class SourceProbe:
    follower_id: str
    round_id: int


@dataclass(frozen=True)
class SourceOffer:
    probe: SourceProbe
    vehicle_id: str
    clock_times_ns: tuple[int, int] | None = None


class SourceElection:
    def __init__(self, follower_id: str, roster: Iterable[str], rng: Random, *,
                 first_round_id: int = 1):
        self._follower_id = follower_id
        self._roster = set(roster) - {follower_id}
        self._rng = rng
        self.probe: SourceProbe | None = None
        self._offers: set[str] = set()
        self._round = first_round_id - 1

    def begin(self) -> SourceProbe:
        self._round += 1
        self.probe = SourceProbe(self._follower_id, self._round)
        self._offers.clear()
        return self.probe

    def on_offer(self, offer: SourceOffer) -> None:
        if offer.probe == self.probe and offer.vehicle_id in self._roster:
            self._offers.add(offer.vehicle_id)

    def choose(self, *, previous_source: str | None = None) -> Session | None:
        if self.probe is None:
            raise RuntimeError("begin discovery before selecting a source")
        candidates = self._offers - {previous_source}
        vehicle_id = self._rng.choice(sorted(candidates or self._offers)) if self._offers else None
        self.probe = None
        return None if vehicle_id is None else Session(self._follower_id, vehicle_id, self._round)
