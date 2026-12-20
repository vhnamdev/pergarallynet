"""Causal downweighting of observations before an unexpected change in motion."""

from functools import lru_cache
from math import hypot

import numpy as np

from .evaluate_intercept import MAX_FORECAST_TICKS, forecast
from .footprint import BEACON_TICKS, Footprint
from .footprint_filter import ACCELERATION_RIDGE, RECENCY_DECAY_BEACONS, _smoothing_matrix, smooth_footprints

SIGMA_MULTIPLIER = 3.0
PROVISIONAL_WEIGHT = 0.25
CONFIRMED_WEIGHT = 0.10


@lru_cache(maxsize=512)
def weighted_matrix(ticks: tuple[int, ...], before_change: tuple[bool, ...], weight: float) -> np.ndarray:
    times = np.asarray(ticks, dtype=float) / BEACON_TICKS
    design = np.column_stack((np.ones_like(times), times, 0.5 * times * times))
    weights = np.exp(times / RECENCY_DECAY_BEACONS) * np.where(before_change, weight, 1.0)
    weighted_transpose = design.T * weights
    normal = weighted_transpose @ design
    normal[2, 2] += ACCELERATION_RIDGE
    return design[-3:] @ np.linalg.solve(normal, weighted_transpose)


@lru_cache(maxsize=2048)
def innovation_scale(ticks: tuple[int, ...], older: tuple[bool, ...], weight: float, elapsed: int) -> float:
    """Measurement-noise gain of the existing quadratic predictor plus the new beacon."""
    matrix = weighted_matrix(ticks, older, weight) if any(older) else _smoothing_matrix(ticks)
    recent = ticks[-3:]
    horizon = min(elapsed, MAX_FORECAST_TICKS)
    polynomial = [np.prod([(horizon - other) / (sample - other) for other in recent if other != sample])
                  for sample in recent]
    return float(np.linalg.norm(np.r_[1.0, polynomial @ matrix]))


class MotionChangeForecast:
    def __init__(self, noise_std_m: float):
        self.noise_std_m = noise_std_m
        self.history = ()
        self.prediction = None
        self.pending = None
        self.confirmed_tick = None
        self.suspicions = 0
        self.confirmations = 0

    def _predictor(self, history: tuple[Footprint, ...], change_tick: int | None, weight: float):
        clock = history[-1].tick
        ticks = tuple(mark.tick - clock for mark in history)
        older = tuple(change_tick is not None and mark.tick < change_tick for mark in history)
        if len(history) >= 3 and any(older):
            positions = np.asarray([(mark.x_m, mark.y_m) for mark in history])
            filtered = weighted_matrix(ticks, older, weight) @ positions
            marks = tuple(Footprint(mark.tick, *xy) for mark, xy in zip(history[-3:], filtered, strict=True))
        else:
            marks = smooth_footprints(history)
        return forecast(marks, "constant_acceleration"), ticks, older, weight

    def _innovation(self, point: Footprint, reference):
        predict, ticks, older, weight, clock = reference
        x, y = predict(point.tick)
        dx, dy = point.x_m - x, point.y_m - y
        threshold = SIGMA_MULTIPLIER * self.noise_std_m * innovation_scale(ticks, older, weight, point.tick - clock)
        return dx, dy, hypot(dx, dy) > threshold

    def update(self, history: tuple[Footprint, ...]):
        if not history:
            self.history = ()
            self.prediction = None
            self.pending = None
            self.confirmed_tick = None
            return None
        if history == self.history:
            return self.prediction
        point = history[-1]
        if (not self.history or point.tick > self.history[-1].tick) and len(history) >= 4:
            previous = history[:-1]
            stable = (*self._predictor(previous, self.confirmed_tick, CONFIRMED_WEIGHT), previous[-1].tick)
            if self.pending is not None:
                onset, px, py, original = self.pending
                dx, dy, surprising = self._innovation(point, original)
                if surprising and dx * px + dy * py > 0:
                    self.confirmed_tick = onset
                    self.confirmations += 1
                self.pending = None
            else:
                dx, dy, surprising = self._innovation(point, stable)
                if surprising:
                    self.pending = (point.tick, dx, dy, stable)
                    self.suspicions += 1
        elif not self.history or point.tick > self.history[-1].tick:
            self.pending = None
        onset, weight = ((self.pending[0], PROVISIONAL_WEIGHT) if self.pending is not None
                         else (self.confirmed_tick, CONFIRMED_WEIGHT))
        self.prediction = self._predictor(history, onset, weight)[0]
        self.history = history
        return self.prediction
