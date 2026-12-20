"""Causal regularized smoothing of the timestamped footprints already in cache."""

from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from .footprint import BEACON_TICKS, CACHE_SIZE, Footprint

RECENCY_DECAY_BEACONS = 2.0
ACCELERATION_RIDGE = 0.25


@lru_cache(maxsize=256)
def _smoothing_matrix(relative_ticks: tuple[int, ...]) -> np.ndarray:
    times = np.asarray(relative_ticks, dtype=float) / BEACON_TICKS
    design = np.column_stack((np.ones_like(times), times, 0.5 * times * times))
    weights = np.exp(times / RECENCY_DECAY_BEACONS)
    weighted_transpose = design.T * weights
    normal = weighted_transpose @ design
    normal[2, 2] += ACCELERATION_RIDGE
    return design[-3:] @ np.linalg.solve(normal, weighted_transpose)


def smooth_footprints(history: Sequence[Footprint]) -> tuple[Footprint, ...]:
    """Return denoised copies of the latest three marks, preserving their timestamps."""
    marks = tuple(history[-CACHE_SIZE:])
    if len(marks) < 3:
        return marks
    clock = marks[-1].tick
    matrix = _smoothing_matrix(tuple(mark.tick - clock for mark in marks))
    positions = np.asarray([(mark.x_m, mark.y_m) for mark in marks])
    output = (matrix @ positions).tolist()
    return tuple(Footprint(mark.tick, *position)
                 for mark, position in zip(marks[-3:], output, strict=True))
