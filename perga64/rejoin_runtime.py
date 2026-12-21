"""Run the locked PergaRallyNet controller on one rover, one tick at a time."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import cos, hypot, isfinite, sin
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

from . import baselines, train_kf
from .evaluate_gate import SOURCES, load_models, select_commands
from .evaluate_intercept import CHASE_SPEED_MPS, Predict, lead_target
from .footprint import (
    BEACON_TICKS, CACHE_SIZE, MAX_AGE_TICKS, Footprint, FootprintObservation,
    Target, reference,
)
from .footprint_filter import smooth_footprints
from .learned_forecast import Forecaster, GatedPredictor
from .simulation import MAX_WHEEL_SPEED_MPS, REUNION_RADIUS_M, Pose, WheelCommand


@dataclass(frozen=True)
class RejoinDecision:
    command: WheelCommand
    source: str
    intercept: Target | None
    stale_close: bool


class RejoinObservations:
    """Maintain one cache in a common fixed local frame, with 0.1 s control ticks."""

    def _reset_observations(self) -> None:
        self.cache: tuple[Footprint, ...] = ()
        self.tick = -1
        self.pose = Pose(0.0, 0.0, 0.0)
        self.yaw_rate_rad_s = 0.0

    @staticmethod
    def odometry_position(x_m: float, y_m: float) -> tuple[float, float]:
        return x_m, y_m

    def relative_target(self, footprint: Footprint) -> Target:
        dx = footprint.x_m - self.pose.x_m
        dy = footprint.y_m - self.pose.y_m
        c, s = cos(self.pose.heading_rad), sin(self.pose.heading_rad)
        return Target(c * dx + s * dy, -s * dx + c * dy, self.tick - footprint.tick)

    def _observe(self, tick: int, pose: Pose, yaw_rate_rad_s: float,
                 beacons: Iterable[Footprint]) -> bool:
        if not isinstance(tick, Integral) or tick < 0 or (self.tick >= 0 and tick != self.tick + 1):
            raise ValueError("control ticks must be nonnegative and consecutive")
        if not all(map(isfinite, (pose.x_m, pose.y_m, pose.heading_rad, yaw_rate_rad_s))):
            raise ValueError("pose and yaw rate must be finite")
        marks = {mark.tick: mark for mark in self.cache if tick - mark.tick < MAX_AGE_TICKS}
        fresh = False
        for mark in beacons:
            if (not isinstance(mark.tick, Integral) or not 0 <= mark.tick <= tick
                    or not all(map(isfinite, (mark.x_m, mark.y_m)))):
                raise ValueError("beacon must have a valid measurement tick and finite position")
            if tick - mark.tick < MAX_AGE_TICKS and mark.tick not in marks:
                marks[mark.tick] = mark
                fresh = True

        self.tick, self.pose, self.yaw_rate_rad_s = tick, pose, yaw_rate_rad_s
        self.cache = tuple(marks[key] for key in sorted(marks)[-CACHE_SIZE:])
        return fresh


class RejoinController(RejoinObservations):
    """Run the learned controller with beacon and pose positions in the same local frame.

    Heading is counterclockwise from the frame's +x axis. Pass newly received
    footprints with original measurement ticks on the control clock.
    """

    def __init__(self, policy_dir: Path, forecaster_path: Path):
        self._models = load_models(policy_dir)
        if any(model.input_layer.in_features != train_kf.FEATURE_COUNT
               for model in self._models.values()):
            raise ValueError("PergaRallyNet requires the final 20-input policies")
        residual = Forecaster(residual=True)
        residual.load_state_dict(torch.load(forecaster_path, map_location="cpu", weights_only=True))
        self._residual = residual.eval()
        self.reset()

    def reset(self) -> None:
        """Start a new pursuit without reloading the checkpoints."""
        self._reset_observations()
        self.__dict__.pop("_kf_tracker", None)
        self._forecaster = GatedPredictor(self._residual, gap_s=float("inf"))
        self._forecast_tick: int | None = None
        self._prediction: Predict | None = None
        self._states = dict.fromkeys(self._models)
        self._smoothed: tuple[Footprint, ...] = ()

    @torch.inference_mode()
    def step(self, tick: int, pose: Pose, yaw_rate_rad_s: float,
             beacons: Iterable[Footprint] = ()) -> RejoinDecision:
        previous_cache = self.cache
        fresh = self._observe(tick, pose, yaw_rate_rad_s, beacons)
        if self.cache != previous_cache:
            self._smoothed = smooth_footprints(self.cache)

        features = train_kf.features(self, fresh, footprints=self._smoothed)
        target = None
        if self.cache:
            newest = self.cache[-1]
            if newest.tick != self._forecast_tick:
                self._forecaster.update(newest)
                self._prediction = self._forecaster.predictor()
                self._forecast_tick = newest.tick
            if self._prediction is not None:
                target = self.relative_target(lead_target(self, self._prediction))

        stale_close = (
            target is not None and target.age_ticks >= BEACON_TICKS
            and hypot(target.forward_m, target.left_m) <= REUNION_RADIUS_M
        )
        geometry = reference(FootprintObservation(target, fresh, yaw_rate_rad_s))
        tensor = torch.tensor([[features]], dtype=torch.float32)
        candidates = []
        for name, model in self._models.items():
            output, self._states[name] = model(tensor, self._states[name])
            candidates.append(output[:, 0].numpy() * MAX_WHEEL_SPEED_MPS)
        candidates.append(np.array([[geometry.left_mps, geometry.right_mps]]))
        position = (target.forward_m, target.left_m) if target is not None else (0.0, 0.0)
        chosen, sources = select_commands(
            np.stack(candidates, axis=1), np.array([position]),
            np.array([target is not None and not stale_close]),
        )
        return RejoinDecision(WheelCommand(*chosen[0].tolist()), SOURCES[sources[0]], target, stale_close)


class KalmanRejoinController(RejoinObservations):
    """Run the locked KF-CV pursuit baseline on the same field inputs."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._reset_observations()
        self._estimator = baselines.make_estimator("kf_cv", baselines.POLICY_PARAMS["kf_cv"])
        self._seen = None
        self._prediction: Predict | None = None

    def step(self, tick: int, pose: Pose, yaw_rate_rad_s: float,
             beacons: Iterable[Footprint] = ()) -> RejoinDecision:
        self._observe(tick, pose, yaw_rate_rad_s, beacons)
        target = None
        if self.cache:
            newest = self.cache[-1]
            if newest.tick != self._seen:
                self._estimator.update(newest)
                self._prediction = self._estimator.predictor()
                self._seen = newest.tick
            if self._prediction is not None:
                target = self.relative_target(baselines.lead_target_speed(self, self._prediction, CHASE_SPEED_MPS))
        command = baselines.pursuit(target, 0.47)
        left, right = np.clip((command.left_mps, command.right_mps), -MAX_WHEEL_SPEED_MPS, MAX_WHEEL_SPEED_MPS)
        return RejoinDecision(WheelCommand(float(left), float(right)), "kf_cv", target, False)
