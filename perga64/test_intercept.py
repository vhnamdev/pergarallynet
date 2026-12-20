"""Checks for timestamp-aware extrapolation and intercept horizon selection."""

from math import atan2, hypot
import unittest

from .evaluate_intercept import forecast, lead_target
from .footprint import GROUP_SPEED_MPS, Footprint, FootprintScenario, FootprintWorld
from .simulation import DT, wrap_angle


class InterceptTests(unittest.TestCase):
    def test_extrapolation_respects_missing_beacon_intervals(self):
        history = [Footprint(0, 0, 0), Footprint(50, 1, 2), Footprint(150, 3, 6)]
        for mode in ("velocity_2", "line_3"):
            with self.subTest(mode=mode):
                x, y = forecast(history, mode)(200)
                self.assertAlmostEqual(x, 4.0)
                self.assertAlmostEqual(y, 8.0)

    def test_fixed_acceleration_recovers_quadratic_with_irregular_beacons(self):
        history = [Footprint(0, 0.0, 0.0), Footprint(10, 0.5, 2.0), Footprint(30, 4.5, 6.0)]
        x, y = forecast(history, "constant_acceleration")(40)
        self.assertAlmostEqual(x, 8.0)
        self.assertAlmostEqual(y, 8.0)

    def test_s_curve_reverses_curvature_with_continuous_motion(self):
        circle = FootprintScenario.from_seed(0)
        curve = FootprintScenario.from_seed(0, path="s_curve")
        self.assertEqual(circle.initial_pose, curve.initial_pose)
        self.assertEqual(circle.channel, curve.channel)
        self.assertEqual(circle.group_position(200), curve.group_position(200))
        self.assertNotEqual(circle.group_position(300), curve.group_position(300))

        headings = {}
        for tick in (198, 199, 200, 201, 398, 399, 400, 401):
            x, y = curve.group_position(tick)
            nx, ny = curve.group_position(tick + 1)
            self.assertAlmostEqual(hypot(nx - x, ny - y) / DT, GROUP_SPEED_MPS, places=5)
            headings[tick] = atan2(ny - y, nx - x)
        before = wrap_angle(headings[199] - headings[198])
        after = wrap_angle(headings[201] - headings[200])
        self.assertAlmostEqual(before, -after)
        self.assertLess(abs(wrap_angle(headings[200] - headings[199])), 0.01)
        self.assertLess(abs(wrap_angle(headings[400] - headings[399])), 0.01)
        self.assertAlmostEqual(headings[400], headings[401])

    def test_learned_forecast_uses_two_point_fallback(self):
        history = [Footprint(50, 1, 2), Footprint(150, 3, 6)]
        self.assertEqual(forecast(history, "learned_linear_3")(200),
                         forecast(history, "velocity_2")(200))

    def test_chase_selects_first_reachable_half_second(self):
        world = FootprintWorld(FootprintScenario.from_seed(0))
        world.observe()
        tried = []

        def stationary(tick):
            tried.append(tick)
            return 2.0, 0.0

        target = lead_target(world, stationary)
        self.assertEqual((target.x_m, target.y_m), (2.0, 0.0))
        self.assertEqual(tried[-1], 50)
        self.assertEqual(tried, list(range(0, 51, 5)))


if __name__ == "__main__":
    unittest.main()
