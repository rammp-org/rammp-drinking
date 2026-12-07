"""Unit tests for drinking C4 quintic B-spline trajectory execution (motion.spline.use).
Verifies that cup carry/lift/approach/set-down moves carry (positions, velocities, accelerations)
through ExecuteJointTrajectory and satisfy carrying quintic-Hermite velocity/acceleration caps.
(python3 tests/unit_spline.py)"""

from __future__ import annotations

import unittest
from contextlib import contextmanager

import fixture  # noqa: F401
import numpy as np  # noqa: E402

from cup_robot import CupRobot, CupScene  # noqa: E402
from rammp_drinking import actions, config  # noqa: E402
from rammp_drinking.config import captured, cfg  # noqa: E402
from rammp_drinking.handle import Handle  # noqa: E402
from rammp_drinking.mug import Mug  # noqa: E402
from rammp_feeding import config as feeding_config, scene  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402

try:
    from rammp_feeding import spline  # noqa: E402
    HAS_SPLINE = True
except ImportError:
    spline = None
    HAS_SPLINE = False


@contextmanager
def setting(values: dict):
    old = {k: cfg.get(k, KeyError) for k in values}
    for k, v in values.items():
        feeding_config._set(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            feeding_config._set(cfg, k, v) if v is not KeyError else None


@unittest.skipUnless(HAS_SPLINE, "requires rammp-feeding with rammp_feeding/spline.py")
class DrinkingSplineTests(unittest.TestCase):
    def setUp(self):
        config.save_session({})
        scene.measured_mouth(None)

    def tearDown(self):
        scene.measured_mouth(None)

    def test_carry_off_by_default_sends_positions_only(self):
        self.assertFalse(cfg.get("motion.spline.use", False))
        sc = CupScene()
        robot = CupRobot(sc, captured("drink_hold"))
        h = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        arm = Arm(robot, kin=robot.kin, held=Mug(h, sc.table_z, kin=robot.kin))
        actions.carry(arm, captured("drink_deliver"), "to drink_deliver")
        self.assertTrue(all(g.get("velocities") is None and g.get("accelerations") is None for g in robot.goals))

    def test_carry_and_straight_lift_with_spline_respect_carrying_quintic_caps(self):
        sc = CupScene()
        robot = CupRobot(sc, captured("drink_hold"))
        h = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        arm = Arm(robot, kin=robot.kin, held=Mug(h, sc.table_z, kin=robot.kin))
        with setting({
            "motion.spline.use": True,
            "motion.spline.carrying_dps": 32.0,
            "motion.spline.carrying_accel_dps2": 18.0,
            "motion.spline.carrying_jerk_dps3": 80.0,
        }):
            actions.carry(arm, captured("drink_deliver"), "to drink_deliver")
            carry_goal = next(g for g in robot.goals if len(g["positions"]) > 10)
            self.assertIsNotNone(carry_goal["velocities"])
            self.assertIsNotNone(carry_goal["accelerations"])
            vp, ap, _ = spline.quintic_peaks(
                np.degrees(carry_goal["positions"]),
                np.degrees(carry_goal["velocities"]),
                np.degrees(carry_goal["accelerations"]),
                carry_goal["times"],
            )
            self.assertLessEqual(float(vp.max()), 32.0 * (1.0 + 1e-3))
            self.assertLessEqual(float(ap.max()), 18.0 * (1.0 + 1e-3))
            np.testing.assert_allclose(carry_goal["velocities"][0], 0.0, atol=1e-9)
            np.testing.assert_allclose(carry_goal["velocities"][-1], 0.0, atol=1e-9)
            np.testing.assert_allclose(carry_goal["accelerations"][0], 0.0, atol=1e-9)
            np.testing.assert_allclose(carry_goal["accelerations"][-1], 0.0, atol=1e-9)

            # Retrace back to drink_hold also carries valid reversed spline derivatives
            way = arm.last_travel
            self.assertTrue(arm.retrace(way, "back to drink_hold"))
            ret = robot.goals[-1]
            self.assertIsNotNone(ret["velocities"])
            self.assertIsNotNone(ret["accelerations"])
            vp_r, ap_r, _ = spline.quintic_peaks(
                np.degrees(ret["positions"]), np.degrees(ret["velocities"]),
                np.degrees(ret["accelerations"]), ret["times"])
            self.assertLessEqual(float(vp_r.max()), 32.0 * (1.0 + 1e-3))
            self.assertLessEqual(float(ap_r.max()), 18.0 * (1.0 + 1e-3))


if __name__ == "__main__":
    unittest.main()
