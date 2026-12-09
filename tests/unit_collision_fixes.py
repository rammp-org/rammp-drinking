"""Unit tests for drinking collision/state fixes:
- actions.user_boxes_from_last_mouth ignores stale overlapping last_mouth.json instead of deadlocking swing
- actions._save_last_cup writes bottom XY and actions._arm_shape passes 2D cup XY to diverse_seeds
- planner_wait re-pushing robot._repush_world after a planner "busy" response
- actions.rise_off_cup reading the standing cup's start refusal under either name (cup, drinking_cup)
(python3 tests/unit_collision_fixes.py)"""

from __future__ import annotations

import json
import time
import unittest
from unittest import mock

import fixture  # noqa: F401
import numpy as np  # noqa: E402

from rammp_drinking import actions, config, planner_wait, reachability  # noqa: E402
from rammp_drinking.config import captured  # noqa: E402
from rammp_drinking.handle import Handle, grasp_poses  # noqa: E402
from rammp_drinking.mug import Gripper, Mug, cup_axis  # noqa: E402
from cup_robot import CupRobot, CupScene  # noqa: E402
from rammp_feeding import scene  # noqa: E402
from rammp_feeding.arm import Arm, PlanError  # noqa: E402
from rammp_feeding.config import state_dir  # noqa: E402


class DrinkingCollisionFixesTests(unittest.TestCase):
    def setUp(self):
        config.save_session({})
        scene.measured_mouth(None)

    def tearDown(self):
        scene.measured_mouth(None)
        (state_dir() / "utensil_state.json").unlink(missing_ok=True)
        (state_dir() / "last_mouth.json").unlink(missing_ok=True)
        (state_dir() / "last_cup.json").unlink(missing_ok=True)

    def test_last_mouth_overlapping_drink_deliver_clears_stale_boxes_instead_of_deadlocking(self):
        sc = CupScene()
        robot = CupRobot(sc, captured("drink_hold"))
        h = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        arm = Arm(robot, kin=robot.kin, held=Mug(h, sc.table_z, kin=robot.kin))
        Te, _ = arm.tool(captured("drink_deliver"))
        p = state_dir() / "last_mouth.json"
        p.write_text(json.dumps(dict(mouth=[float(v) for v in Te], t=time.time() - 60.0)))
        self.assertFalse(actions.user_boxes_from_last_mouth(arm))
        self.assertIsNone(scene.user_mouth())

    def test_save_last_cup_writes_bottom_xy_and_arm_shape_passes_2d_cup_xy(self):
        sc = CupScene()
        robot = CupRobot(sc, captured("home"))
        h = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        actions._save_last_cup(h, sc.table_z, holding=False)
        p = state_dir() / "last_cup.json"
        self.assertTrue(p.is_file())
        rec = json.loads(p.read_text())
        bottom, _ = cup_axis(h)
        np.testing.assert_allclose(rec["cup_xy"], bottom[:2], atol=1e-4)
        self.assertFalse(rec["holding"])

        seen = []
        real_seeds = reachability.diverse_seeds

        def spy_seeds(arm, q0=None, cup_xy=None, yaw_deg=None):
            seen.append(cup_xy)
            return real_seeds(arm, q0=q0, cup_xy=cup_xy, yaw_deg=yaw_deg)

        arm = Arm(robot, kin=robot.kin, held=Gripper())
        with mock.patch.object(reachability, "diverse_seeds", spy_seeds):
            q = actions._arm_shape(arm, grasp_poses(h), h)
        self.assertIsNotNone(q)
        self.assertEqual(len(seen), 1)
        np.testing.assert_allclose(seen[0], bottom[:2], atol=1e-6)

    def test_rise_off_cup_reads_the_cup_by_either_name(self):
        """The planner names the standing cup "cup" from our world file and "drinking_cup" over update_scene
        (planner.update_scene.prefix): the rise off it is taken either way, wherever the cup stands in the list."""
        class FakeArm:
            def __init__(self):
                self.ups = []

            def tool(self, q=None):
                return np.array([0.5, 0.0, 0.2]), np.eye(3)

            def straight(self, T, R, mps, label, **kw):
                self.ups.append((round(float(T[2]) - 0.2, 4), kw.get("inside")))
        msg = ("INVALID_START_STATE_WORLD_COLLISION: the start is in collision [start collides with %s (8 mm)%s]")
        for name in ("cup", "drinking_cup"):
            for extra in ("", ", drinking_table (2 mm)"):
                for text in (msg % (name, extra), msg % ("table (1 mm), " + name, extra)):
                    self.assertEqual(actions.start_in_cup_mm(text), 8.0, text)
                    arm = FakeArm()
                    self.assertTrue(actions.rise_off_cup(arm, PlanError(text)), text)
                    self.assertEqual(arm.ups, [(0.038, ("cup",))])
        for text in (msg % ("drinking_table", ""), msg % ("drinking_cupboard", ""), msg % ("teacup", ""),
                     "IK_FAIL: no arm shape at the goal"):
            self.assertIsNone(actions.start_in_cup_mm(text), text)
            arm = FakeArm()
            self.assertFalse(actions.rise_off_cup(arm, PlanError(text)), text)
            self.assertEqual(arm.ups, [])

    def test_planner_wait_repushes_world_after_busy(self):
        calls = {"plan": 0, "repush": 0}

        class DummyRobot:
            def check(self):
                pass

            def _repush_world(self):
                calls["repush"] += 1

            def plan_pose(self, *a, **kw):
                calls["plan"] += 1
                if calls["plan"] == 1:
                    raise RuntimeError("cuRobo found no collision-free path: planner busy -- one plan at a time")
                return ([], [])

        r = DummyRobot()
        fn = planner_wait.patient(r.plan_pose, r, retry_s=0.0, sleep=lambda _: None)
        fn()
        self.assertEqual(calls["plan"], 2)
        self.assertEqual(calls["repush"], 1)


if __name__ == "__main__":
    unittest.main()
