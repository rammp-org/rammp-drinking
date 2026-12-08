"""The can's reach check before the look (gaze.pickable with drinking.vessel can) on Snorlax's own arm model
(rammp_feeding's fake robot, RAMMP_TEST_SITE=snorlax: arm_flatbot.urdf) and its captured poses (2026-12-07): the two
cans the first robot test refused (drink_cup_31066 at (0.659, 0.075), then (0.690, 0.242)) pass, by the same function
the pick's way in takes (can.reach) and with a shape the pick's own search finds; a can no way in reaches is refused
within 5 s, in the can's words."""

from __future__ import annotations

import json
import os
import time
import unittest
from unittest import mock

os.environ["RAMMP_TEST_VESSEL"] = "can"
os.environ["RAMMP_TEST_SITE"] = "snorlax"
import fixture  # noqa: E402  (the test site: before rammp_drinking is imported)

SNORLAX = {"home": [20.265, -92.143, 160.629, -121.173, -5.193, -56.189, 62.613],        # (Snorlax's state folder,
           "drink_gaze": [47.644, -82.809, 151.385, -78.961, -50.721, -89.933, 71.399],  # 2026-12-08)
           "drink_hold": [59.44, -87.7, -157.43, -45.53, -35.33, -110.91, 71.08],
           "drink_deliver": [113.42, -57.73, -162.34, -90.39, 12.79, -74.89, 75.83]}
for _k, _v in SNORLAX.items():
    (fixture.STATE / (_k + ".json")).write_text(json.dumps(dict(label=_k, joints_deg=_v)))

import numpy as np  # noqa: E402

from rammp_drinking import can, gaze, pick_checks, ui_text, vessel  # noqa: E402
from rammp_drinking.config import captured, cfg  # noqa: E402
from rammp_drinking.handle import grasp_poses  # noqa: E402
from rammp_drinking.mug import Gripper  # noqa: E402
from can_robot import CanRobot, CanScene  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402

TABLE = 0.168                                            # Snorlax's (its kit.yaml)


def arm_at(q):
    sc = CanScene()
    sc.table_z = TABLE
    robot = CanRobot(sc, q)
    return robot, Arm(robot, kin=robot.kin, held=Gripper())


class Reach(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg["workspace"]["table_height_m"] = TABLE
        cfg["workspace"]["table_extent_m"] = {"x": [0.4, 1.0], "y": [-0.6, 0.4]}

    def look(self, xy):
        _, arm = arm_at(captured("drink_gaze"))
        q, how = gaze.joints(arm, [xy[0], xy[1], TABLE + vessel.grip_height()])
        self.assertIsNotNone(q, how)
        return arm, q

    def test_the_two_refused_cans_pass(self):
        for xy in ((0.659, 0.075), (0.690, 0.242)):
            arm, q = self.look(xy)
            t0 = time.time()
            ok = gaze.pickable(arm, xy, q, time.time() + float(cfg.drinking.can.reach.check_s))
            self.assertTrue(ok, "%s: %s" % (xy, ok))
            self.assertLess(time.time() - t0, 5.0)
            _, arm2 = arm_at(q)                              # the pick's way in, from the look: the same turn ...
            turn, how = can.choose_turn(arm2, xy, TABLE)
            t, ok2, _ = can.reach(arm2, xy, TABLE, q)
            self.assertTrue(ok2)
            self.assertEqual(turn, t, how)
            g = vessel.G()                                   # ... where the pick's own shape search finds one
            A = pick_checks.setting(g, "arm_shape")
            qs, info = pick_checks.arm_shape(arm2, grasp_poses(can.grip_at(xy, TABLE, turn)), float(g.rise_m), q,
                                             g.ik_seeds_deg, float(A["min_margin_deg"]), float(g.min_limit_margin_deg),
                                             n_random=int(A["seeds"]), spread_deg=float(A["spread_deg"]))
            self.assertIsNotNone(qs, info)

    def test_the_look_backed_out_from_pre_is_reachable(self):
        # can.centre's look: pre moved back along the way in (look_extra; 86 mm on the tilt30 OAK-D mount -- at least
        # that here), for the two cans of the first test and the second test's can, first seen and measured from pre
        g = vessel.G()
        A = pick_checks.setting(g, "arm_shape")
        for xy in ((0.659, 0.075), (0.690, 0.242), (0.7766, 0.0993), (0.8087, 0.0820)):
            arm, q = self.look(xy)
            _, arm2 = arm_at(q)
            turn, _ = can.choose_turn(arm2, xy, TABLE)
            h = can.grip_at(xy, TABLE, turn)
            P = grasp_poses(h)
            qs, info = pick_checks.arm_shape(arm2, P, float(g.rise_m), q, g.ik_seeds_deg, float(A["min_margin_deg"]),
                                             float(g.min_limit_margin_deg), n_random=int(A["seeds"]),
                                             spread_deg=float(A["spread_deg"]))
            self.assertIsNotNone(qs, "%s: %s" % (xy, info))
            q_pre = arm2.ik(*P["pre"], qs)
            self.assertIsNotNone(q_pre, xy)
            want = can.look_extra(arm2, h)[0]
            e, how = can.look_back(arm2, h, q_pre)
            self.assertGreater(e, 0.04, "%s: %s" % (xy, how))
            self.assertLessEqual(e, want + 1e-9)
            print("  %s turn %+.0f: back %.0f mm of %.0f (%s)" % (xy, turn, 1000 * e, 1000 * want, how))
            with mock.patch.object(can, "look_extra", lambda arm, h: (0.09, "90 mm (the tilt30 mount's ~86)")):
                e, how = can.look_back(arm2, h, q_pre)                 # (Snorlax-like: cut to what reaches)
            self.assertGreater(e, 0.04, "%s: %s" % (xy, how))
            print("  %s turn %+.0f: back %.0f mm of 90 (%s)" % (xy, turn, 1000 * e, how))

    def test_unreachable_can_refused_fast_in_can_words(self):
        xy = (0.55, 0.0)                                     # (Snorlax's model: no way in at 0, +-15, +-30 deg)
        arm, q = self.look(xy)
        cup = dict(instance_id="drink_cup_1", xy=list(xy), how="test", raw_xyz=[xy[0], xy[1], 0.2], shift_m=0.0)
        real = gaze.aim
        gaze.aim = lambda robot, arm: dict(aim=[xy[0], xy[1], TABLE + vessel.grip_height()], cup=cup,
                                           from_captured_m=0.3)
        try:
            t0 = time.time()
            g = gaze.plan(arm.robot, arm)
            took = time.time() - t0
        finally:
            gaze.aim = real
        self.assertIn("refuse", g, g)
        self.assertLess(took, 5.0)
        why = g["refuse"]
        self.assertIn("the tapped can", why)
        self.assertNotIn("handle", why)
        self.assertRegex(why, r"Move the can (about|nearer)")
        said = ui_text.failure("pickup_failed", "REFUSED, nothing moved: " + why, moved=False)
        self.assertIn("can", said)
        self.assertNotRegex(said, r"\bcup\b|handle")

    def test_reach_m_words(self):
        _, arm = arm_at(captured("drink_gaze"))
        words = gaze._move_words(np.array([0.955, 0.154]), gaze.captured_aim(arm)[:2], None)
        self.assertTrue(words.startswith("Move the can"), words)


if __name__ == "__main__":
    unittest.main()
