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
            t, ok2, how = can.reach(arm, xy, TABLE, q, time.time() + float(cfg.drinking.can.reach.check_s))
            self.assertTrue(ok2, "%s: %s" % (xy, how))
            self.assertLess(time.time() - t0, 5.0)
            _, arm2 = arm_at(q)
            turn, how2 = can.choose_turn(arm2, xy, TABLE)
            self.assertEqual(turn, t, how2)
            g = vessel.G()
            A = pick_checks.setting(g, "arm_shape")
            qs, info = pick_checks.arm_shape(arm2, grasp_poses(can.grip_at(xy, TABLE, turn)), float(g.rise_m), q,
                                             g.ik_seeds_deg, float(A["min_margin_deg"]),
                                             n_random=int(A["seeds"]), spread_deg=float(A["spread_deg"]))
            self.assertIsNotNone(qs, info)

    def test_the_way_in_goes_round_the_forks_stand(self):
        """The fork's stand between the arm's base and the can: the straight-out way in passes over it, so the first way
        in clear of it (and reached) is taken; the stand in the planner's world for the can even with drinking.stand
        off -- the mug's world as the site set it."""
        from rammp_drinking import mug
        from rammp_feeding.config import state_dir
        xy = (0.690, 0.242)
        b = np.degrees(np.arctan2(xy[1], xy[0]))
        c = np.asarray(xy) - 0.20 * np.array([np.cos(np.radians(b)), np.sin(np.radians(b))])   # 0.2 m toward the base
        f = state_dir() / "utensil_state.json"
        f.write_text(json.dumps(dict(holding=False, stand=dict(centre=[float(c[0]), float(c[1]), TABLE + 0.12],
                                                               long_axis=[0.0, 1.0, 0.0], size_m=[0.029, 0.056],
                                                               depth_m=0.046, notch=[-1.0, 0.0, 0.0]))))
        cfg["drinking"]["stand"]["use"] = False
        try:
            self.assertTrue(mug.stand_obstacles())                       # (the can: in the world all the same)
            ok, why = can.clear_of_stand(xy, can.turns_for(xy)[0])
            self.assertFalse(ok, why)
            self.assertIn("fork", why)
            arm, q = self.look(xy)
            t, ok2, how = can.reach(arm, xy, TABLE, q, time.time() + 10.0)
            self.assertTrue(ok2, how)
            self.assertTrue(can.clear_of_stand(xy, t)[0], (t, how))
            self.assertGreaterEqual(abs(t - b), 15.0 - 1e-6)
            with vessel.using("mug"):
                self.assertEqual(mug.stand_obstacles(), [])              # (the mug: the site's drinking.stand.use)
        finally:
            f.unlink()
            cfg["drinking"]["stand"]["use"] = True

    def test_unreachable_can_returns_false_fast(self):
        arm, q = self.look((0.690, 0.242))
        xy = (1.40, 0.0)                                             # (past the arm's reach from every way in)
        t0 = time.time()
        turn, ok, why = can.reach(arm, xy, TABLE, q, time.time() + float(cfg.drinking.can.reach.check_s))
        took = time.time() - t0
        self.assertFalse(ok, why)
        self.assertIsNone(turn)
        self.assertLess(took, 5.0)
        self.assertTrue(why)
        said = ui_text.failure("pickup_failed", "REFUSED, nothing moved: " + why, moved=False)
        self.assertIn("can", said)
        self.assertNotRegex(said, r"\bcup\b|handle")


if __name__ == "__main__":
    unittest.main()
