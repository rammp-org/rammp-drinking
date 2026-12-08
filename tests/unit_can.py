"""The soda can (drinking.vessel can; rammp_drinking/can.py) against the fake robot (tests/can_robot.py): found from its
mask and depth (the axis from the seen front, the grip 75% up from the table), the squeeze (stopped by the can; an
empty can pushed to the 55 mm target with contact in the close's trace; nothing between the pads: a miss, opened and
backed out; no trace: the wrist camera's check), the 55 mm limit never passed, the held check, the put-down (the
fingers OPEN, back out level, then up) -- and the mug's settings untouched with vessel: mug."""

from __future__ import annotations

import os
import unittest

os.environ["RAMMP_TEST_VESSEL"] = "can"
import fixture  # noqa: E402,F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import actions, can, config, ui_text, vessel  # noqa: E402
from rammp_drinking.config import captured, cfg  # noqa: E402
from rammp_drinking.handle import grasp_poses  # noqa: E402
from rammp_drinking.mug import Gripper, Mug  # noqa: E402
from can_robot import CanRobot, CanScene, FakeGripper  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402

CLOSED = float(cfg.drinking.grasp.gripper_closed)


def setup(**grip_kw):
    config.save_session({})
    sc = CanScene()
    cfg["workspace"]["table_height_m"] = sc.table_z                 # (the can's grip height is from the table's: the
    #                                                                 site's own, workspace.table_height_m)
    robot = CanRobot(sc, captured("home"))
    arm = Arm(robot, kin=robot.kin, held=Gripper())
    g = FakeGripper(**grip_kw)
    return sc, robot, arm, g


class Numbers(unittest.TestCase):
    def test_vessel_and_gap_mapping(self):
        self.assertTrue(vessel.is_can())
        self.assertAlmostEqual(can.target(), 0.93 - 0.055 / 0.085, places=6)          # 0.283
        self.assertAlmostEqual(can.position_for(0.066), 0.93 - 0.066 / 0.085, places=6)   # 0.154
        self.assertAlmostEqual(can.gap_at(0.0), 0.085 * 0.93, places=6)                # 79 mm open
        self.assertAlmostEqual(vessel.grip_height(), 0.75 * 0.122, places=6)
        self.assertEqual(float(cfg.drinking.can.grip.force), 0.0)                      # the lowest: ~20 N

    def test_can_model_is_a_cylinder_at_its_place(self):
        M = vessel.M()
        self.assertEqual(float(M.handle_to_axis_m), 0.0)
        self.assertAlmostEqual(float(M.handle_centre_above_bottom_m), 0.0915, places=4)
        h = can.grip_at((0.6, 0.1), 0.15)
        b, up = actions.cup_axis(h)
        self.assertTrue(np.allclose(b, [0.6, 0.1, 0.15]))                               # its base on the table
        P = grasp_poses(h)
        T, R = P["inside_top"]
        self.assertAlmostEqual(T[2], 0.15 + 0.0915, places=4)
        self.assertTrue(np.allclose(T[:2], [0.6 - 0.025, 0.1], atol=1e-6))              # 25 mm toward the arm
        self.assertAlmostEqual(float(R[:, 2] @ np.array([1.0, 0.0, 0.0])), 1.0, places=6)   # level, along +x
        self.assertTrue(np.allclose(P["pre"][0], T - [0.12, 0.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(P["lifted"][0], T + [0.0, 0.0, 0.15], atol=1e-6))
        tip = np.asarray(M.tip_in_tool_m, float)                                       # the top's centre, in the tool
        self.assertTrue(np.allclose(T + R @ tip, [0.6, 0.1, 0.15 + 0.122], atol=1e-6))
        sp = np.asarray(Mug(h, 0.15)._spheres, float)                                  # the carried cylinder's spheres
        self.assertTrue(np.all(sp[:, 3] > 0.033))

    def test_axis_from_front(self):
        rng = np.random.default_rng(3)
        c, r = np.array([0.7, 0.2]), 0.033
        cam = np.array([0.3, 0.1])
        look = np.arctan2(*(cam - c)[::-1])
        a = look + rng.uniform(-1.0, 1.0, 300)                                         # the front's +-57 deg
        pts = c + r * np.stack([np.cos(a), np.sin(a)], 1) + rng.normal(0.0, 0.0015, (300, 2))
        xy, how = can.axis_from_front(pts, cam, r, 0.015)
        self.assertLess(np.linalg.norm(xy - c), 0.003, how)

    def test_contact_in_trace(self):
        g = cfg.drinking.can.grip.contact
        free = [(0.05 * k, 0.03 * k, 0.05) for k in range(6)]                          # 0 .. 0.15 free
        slow = [(0.3 + 0.05 * k, 0.155 + 0.004 * k, 0.05) for k in range(30)]          # then a tenth of the speed
        self.assertTrue(can.contact(free + slow, 0.154, 0.263, g)["seen"])
        run = [(0.05 * k, 0.03 * k, 0.05) for k in range(10)]                          # free to the target
        self.assertFalse(can.contact(run, 0.154, 0.263, g)["seen"])
        self.assertIsNone(can.contact(run[:2], 0.154, 0.263, g)["seen"])               # too short: no evidence
        bump = free + [(0.3 + 0.05 * k, 0.156 + 0.03 * k, 0.4) for k in range(4)]      # full speed, current up
        self.assertTrue(can.contact(bump, 0.154, 0.263, g)["seen"])


class Pick(unittest.TestCase):
    def _no_finger_close_past_target(self, g):
        tgt = can.target()
        opened = False
        for p, _, _ in g.grips:                                      # between the open at pre and the let-go: never
            if p == 0.0:                                             # past the target (the 55 mm gap)
                opened = not opened if opened else True
            elif opened and p > tgt + 1e-9 and p != CLOSED:
                self.fail("commanded %.3f past the target %.3f" % (p, tgt))
        self.assertTrue(all(p <= tgt + 1e-9 for p, _, _ in g.grips if p not in (CLOSED, 0.0)), g.grips)

    def test_full_can_found_held_and_put_down(self):
        sc, robot, arm, g = setup(stop_at=0.17)
        out = actions.pick_up(robot, arm, g)
        s = config.session()
        h = actions._held(s)[0]
        self.assertTrue(s["holding"])
        self.assertLess(np.linalg.norm(h.p[:2] - np.asarray(sc.can_xy)), 0.004, h.p)
        self.assertAlmostEqual(h.p[2], sc.table_z + 0.75 * 0.122, places=3)
        self.assertAlmostEqual(s["held_at"], 0.17, places=3)
        self.assertFalse(s["held_at_limit"])
        self.assertEqual([p for p, _, _ in g.grips], [CLOSED, 0.0, can.target()])   # closed travel; open at pre; squeeze
        self.assertEqual(g.grips[-1][2], 0.0)                                       # the force: the lowest
        self._no_finger_close_past_target(g)
        self.assertTrue(out["holding"])
        actions.check_held(g.position, "a re-check", s)                             # held where they stopped: passes
        n0 = len(robot.tool_path)
        P = grasp_poses(h)
        r = actions.put_down(robot, arm, g)
        self.assertTrue(r["put_down"])
        self.assertEqual([p for p, _, _ in g.grips][-2:], [0.0, CLOSED])            # OPENED to let go, closed for home
        self.assertEqual(config.session(), {})
        path = np.asarray(robot.tool_path[n0:], float)
        k_in = int(np.argmin(np.linalg.norm(path - P["inside_top"][0], axis=1)))
        k_pre = k_in + int(np.argmin(np.linalg.norm(path[k_in:] - P["pre"][0], axis=1)))
        self.assertLess(np.linalg.norm(path[k_in] - P["inside_top"][0]), 0.006)    # down to where it was picked
        self.assertLess(np.linalg.norm(path[k_pre] - P["pre"][0]), 0.006)          # then out to in front of it ...
        self.assertLess(np.abs(path[k_in:k_pre + 1, 2] - P["pre"][0][2]).max(), 0.003)   # ... level, before rising

    def test_whole_drink_with_a_can(self):
        from fake_robot import FakeFace
        from rammp_feeding.geometry import max_step
        sc, robot, arm, g = setup(stop_at=0.17)
        actions.pick_up(robot, arm, g)
        rc = actions.give_sip(robot, arm, FakeFace(robot), fingers=g.position)
        self.assertEqual(rc, 0)
        stop = float(cfg.delivery.stop_m)                            # the can's top, upright, stop_m short of the mouth
        self.assertLess(abs(min(robot.mouth_dist) - stop), 0.01, min(robot.mouth_dist))
        actions.put_down(robot, arm, g)
        self.assertEqual(config.session(), {})
        self.assertLess(max_step(arm.q(), captured("home")), 1.0)

    def test_empty_can_yields_to_the_target_with_contact(self):
        sc, robot, arm, g = setup(stop_at=None)
        actions.pick_up(robot, arm, g, stop_after="hold")
        s = config.session()
        self.assertTrue(s["holding"])
        self.assertTrue(s["held_at_limit"])
        self.assertAlmostEqual(s["held_at"], can.target(), places=3)
        self._no_finger_close_past_target(g)
        actions.check_held(g.position, "a re-check", s)                             # at the limit, where it stopped

    def test_nothing_between_the_pads_is_a_miss_backed_out(self):
        sc, robot, arm, g = setup(can=False)
        with self.assertRaises(MoveError) as e:
            actions.pick_up(robot, arm, g)
        self.assertIn("missed the can", str(e.exception))
        self.assertIn("no contact", str(e.exception))
        self.assertEqual([p for p, _, _ in g.grips][-3:], [can.target(), 0.0, CLOSED])   # squeeze, open, close
        self.assertFalse(config.session().get("holding"))
        h = actions._held(config.session())[0]
        P = grasp_poses(h)
        T, _ = arm.tool()
        self.assertLess(np.linalg.norm(T - (P["pre"][0] + [0.0, 0.0, float(vessel.G().rise_m)])), 0.006)
        said = ui_text.pick_retry("pickup_failed", str(e.exception))
        self.assertIn("I missed the can", said)
        self.assertNotIn("handle", said)
        self._no_finger_close_past_target(g)

    def test_no_trace_at_the_limit_the_camera_decides(self):
        sc, robot, arm, g = setup(stop_at=None, trace=False)
        actions.pick_up(robot, arm, g, stop_after="in")
        held = actions.pick_up(robot, arm, g, start_at="hold", stop_after="hold")
        self.assertTrue(held["holding"])                                            # the can seen between the fingers
        config.save_session(dict(config.session(), holding=False))
        sc2, robot2, arm2, g2 = setup(stop_at=None, trace=False, can=False)
        actions.pick_up(robot2, arm2, g2, stop_after="in")
        sc2.can_here = False                                                        # gone: nothing seen there
        with self.assertRaises(MoveError) as e:
            actions.pick_up(robot2, arm2, g2, start_at="hold", stop_after="hold")
        self.assertIn("missed the can", str(e.exception))
        self.assertIn("wrist camera", str(e.exception))

    def test_slip_after_the_hold_is_caught(self):
        sc, robot, arm, g = setup(stop_at=0.17)
        actions.pick_up(robot, arm, g, stop_after="hold")
        s = config.session()
        g.pos = can.target()                                                        # slipped out: on to the target
        with self.assertRaises(actions.CupLost):
            actions.check_held(g.position, "the end of the lift", s)


class MugUnchanged(unittest.TestCase):
    def test_mug_settings_as_before(self):
        cfg["drinking"]["vessel"] = "mug"
        try:
            self.assertFalse(vessel.is_can())
            self.assertIs(type(vessel.G()), type(config.D().grasp))
            self.assertEqual(dict(vessel.G()), dict(config.D().grasp))
            self.assertEqual(dict(vessel.M()), dict(config.D().mug))
            self.assertEqual(vessel.release_position(), CLOSED)
            self.assertEqual(vessel.face_m(), 0.0)
            self.assertIn("cup handle", ui_text.pick_retry("pickup_failed", "missed the handle: x"))
        finally:
            cfg["drinking"]["vessel"] = "can"


if __name__ == "__main__":
    unittest.main()
