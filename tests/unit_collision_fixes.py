"""Unit tests for drinking collision injection fixes:
- stand_obstacles goal-aware arm link sphere clearance (Snorlax 2026-12-07 15:34 drink_deliver replay)
- stand_obstacles vertical `up` growth trimming when tool/sphere is directly above stand
- Mug.push_world(robot, goal=goal) and stepped grow_scale
- actions.carry stepped fallback (1.0 -> 0.5 -> 0.0) restoring grow/grow_scale in finally
- actions.user_boxes_from_last_mouth keeping user boxes and raising MoveError when they overlap drink_deliver
- stand_obstacles diagonal-above-top sphere trimming (trims u then a so sphere stays clear)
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

from rammp_drinking import actions, config, mug, planner_wait  # noqa: E402
from rammp_drinking.config import captured, cfg  # noqa: E402
from rammp_drinking.handle import Handle  # noqa: E402
from rammp_drinking.mug import Mug, stand_obstacles, world  # noqa: E402
from cup_robot import CupRobot, CupScene  # noqa: E402
from planner_world import from_file, rotation  # noqa: E402
from rammp_feeding import config as feeding_config, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError, PlanError  # noqa: E402
from rammp_feeding.config import state_dir  # noqa: E402
from rammp_feeding.geometry import sphere_box_clearance  # noqa: E402


class DrinkingCollisionFixesTests(unittest.TestCase):
    def setUp(self):
        config.save_session({})
        scene.measured_mouth(None)

    def tearDown(self):
        scene.measured_mouth(None)
        (state_dir() / "utensil_state.json").unlink(missing_ok=True)
        (state_dir() / "last_mouth.json").unlink(missing_ok=True)

    def test_snorlax_1534_wrist_spheres_kept_clear_of_grown_stand(self):
        """Snorlax 2026-12-07 15:34 replay: passing arm wrist spheres at drink_deliver trims fork_standing's
        growth just enough so every cuRobo wrist sphere (including 0.02 m world padding) clears the box."""
        f = state_dir() / "utensil_state.json"
        snorlax = {"drinking.mug.radius_m": 0.0445, "drinking.mug.height_m": 0.226,
                   "drinking.mug.handle_centre_above_bottom_m": 0.15,
                   "drinking.mug.handle_to_axis_m": [0.0, -0.0853, 0.0],
                   "drinking.stand.fork_above_rim_m": 0.2, "drinking.stand.fork_radius_m": 0.012,
                   "drinking.stand.padding_m": 0.0}
        old = {k: cfg.get(k, None) for k in snorlax}
        h = Handle(np.array([0.5077, 0.4648, 0.2657]),
                   np.array([[0.0, 0.024499, -0.9997], [0.0, 0.9997, 0.024499], [1.0, 0.0, 0.0]]))
        hold = np.array([0.18, 0.35, 0.65])
        wrist = np.array([[0.283, 0.2452, 0.6222, 0.065], [0.3553, 0.22, 0.659, 0.065],
                          [0.3732, 0.2137, 0.6679, 0.06], [0.3131, 0.1536, 0.6679, 0.06],
                          [0.2666, 0.1069, 0.6677, 0.05], [0.2948, 0.0716, 0.6677, 0.041]])
        try:
            for k, v in snorlax.items():
                feeding_config._set(cfg, k, v)
            f.write_text(json.dumps(dict(holding=False, stand=dict(
                centre=[0.572, 0.150, 0.2908], long_axis=[0.00064, 1.0, 0.0],
                size_m=[0.0311, 0.0578], depth_m=0.046))))
            m = Mug(h, 0.168)
            pad = 0.02
            clear_sp = [(w[:3], float(w[3])) for w in wrist]
            w = world(0.168, None, m.hang_m(), m.reach(), [h.p, hold], clear_spheres=clear_sp)
            boxes = {k: v for k, v in from_file(w).items() if k.startswith("fork")}
            c = np.array([v[1][:3] for v in boxes.values()])
            r = np.array([rotation(v[1]) for v in boxes.values()])
            half = np.array([np.asarray(v[0]) / 2 for v in boxes.values()])   # from_file already adds cuRobo's 20 mm pad
            clr = float(sphere_box_clearance(wrist[None, :, :3], wrist[:, 3], c, r, half).min())
            self.assertGreaterEqual(clr, 0.003)  # cleared by ~5 mm margin instead of -30+ mm collision!
        finally:
            for k, v in old.items():
                feeding_config._set(cfg, k, v)

    def test_stand_obstacles_trims_vertical_up_growth_for_overhead_sphere(self):
        f = state_dir() / "utensil_state.json"
        f.write_text(json.dumps(dict(holding=False, stand=dict(
            centre=[0.6, 0.0, 0.27], long_axis=[0.0, 1.0, 0.0], size_m=[0.031, 0.058], depth_m=0.046))))
        plain = {o["name"]: o for o in stand_obstacles()}
        z_top = plain["fork_standing"]["position"][2] + plain["fork_standing"]["dims"][2] / 2.0
        # Sphere directly above fork_standing, 0.10 m above its top (radius 0.06 m -> bottom at z_top + 0.04 m)
        above = (np.array([0.6, 0.0, z_top + 0.10]), 0.06)
        grown = {o["name"]: o for o in stand_obstacles((0.15, 0.20, 0.05), clear_spheres=[above])}
        col = grown["fork_standing"]
        new_top = col["position"][2] + col["dims"][2] / 2.0
        self.assertLessEqual(new_top, z_top + 0.04 - 0.004)  # trimmed below sphere bottom

    def test_stand_obstacles_trims_diagonal_above_top_edge_sphere(self):
        """A sphere diagonally above the padded top edge (z > z_top + wpad, gap < rad) must trim u first,
        then recompute dz_top and trim a so the sphere stays clear of the grown padded box."""
        from rammp_feeding.geometry import rpy_matrix
        f = state_dir() / "utensil_state.json"
        f.write_text(json.dumps(dict(holding=False, stand=dict(
            centre=[0.6, 0.0, 0.27], long_axis=[0.0, 1.0, 0.0], size_m=[0.031, 0.058], depth_m=0.046))))
        plain = {o["name"]: o for o in stand_obstacles()}
        col0 = plain["fork_standing"]
        wpad = float(cfg.get("planner.world_padding_m", 0.02) or 0.0)
        z_top_p = float(col0["position"][2]) + float(col0["dims"][2]) / 2.0 + wpad
        half_x_p = float(col0["dims"][0]) / 2.0 + wpad
        # Place sphere diagonally above the padded +X top edge: 50 mm above z_top_p, 50 mm past half_x_p.
        # Distance to ungrown padded box = hypot(50, 50) = 70.7 mm > rad (65 mm), so it is outside ungrown box,
        # but with old code (which checked pt[2] - rad > z_top_p), u was never trimmed and sphere penetrated by 15 mm!
        pt = np.array([float(col0["position"][0]) + half_x_p + 0.050, float(col0["position"][1]), z_top_p + 0.050])
        r = 0.060
        grown = {o["name"]: o for o in stand_obstacles((0.15, 0.20, 0.05), clear_spheres=[(pt, r)])}
        col = grown["fork_standing"]
        c = np.array([col["position"]], float)
        R = np.array([rpy_matrix(*np.radians(col.get("rpy_deg", [0.0, 0.0, 0.0])))])
        half = np.array([np.asarray(col["dims"], float) / 2.0 + wpad])
        clr = float(sphere_box_clearance(pt[None, None], np.array([r]), c, R, half).min())
        self.assertGreaterEqual(clr, 0.004)

    def test_carry_steps_down_grow_scale_half_before_zero(self):
        sc = CupScene()
        robot = CupRobot(sc, captured("drink_hold"))
        h = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        m = Mug(h, sc.table_z, kin=robot.kin)
        m.grow = True
        arm = Arm(robot, kin=robot.kin, held=m)
        seen_scales = []

        def fake_travel(goal, label, **kw):
            seen_scales.append((m.grow, m.grow_scale, m.clear_arm))
            if not m.clear_arm or m.grow_scale > 0.6:
                raise PlanError("to drink_deliver: IK_FAIL")
            return [captured("drink_hold")]

        with mock.patch.object(arm, "travel", fake_travel):
            actions.carry(arm, captured("drink_deliver"), "to drink_deliver")
        self.assertEqual(seen_scales, [(True, 1.0, False), (True, 1.0, True), (True, 0.5, True)])
        self.assertTrue(m.grow)
        self.assertEqual(m.grow_scale, 1.0)
        self.assertFalse(m.clear_arm)

    def test_carry_falls_back_to_zero_and_restores_state(self):
        sc = CupScene()
        robot = CupRobot(sc, captured("drink_hold"))
        h = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        m = Mug(h, sc.table_z, kin=robot.kin)
        m.grow = True
        arm = Arm(robot, kin=robot.kin, held=m)
        seen_scales = []

        def fake_travel(goal, label, **kw):
            seen_scales.append((m.grow, m.grow_scale, m.clear_arm))
            if m.grow:
                raise PlanError("to drink_deliver: IK_FAIL")
            return [captured("drink_hold")]

        with mock.patch.object(arm, "travel", fake_travel):
            actions.carry(arm, captured("drink_deliver"), "to drink_deliver")
        self.assertEqual(seen_scales, [(True, 1.0, False), (True, 1.0, True), (True, 0.5, True), (False, 0.0, False)])
        self.assertTrue(m.grow)
        self.assertEqual(m.grow_scale, 1.0)
        self.assertFalse(m.clear_arm)

    def test_last_mouth_overlapping_drink_deliver_keeps_boxes_and_raises_move_error(self):
        sc = CupScene()
        robot = CupRobot(sc, captured("drink_hold"))
        h = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        arm = Arm(robot, kin=robot.kin, held=Mug(h, sc.table_z, kin=robot.kin))
        # Put mouth right at drink_deliver's tool position -> user boxes overlap drink_deliver!
        Te, _ = arm.tool(captured("drink_deliver"))
        p = state_dir() / "last_mouth.json"
        p.write_text(json.dumps(dict(mouth=[float(v) for v in Te], t=time.time() - 60.0)))
        with self.assertRaises(MoveError) as cm:
            actions.user_boxes_from_last_mouth(arm)
        self.assertIn("overlaps drink_deliver", str(cm.exception))
        self.assertNotIn("delete", str(cm.exception))        # (deleting it plans the next swing with no user boxes)
        self.assertIn("look for the mouth again", str(cm.exception))
        # Safety invariant: user boxes are KEPT in scene, never silently dropped.
        self.assertIsNotNone(scene.user_mouth())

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
