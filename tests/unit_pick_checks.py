"""The pick's checks proven by hand on Snorlax (2026-12-07), offline: the arm's shape for the whole way in and up
(grasp.arm_shape), the fingers lined up across the handle's window by colour (grasp.centre_check: a synthetic frame,
and tests/cup_robot.py's posts), the guard on the way in (grasp.insert_guard_n) and where the opened fingers stopped
(grasp.seat). (python3 tests/unit_pick_checks.py)"""

from __future__ import annotations

import unittest
from contextlib import contextmanager

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import actions, config, pick_checks, ui_text  # noqa: E402
from rammp_drinking.config import captured, cfg  # noqa: E402
from rammp_drinking.handle import Handle, grasp_poses, nominal  # noqa: E402
from rammp_drinking.mug import Gripper  # noqa: E402
from cup_robot import CupRobot, CupScene  # noqa: E402
from rammp_feeding import config as feeding_config, force  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402
from rammp_feeding.camera import Intrinsics  # noqa: E402
from rammp_feeding.geometry import max_step  # noqa: E402

feeding_config._set(cfg, "force.touch.blank_s", 0.0)   # (the fake arm runs ~10x real time: as tests/unit_force.py)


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


def gripper(opened_at: float):
    """The fingers: opened in the handle they stop at opened_at; closed, 1.0."""
    def grip(position, speed=None, force=None):
        grip.calls.append(position)
        return opened_at if position == float(cfg.drinking.grasp.gripper_open) else 1.0
    grip.calls = []
    return grip


def fresh(**scene):
    config.save_session({})
    sc = CupScene(**scene)
    robot = CupRobot(sc, captured("home"))
    fresh.robot = robot                                      # (the last one: where the arm ended after a refusal)
    return sc, robot, Arm(robot, kin=robot.kin, held=Gripper())


def tool(robot) -> np.ndarray:
    return robot.kin.fk(robot.joints())[0]


class Defaults(unittest.TestCase):
    def test_the_robot_proven_values(self):
        G = cfg.drinking.grasp
        self.assertEqual((G.arm_shape.use, G.arm_shape.min_margin_deg), (True, 28.0))
        self.assertEqual((G.centre_check.use, G.centre_check.tol_m, G.centre_check.max_corrections), (True, 0.002, 2))
        self.assertEqual(G.insert_guard_n, 2.5)
        self.assertEqual((G.seat.use, G.seat.stop_min, G.seat.stop_max, G.seat.max_up_n), (True, 0.49, 0.545, 2.0))
        import yaml
        own = yaml.safe_load(config.DEFAULTS.read_text())["drinking"]["grasp"]["centre_check"]
        self.assertEqual(own["camera_offset_m"], 0.006)              # (the test site sets 0: its camera is exact)


class Seat(unittest.TestCase):
    S = cfg.drinking.grasp.seat

    def kind(self, at, push=None):
        return pick_checks.seat_verdict(at, push, self.S)[:2]

    def test_snorlaxs_readings(self):
        for at in (0.49, 0.50, 0.53, 0.5284, 0.545):
            self.assertEqual(self.kind(at, -0.3), (True, "seated"), at)
        for at in (0.81, 0.82, 0.83, 0.79):
            self.assertEqual(self.kind(at), (False, "too_deep"), at)
        for at in (0.74, 0.75, 0.78, 0.72):
            self.assertEqual(self.kind(at), (False, "too_shallow"), at)
        for at in (0.58, 0.64, 0.70, 0.55):
            self.assertEqual(self.kind(at), (False, "flank"), at)
        for at in (0.0, 0.3, 0.48):
            self.assertEqual(self.kind(at), (False, "missed"), at)

    def test_pushing_up_on_the_handle_is_not_seated(self):
        self.assertEqual(self.kind(0.53, 2.4), (False, "pushing"))
        self.assertEqual(self.kind(0.53, 1.9), (True, "seated"))
        self.assertEqual(self.kind(0.53, None), (True, "seated"))      # (no force read: the stop alone)

    def test_no_position_served_is_not_judged(self):
        self.assertEqual(self.kind(None), (True, "unchecked"))

    def test_each_kind_has_its_own_words_on_the_ui(self):
        seen = set()
        for kind, words in pick_checks.SEAT_WORDS.items():
            raw = "not seated in the handle (%s): the fingers stopped at 0.8 (%s) -- closed again and backed out" % (
                kind.replace("_", " "), words)
            text = ui_text.failure("pickup_failed", raw)
            self.assertNotIn("0.8", text)
            self.assertNotIn("seated is", text)
            seen.add(text)
        self.assertEqual(len(seen), 4)


class CentreFrame(unittest.TestCase):
    """pick_checks.centre_error on a frame drawn here: a camera looking straight at the handle's face from in front,
    the posts painted where the window's middle is off the fingers' line by a known amount."""
    I = Intrinsics(430.0, 430.0, 424.0, 240.0, 848, 480)

    def frame(self, off_y_m: float, posts=True, colour=(30, 60, 200)):
        h = nominal()                                        # (its face toward the arm: z out of it = base -x)
        h = Handle(np.array([0.6, 0.1, 0.25]), h.R)
        T = h.p + h.R[:, 2] * 0.145                          # the tool at pre, its z into the face
        R = grasp_poses(h)["pre"][1]
        o = T + R @ np.array([0.0, 0.06, -0.10])            # the camera above-behind the fingers, looking along them
        Rc = R
        mid = h.p + off_y_m * h.R[:, 1]                     # the window's real middle
        rgb = np.full((self.I.height, self.I.width, 3), 120, np.uint8)
        if posts:
            vv, uu = np.mgrid[0:self.I.height, 0:self.I.width]
            d = np.stack([(uu - self.I.cx) / self.I.fx, (vv - self.I.cy) / self.I.fy, np.ones_like(uu, float)], -1) @ Rc.T
            t = ((h.p - o) @ h.R[:, 2]) / (d @ h.R[:, 2])
            p = o + t[..., None] * d - mid
            a, b = p @ h.R[:, 0], np.abs(p @ h.R[:, 1])
            rgb[(np.abs(a) < 0.05) & (b > 0.032) & (b < 0.045)] = colour
        return pick_checks.centre_error(rgb, o, Rc, self.I, h, T, R)

    def test_centred(self):
        err, info = self.frame(0.0)
        self.assertAlmostEqual(err, 0.0, delta=0.0003)
        self.assertAlmostEqual(info["window_mm"], 64.0, delta=1.5)

    def test_the_window_toward_plus_y_reads_as_the_fingers_toward_minus_y(self):
        for off in (0.003, -0.004, 0.0067):
            err, _ = self.frame(off)
            self.assertAlmostEqual(err, off, delta=0.0003, msg=off)

    def test_no_posts_no_answer(self):
        err, info = self.frame(0.0, posts=False)
        self.assertIsNone(err)
        self.assertIn("not the handle's two posts", info["why"])
        self.assertIsNone(self.frame(0.0, colour=(200, 60, 30))[0])  # (red is not the handle's blue)


class CentreOnTheArm(unittest.TestCase):
    """drinking.grasp.centre_check in pick_up on tests/cup_robot.py (its wrist camera rendered, the posts painted)."""

    def pick(self, **scene):
        sc, robot, arm = fresh(**scene)
        actions.pick_up(robot, arm, gripper(0.5), stop_after="pre")
        return sc, robot, arm

    def test_lined_up_where_the_window_is(self):
        sc, robot, arm = self.pick(posts_shift_m=0.004)
        s = config.session()
        h, h0 = Handle.from_json(s["handle"]), Handle.from_json(s["found_handle"])
        self.assertAlmostEqual(float((h.p - h0.p) @ h0.R[:, 1]), 0.004, delta=0.0007)
        self.assertLess(np.linalg.norm(tool(robot) - grasp_poses(h)["pre"][0]), 0.002)
        actions.pick_up(robot, arm, gripper(0.5), start_at="in", stop_after="hold")
        self.assertTrue(config.session()["holding"])

    def test_centred_nothing_moves_across(self):
        sc, robot, arm = self.pick()
        self.assertNotIn("found_handle", config.session())

    def test_no_posts_seen_refused_up_out_of_the_way(self):
        with self.assertRaisesRegex(MoveError, "not lined up with the handle's window: the camera could not see"):
            self.pick(posts=False)
        h = Handle.from_json(config.session()["handle"])
        self.assertGreater(tool(fresh.robot)[2], grasp_poses(h)["pre"][0][2] + 0.09)
        self.assertFalse(config.session()["holding"])

    def test_still_off_after_the_corrections_refused(self):
        with setting({"drinking.grasp.centre_check.max_corrections": 0}):
            with self.assertRaisesRegex(MoveError, "still -?4.\\d mm off after 0 correction"):
                self.pick(posts_shift_m=-0.004)

    def test_a_correction_that_does_not_help_is_refused(self):
        real, seen = pick_checks.centre_error, iter([0.004, -0.005])   # (the fingers moved, the error grew)
        pick_checks.centre_error = lambda *a, **k: (next(seen), {})
        try:
            with self.assertRaisesRegex(MoveError, "4.0 mm off, then -5.0 mm after the correction: not getting closer"):
                self.pick()
        finally:
            pick_checks.centre_error = real

    def test_off_the_handle_is_as_before(self):
        with setting({"drinking.grasp.centre_check.use": False}):
            self.pick(posts=False, posts_shift_m=0.004)
        self.assertNotIn("found_handle", config.session())


class InsertGuard(unittest.TestCase):
    def ready(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.5), stop_after="pre")
        h = Handle.from_json(config.session()["handle"])
        return robot, arm, h

    def test_the_guards_limits_are_the_setting(self):
        robot, arm, h = self.ready()
        made = []
        real = force.ForceGuard

        def spy(*a, **kw):
            g = real(*a, **kw)
            made.append(g)
            return g
        force.ForceGuard = spy
        try:
            with setting({"drinking.grasp.insert_guard_n": 3.25}):
                actions.pick_up(robot, arm, gripper(0.5), start_at="in", stop_after="in")
        finally:
            force.ForceGuard = real
        self.assertEqual([(g.label, g.along_n, g.across_n) for g in made], [("into the handle", 3.25, 3.25)])
        ib = grasp_poses(h)["inside_bottom"][0]
        self.assertGreater(float(made[0].axis @ (ib - grasp_poses(h)["pre"][0])), 0.12)
        self.assertLess(np.linalg.norm(tool(robot) - ib), 0.002)

    def test_noise_under_the_limit_goes_in(self):
        robot, arm, h = self.ready()
        pre = grasp_poses(h)["pre"][0]                       # (Snorlax at 0.010 m/s: +-1 N swings, 1.8 N peaks)
        robot.wrench_fn = lambda r: np.r_[0.4 * np.sin(300 * np.linalg.norm(tool(r) - pre)),
                                          1.8 * np.sin(200 * np.linalg.norm(tool(r) - pre)), 0, 0, 0, 0]
        actions.pick_up(robot, arm, gripper(0.5), start_at="in", stop_after="in")
        self.assertLess(np.linalg.norm(tool(robot) - grasp_poses(h)["inside_bottom"][0]), 0.002)
        self.assertGreater(robot.ee_reads, 10)

    def test_a_post_met_on_the_way_in_stops_backs_out_and_up(self):
        robot, arm, h = self.ready()
        pre = grasp_poses(h)["pre"][0]
        into = (grasp_poses(h)["inside_bottom"][0] - pre) / np.linalg.norm(grasp_poses(h)["inside_bottom"][0] - pre)
        robot.wrench_fn = lambda r: np.r_[0, 3.0, 0, 0, 0, 0] if (tool(r) - pre) @ into > 0.06 else np.zeros(6)
        grip = gripper(0.5)
        with self.assertRaisesRegex(MoveError, "met the handle on the way in: 3.0 N across the way in 6\\d mm in"):
            actions.pick_up(robot, arm, grip, start_at="in", stop_after="hold")
        self.assertEqual(grip.calls, [])                             # (never opened)
        self.assertGreater(tool(robot)[2], pre[2] + 0.09)            # (out, then up rise_m)
        self.assertFalse(config.session().get("holding"))
        self.assertIn("bumped", ui_text.failure("pickup_failed", "the fingers met the handle on the way in: 3.0 N"))

    def test_null_is_no_guard(self):
        robot, arm, h = self.ready()
        n = robot.ee_reads
        with setting({"drinking.grasp.insert_guard_n": None}):
            actions.pick_up(robot, arm, gripper(0.5), start_at="in", stop_after="in")
        self.assertEqual(robot.ee_reads, n)


class SeatOnTheArm(unittest.TestCase):
    def test_too_deep_closes_backs_out_and_never_lifts(self):
        sc, robot, arm = fresh()
        grip = gripper(0.82)
        with self.assertRaisesRegex(MoveError, "not seated in the handle \\(too deep\\): the fingers stopped at 0.82"):
            actions.pick_up(robot, arm, grip, stop_after="lift")
        G = cfg.drinking.grasp
        self.assertEqual(grip.calls, [float(G.gripper_closed), float(G.gripper_open), float(G.gripper_closed)])
        h = Handle.from_json(config.session()["handle"])
        self.assertGreater(tool(robot)[2], grasp_poses(h)["pre"][0][2] + 0.09)
        self.assertFalse(config.session().get("holding"))
        self.assertNotIn("lifted_joints", config.session())

    def test_seated_holds(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="hold")
        self.assertTrue(config.session()["holding"])
        self.assertEqual(config.session()["held_at"], 0.53)
        self.assertIn("push_n", config.session())                    # (the push read for the seat)

    def test_pushing_up_is_refused(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="top")
        grip = gripper(0.53)
        opened = [float(cfg.drinking.grasp.gripper_open)]
        robot.wrench_fn = lambda r: np.r_[0, 0, 2.6 if grip.calls[-1:] == opened else 0.0, 0, 0, 0]
        with self.assertRaisesRegex(MoveError, "not seated in the handle \\(pushing\\).* 2.6 N up"):
            actions.pick_up(robot, arm, grip, start_at="hold", stop_after="hold")

    def test_off_is_as_before(self):
        sc, robot, arm = fresh()
        with setting({"drinking.grasp.seat.use": False}):
            actions.pick_up(robot, arm, gripper(0.82), stop_after="hold")
        self.assertTrue(config.session()["holding"])


class ArmShape(unittest.TestCase):
    def test_roomier_all_the_way_than_the_old_choice(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.5), stop_after="find")
        h = Handle.from_json(config.session()["handle"])
        P, G = grasp_poses(h), cfg.drinking.grasp
        q0 = list(robot.joints())
        above = (P["pre"][0] + np.array([0.0, 0.0, float(G.rise_m)]), P["pre"][1])
        sols = [q for q in (arm.ik(*above, sd) for sd in [q0, *G.ik_seeds_deg]) if q is not None]
        old = min([q for q in sols if arm.margin(q) >= 8.0], key=lambda q: max_step(q0, q))
        q, info = pick_checks.arm_shape(arm, P, float(G.rise_m), q0, G.ik_seeds_deg, 28.0, 8.0)
        self.assertIsNotNone(q)
        self.assertGreaterEqual(info["margin"], pick_checks.chain_margin(arm, old, P, float(G.rise_m)))
        self.assertAlmostEqual(info["margin"], pick_checks.chain_margin(arm, q, P, float(G.rise_m)))

    def test_the_first_roomy_chain_nearest_the_arm(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.5), stop_after="find")
        P, G = grasp_poses(Handle.from_json(config.session()["handle"])), cfg.drinking.grasp
        q0 = list(robot.joints())
        q, info = pick_checks.arm_shape(arm, P, float(G.rise_m), q0, G.ik_seeds_deg, 10.0, 8.0)
        self.assertTrue(info["roomy"])
        self.assertGreaterEqual(info["margin"], 10.0)

    def test_in_the_pick_and_refused_with_no_room(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.5), stop_after="above")
        with setting({"drinking.grasp.min_limit_margin_deg": 80.0, "drinking.grasp.arm_shape.min_margin_deg": 90.0}):
            sc, robot, arm = fresh()
            with self.assertRaisesRegex(MoveError, "out of the arm's reach: no arm shape keeps 80 deg"):
                actions.pick_up(robot, arm, gripper(0.5), stop_after="above")


class Stages(unittest.TestCase):
    def test_start_at_and_stop_after_round_the_checks(self):
        sc, robot, arm = fresh(posts_shift_m=0.003)
        for a, b in (("gaze", "find"), ("above", "above"), ("pre", "pre"), ("in", "top"), ("hold", "hold"),
                     ("lift", "lift")):
            out = actions.pick_up(robot, arm, gripper(0.53), start_at=a, stop_after=b)
            self.assertEqual(out["step_end"], b)
        self.assertTrue(config.session()["holding"])


if __name__ == "__main__":
    unittest.main()
