"""The pick's checks proven by hand on Snorlax (2026-12-07), offline: the arm's shape for the whole way in and up
(grasp.arm_shape), the fingers lined up across the handle's window by colour (grasp.centre_check: a synthetic frame,
and tests/cup_robot.py's posts), the guard on the way in (grasp.insert_guard_n) and where the opened fingers stopped
(grasp.seat). (python3 tests/unit_pick_checks.py)"""

from __future__ import annotations

import types
import unittest
from contextlib import contextmanager

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)
import numpy as np
import yaml  # noqa: E402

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


def openings(*stops):
    """The fingers: each opening in the handle stops at the next of stops (the last repeated); closed, 1.0."""
    seq = list(stops)

    def grip(position, speed=None, force=None):
        grip.calls.append(position)
        if position != float(cfg.drinking.grasp.gripper_open):
            return 1.0
        return seq.pop(0) if len(seq) > 1 else seq[0]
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
        self.assertEqual((G.centre_check.use, G.centre_check.tol_m, G.centre_check.max_corrections), (False, 0.002, 2))
        self.assertEqual(G.insert_guard_n, 2.5)
        self.assertEqual((G.seat.use, G.seat.stop_min, G.seat.stop_max, G.seat.max_up_n), (True, 0.49, 0.545, None))
        import yaml
        own = yaml.safe_load(config.DEFAULTS.read_text())["drinking"]["grasp"]["centre_check"]
        self.assertEqual(own["camera_offset_m"], 0.006)              # (the test site sets 0: its camera is exact)


    def test_the_codes_defaults_are_the_yamls(self):
        import yaml
        own = yaml.safe_load(config.DEFAULTS.read_text())["drinking"]["grasp"]
        for name, d in pick_checks.DEFAULTS.items():
            self.assertEqual(dict(own[name]), d, name)
        self.assertEqual(own["insert_guard_n"], pick_checks.INSERT_GUARD_N)

    def test_an_image_yaml_without_the_keys_runs_them_at_the_proven_values(self):
        """(the development overlay: this code over an installed drinking.yaml that predates them)"""
        old = {"seat": {"use": True, "stop_min": 0.2}}
        G = {k: v for k, v in dict(cfg.drinking.grasp).items() if k not in pick_checks.DEFAULTS and k != "insert_guard_n"}
        for name in pick_checks.DEFAULTS:
            self.assertEqual(pick_checks.setting(G, name)["use"], name != "centre_check", name)
        self.assertEqual(pick_checks.insert_guard_n(G), 2.5)
        self.assertEqual(pick_checks.setting(dict(G, **old), "seat")["stop_min"], 0.2)
        self.assertEqual(pick_checks.setting(dict(G, **old), "seat")["stop_max"], 0.545)
        self.assertIsNone(pick_checks.insert_guard_n(dict(G, insert_guard_n=None)))

    def test_the_closed_fingers_way_out_is_fast_over_an_older_yaml(self):
        """Snorlax 2026-12-07 06:29 (this code as a development overlay over the 0.2.9 image's drinking.yaml, which
        has no approach_fast_mps): the way in took the code's 0.04 m/s, the way back out the site's approach_mps
        (0.01): "back out of the handle done in 13.3 s". Both now the code's default where the key is absent; null:
        all slow, as before."""
        from unittest import mock
        from rammp_drinking import actions
        from rammp_drinking.handle import Handle, nominal
        own = yaml.safe_load(config.DEFAULTS.read_text())["drinking"]["grasp"]
        self.assertEqual({k: own[k] for k in pick_checks.FAST}, pick_checks.FAST)

        class Arm:
            def __init__(self):
                self.speeds = {}

            def straight(self, T, R, mps, label, **kw):
                self.speeds[label] = mps
        h = Handle(np.array([0.6, 0.0, 0.26]), nominal().R)
        G = cfg["drinking"]["grasp"]                          # (the loaded dict itself: D().grasp reads it)
        with mock.patch.dict(G):
            for k in pick_checks.FAST:
                G.pop(k, None)
            G["approach_mps"] = 0.01
            arm = Arm()
            actions.out_of_handle(arm, h, down=False)
            self.assertEqual(arm.speeds["back out of the handle"], 0.04)
            self.assertIsNotNone(actions._fast_until(h, actions.grasp_poses(h)))   # (the way in fast too)
            G["approach_fast_mps"] = None
            arm = Arm()
            actions.out_of_handle(arm, h, down=False)
            self.assertEqual(arm.speeds["back out of the handle"], 0.01)
            self.assertIsNone(actions._fast_until(h, actions.grasp_poses(h)))


class Seat(unittest.TestCase):
    S = pick_checks.setting(cfg.drinking.grasp, "seat")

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
        S = dict(self.S, max_up_n=2.0)                                  # (a site that judges the push)
        self.assertEqual(pick_checks.seat_verdict(0.53, 2.4, S)[:2], (False, "pushing"))
        self.assertEqual(pick_checks.seat_verdict(0.53, 1.9, S)[:2], (True, "seated"))
        self.assertEqual(pick_checks.seat_verdict(0.53, None, S)[:2], (True, "seated"))   # (no force read: the stop)

    def test_snorlaxs_seated_picks_whatever_they_push(self):
        # Snorlax 2026-12-07: every seated pick stopped at 0.53; the opened fingers' push up on the tool by insert
        # depth (z 0.022 at x 0.58, then x 0.62-0.63; 0.017; 0.012). The +3.9 N pick carried the can.
        for push in (-0.3, -1.5, -1.6, -0.8, 0.9, -0.3, 2.0, 2.0, 4.1, 2.8, 3.9):
            self.assertEqual(self.kind(0.53, push), (True, "seated"), push)

    def test_no_position_served_is_not_judged(self):
        self.assertEqual(self.kind(None), (True, "unchecked"))

    def test_each_kind_has_its_own_words_on_the_ui(self):
        seen = set()
        for kind, words in pick_checks.SEAT_WORDS.items():
            raw = "not seated in the handle (%s): the fingers stopped at 0.8 (%s) -- closed again and backed out" % (
                kind.replace("_", " "), words)
            lines = ui_text.failure("pickup_failed", raw).split("\n")
            text = lines[0] + " " + lines[4]                            # (the user's lines: the numbers are the team's)
            self.assertNotIn("0.8", text)
            self.assertNotIn("seated is", text)
            self.assertIn("fingers at 0.8", lines[3])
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

    def test_background_blue_object_outside_posts_is_ignored(self):
        h = nominal()
        h = Handle(np.array([0.6, 0.1, 0.25]), h.R)
        T = h.p + h.R[:, 2] * 0.145
        R = grasp_poses(h)["pre"][1]
        o = T + R @ np.array([0.0, 0.06, -0.10])
        Rc = R
        rgb = np.full((self.I.height, self.I.width, 3), 120, np.uint8)
        vv, uu = np.mgrid[0:self.I.height, 0:self.I.width]
        d = np.stack([(uu - self.I.cx) / self.I.fx, (vv - self.I.cy) / self.I.fy, np.ones_like(uu, float)], -1) @ Rc.T
        t = ((h.p - o) @ h.R[:, 2]) / (d @ h.R[:, 2])
        p = o + t[..., None] * d - h.p
        a, b = p @ h.R[:, 0], np.abs(p @ h.R[:, 1])
        rgb[(np.abs(a) < 0.05) & (b > 0.032) & (b < 0.045)] = (30, 60, 200)
        # Paint a blue bowl far to the left of the left post (should not hijack left post)
        rgb[(np.abs(a) < 0.05) & ((p @ h.R[:, 1]) > 0.075) & ((p @ h.R[:, 1]) < 0.14)] = (30, 60, 200)
        err, info = pick_checks.centre_error(rgb, o, Rc, self.I, h, T, R)
        self.assertAlmostEqual(err, 0.0, delta=0.0003)
        self.assertAlmostEqual(info["window_mm"], 64.0, delta=1.5)
        self.assertGreaterEqual(len(info["runs_px"]), 3)


class CentreOnTheArm(unittest.TestCase):
    """drinking.grasp.centre_check in pick_up on tests/cup_robot.py (its wrist camera rendered, the posts painted)."""

    def pick(self, **scene):
        sc, robot, arm = fresh(**scene)
        if cfg.drinking.grasp.centre_check.use is False and not getattr(self, "off", False):
            with setting({"drinking.grasp.centre_check.use": True}):         # (off by default: on here)
                actions.pick_up(robot, arm, gripper(0.5), stop_after="pre")
        else:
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
        self.off = True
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
        self.assertGreater(float(made[0].axis @ (ib - grasp_poses(h)["pre"][0])), 0.12)   # (the way in)
        self.assertLess(np.linalg.norm(tool(robot) - ib), 0.002)

    def test_noise_under_the_limit_goes_in(self):
        robot, arm, h = self.ready()
        pre = grasp_poses(h)["pre"][0]                       # (Snorlax at 0.010 m/s: +-1 N swings, 1.8 N peaks)
        robot.wrench_fn = lambda r: np.r_[0.4 * np.sin(300 * np.linalg.norm(tool(r) - pre)),   # (+-1.2 N: 2.4 N p2p)
                                          1.2 * np.sin(200 * np.linalg.norm(tool(r) - pre)), 0, 0, 0, 0]
        actions.pick_up(robot, arm, gripper(0.5), start_at="in", stop_after="in")
        self.assertLess(np.linalg.norm(tool(robot) - grasp_poses(h)["inside_bottom"][0]), 0.002)
        self.assertGreater(robot.ee_reads, 10)

    def test_a_post_met_on_the_way_in_stops_backs_out_and_up(self):
        robot, arm, h = self.ready()
        pre = grasp_poses(h)["pre"][0]
        into = (grasp_poses(h)["inside_bottom"][0] - pre) / np.linalg.norm(grasp_poses(h)["inside_bottom"][0] - pre)
        robot.wrench_fn = lambda r: np.r_[0, 3.0, 0, 0, 0, 0] if (tool(r) - pre) @ into > 0.09 else np.zeros(6)
        grip = gripper(0.5)
        with self.assertRaisesRegex(MoveError, "met the handle on the way in: 3.0 N across the way in 9\\d mm in"):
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
        with setting({"drinking.grasp.seat.retry.use": False}):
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
        with setting({"drinking.grasp.seat.max_up_n": 2.0}):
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


class Reseat(unittest.TestCase):
    """drinking.grasp.seat.retry: not seated by depth, the fingers closed, moved deeper or shallower, opened again
    (the jiggles in place off here: Jiggle)."""

    def setUp(self):
        self._old = cfg.drinking.grasp.get("seat", {}).get("retry", {}).get("jiggle_tries", KeyError)
        feeding_config._set(cfg, "drinking.grasp.seat.retry.jiggle_tries", 0)

    def tearDown(self):
        feeding_config._set(cfg, "drinking.grasp.seat.retry.jiggle_tries", 3)

    def depth(self, robot):
        """The tool's depth into the handle from the found one (m, + deeper)."""
        s = config.session()
        h0 = Handle.from_json(s.get("found_handle") or s["handle"])
        return -float((tool(robot) - grasp_poses(h0)["inside_top"][0]) @ h0.R[:, 2])

    def test_a_flank_goes_4_mm_deeper_and_seats(self):
        sc, robot, arm = fresh()
        grip = openings(0.62, 0.53)
        actions.pick_up(robot, arm, grip, stop_after="hold")
        s = config.session()
        self.assertTrue(s["holding"])
        self.assertAlmostEqual(s["seat_shift_m"], 0.004)
        self.assertAlmostEqual(self.depth(robot), 0.004, delta=0.0015)
        h, h0 = Handle.from_json(s["handle"]), Handle.from_json(s["found_handle"])
        self.assertAlmostEqual(float((h0.p - h.p) @ h0.R[:, 2]), 0.004)       # (the lift and put-down use it)
        G = cfg.drinking.grasp
        self.assertEqual(grip.calls[1:], [G.gripper_open, G.gripper_closed, G.gripper_open])
        actions.pick_up(robot, arm, grip, start_at="lift", stop_after="lift")
        self.assertLess(np.linalg.norm(tool(robot) - grasp_poses(h)["lifted"][0]), 0.002)

    def test_shallow_then_flank_goes_4_then_2_mm(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, openings(0.75, 0.62, 0.53), stop_after="hold")
        self.assertAlmostEqual(config.session()["seat_shift_m"], 0.006)

    def test_too_deep_goes_shallower(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, openings(0.82, 0.52), stop_after="hold")
        self.assertAlmostEqual(config.session()["seat_shift_m"], -0.004)

    def test_at_most_max_tries_then_backed_out_never_lifted(self):
        sc, robot, arm = fresh()
        grip = openings(0.62)
        with self.assertRaisesRegex(MoveError, "not seated in the handle \\(flank\\) after 3 openings"):
            actions.pick_up(robot, arm, grip, stop_after="lift")
        self.assertEqual(grip.calls.count(float(cfg.drinking.grasp.gripper_open)), 3)
        self.assertFalse(config.session().get("holding"))
        self.assertNotIn("lifted_joints", config.session())
        h = Handle.from_json(config.session()["handle"])
        self.assertGreater(tool(robot)[2], grasp_poses(h)["pre"][0][2] + 0.09)

    def test_never_past_max_shift(self):
        sc, robot, arm = fresh()
        with setting({"drinking.grasp.seat.retry.max_shift_m": 0.005, "drinking.grasp.seat.retry.max_tries": 5}):
            with self.assertRaisesRegex(MoveError, "after 2 openings"):
                actions.pick_up(robot, arm, openings(0.62), stop_after="hold")

    def test_pushing_and_missed_are_not_retried(self):
        sc, robot, arm = fresh()
        grip = openings(0.30)
        with self.assertRaisesRegex(MoveError, "missed the handle: the fingers opened to 0.30"):
            actions.pick_up(robot, arm, grip, stop_after="hold")
        self.assertEqual(grip.calls.count(float(cfg.drinking.grasp.gripper_open)), 1)

    def test_the_cup_pushed_on_the_way_deeper_stops_and_backs_out(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.5), stop_after="top")
        h = Handle.from_json(config.session()["handle"])
        top = grasp_poses(h)["inside_top"][0]
        robot.wrench_fn = lambda r: -3.0 * np.r_[-h.R[:, 2] if -(tool(r) - top) @ h.R[:, 2] > 0.002 else np.zeros(3),
                                                  0, 0, 0]                  # (back against the way deeper)
        with self.assertRaisesRegex(MoveError, "met the handle on the way in, re-seating 4 mm deeper"):
            actions.pick_up(robot, arm, openings(0.62, 0.53), start_at="hold", stop_after="hold")
        self.assertFalse(config.session().get("holding"))

    def test_off_is_one_opening(self):
        sc, robot, arm = fresh()
        grip = openings(0.62, 0.53)
        with setting({"drinking.grasp.seat.retry.use": False}):
            with self.assertRaisesRegex(MoveError, "not seated in the handle \\(flank\\): "):
                actions.pick_up(robot, arm, grip, stop_after="hold")


class Jiggle(unittest.TestCase):
    def test_opened_again_in_place_seats_without_moving(self):
        sc, robot, arm = fresh()
        grip = openings(0.62, 0.62, 0.53)
        actions.pick_up(robot, arm, grip, stop_after="hold")
        s = config.session()
        self.assertTrue(s["holding"])
        self.assertNotIn("seat_shift_m", s)
        self.assertEqual(grip.calls.count(float(cfg.drinking.grasp.gripper_open)), 3)

    def test_three_jiggles_then_4_mm_deeper(self):
        sc, robot, arm = fresh()
        grip = openings(0.62, 0.62, 0.62, 0.62, 0.53)
        actions.pick_up(robot, arm, grip, stop_after="hold")
        self.assertAlmostEqual(config.session()["seat_shift_m"], 0.004)
        self.assertEqual(grip.calls.count(float(cfg.drinking.grasp.gripper_open)), 5)

    def test_every_depth_jiggled_then_given_up(self):
        sc, robot, arm = fresh()
        with self.assertRaisesRegex(MoveError, "not seated in the handle \\(flank\\) after 12 openings"):
            actions.pick_up(robot, arm, openings(0.62), stop_after="hold")

    def test_stall_tol_skips_redundant_in_place_jiggles(self):
        with setting({"drinking.grasp.seat.retry.stall_tol": 0.015}):
            sc, robot, arm = fresh()
            grip = openings(0.64, 0.64, 0.53)
            actions.pick_up(robot, arm, grip, stop_after="hold")
            self.assertAlmostEqual(config.session()["seat_shift_m"], 0.004)
            self.assertEqual(grip.calls.count(float(cfg.drinking.grasp.gripper_open)), 3)

    def test_pushing_is_not_jiggled(self):
        with setting({"drinking.grasp.seat.max_up_n": 2.0}):
            sc, robot, arm = fresh()
            actions.pick_up(robot, arm, gripper(0.53), stop_after="top")
            opened = [float(cfg.drinking.grasp.gripper_open)]
            grip = openings(0.53)
            robot.wrench_fn = lambda r: np.r_[0, 0, 2.6 if grip.calls[-1:] == opened else 0.0, 0, 0, 0]
            with self.assertRaisesRegex(MoveError, "\\(pushing\\): "):
                actions.pick_up(robot, arm, grip, start_at="hold", stop_after="hold")
            self.assertEqual(grip.calls.count(opened[0]), 1)


class FastApproach(unittest.TestCase):
    def test_fast_until_the_fingertips_are_30_mm_off_the_face(self):
        h = Handle(np.array([0.6, 0.0, 0.2]), nominal().R)
        P = grasp_poses(h)
        F = actions._fast_until(h, P)
        self.assertAlmostEqual(float((F - h.p) @ h.R[:, 2]), 0.078, places=6)
        ib = P["inside_bottom"][0]
        self.assertLess(np.linalg.norm(np.cross(F - P["pre"][0], ib - P["pre"][0])), 1e-9)   # (on the line)
        with setting({"drinking.grasp.approach_fast_mps": None}):
            self.assertIsNone(actions._fast_until(h, P))

    def test_the_guard_zeroes_where_the_slow_part_starts(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.5), stop_after="pre")
        h = Handle.from_json(config.session()["handle"])
        at = []
        real = force.ForceGuard.start

        def start(g, *a, **k):
            at.append(tool(robot))
            return real(g, *a, **k)
        force.ForceGuard.start = start
        try:
            actions.pick_up(robot, arm, gripper(0.5), start_at="in", stop_after="in")
        finally:
            force.ForceGuard.start = real
        self.assertAlmostEqual(float((at[0] - h.p) @ h.R[:, 2]), 0.078, delta=0.002)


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


class LiftStill(unittest.TestCase):
    """drinking.lift_check, still (the default): the cup's weight from two still readings, the closed fingers before
    the hold and 15 mm up -- not a change while moving, which the robot's lift on 2026-12-07 05:36 missed."""

    def lift(self, wrench, **extra):
        sc, robot, arm = fresh()
        grip = gripper(0.53)
        opened = [float(cfg.drinking.grasp.gripper_open)]
        state = dict(grip=grip, z0=None)

        def w(r):
            z = tool(r)[2]
            if grip.calls[-1:] != opened:                    # (closed: in, or before the open)
                return np.r_[wrench("closed", 0.0), 0, 0, 0]
            state["z0"] = state["z0"] if state["z0"] is not None else z
            return np.r_[wrench("open", z - state["z0"]), 0, 0, 0]
        robot.wrench_fn = w
        with setting({"drinking.lift_check.use": True, **extra}):
            return robot, actions.pick_up(robot, arm, grip, stop_after="lift")

    @staticmethod
    def snorlax(state, up_m, carried=True):
        """cycle_20261207_053632's /ee_state (N, base frame) at rest: closed (-0.55, 6.60, -4.32); opened, seated at
        0.53 (-0.20, 7.10, -5.90: push_n -1.6); the cup with its can on the fingers over the first 2-6 mm up, at rest
        40 mm up (1.25, 8.82, -9.32)."""
        if state == "closed":
            return np.array([-0.55, 6.60, -4.32])
        a = np.array([-0.20, 7.10, -5.90])
        if not carried:
            return a + np.array([0, 0, 0.014 * 1000 * up_m])  # (the free-air drift up: against the weight's sign)
        k = min(1.0, max(0.0, (up_m - 0.002) / 0.004))
        return a + k * (np.array([1.25, 8.82, -9.32]) - a)

    def test_snorlaxs_can_is_felt(self):
        with self.assertLogs("rammp", "INFO") as logs:
            robot, out = self.lift(self.snorlax)
        self.assertTrue(out["holding"])
        self.assertTrue(any("5.0 N more down 15 mm up" in m for m in logs.output), logs.output)

    def test_an_empty_lift_is_refused_still_held(self):
        with self.assertRaisesRegex(MoveError, "did not rise with the fingers: -?\\d.\\d N more down on them 15 mm up"):
            self.lift(lambda st, up: self.snorlax(st, up, carried=False))
        self.assertTrue(config.session()["holding"])
        self.assertNotIn("lifted_joints", config.session())

    def test_the_opened_fingers_push_does_not_raise_the_threshold(self):
        with self.assertLogs("rammp", "INFO") as logs:      # (push -1.6 N: the old way wanted 2.1 N)
            self.lift(lambda st, up: self.snorlax(st, up) * [1, 1, 0] + [0, 0, -4.32 - 1.7 * (up > 0.006)])
        self.assertTrue(any("1.7 N more down" in m and "at least 1.5" in m for m in logs.output))

    def test_resumed_at_the_lift_reads_its_reference_there(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="hold")
        s = config.session()
        s.pop("closed_f")
        config.save_session(s)
        z0 = tool(robot)[2]
        robot.wrench_fn = lambda r: np.r_[0, 0, -5.0 if tool(r)[2] > z0 + 0.005 else 0.0, 0, 0, 0]
        with setting({"drinking.lift_check.use": True}):
            self.assertTrue(actions.pick_up(robot, arm, gripper(0.53), start_at="lift", stop_after="lift")["holding"])


class PlannerBusy(unittest.TestCase):
    """The shared planner's "busy" (one plan at a time) asked again, not taken for a missing path."""

    def fake(self, answers):
        from rammp_drinking import planner_wait
        t = [0.0]
        calls = []

        def plan(*a, **kw):
            calls.append(a)
            x = answers.pop(0) if answers else "ok"
            if x != "ok":
                raise RuntimeError(x)
            return "path"
        robot = types.SimpleNamespace(checks=0)
        robot.check = lambda: setattr(robot, "checks", robot.checks + 1)

        def sleep(s):
            t[0] += s
        return planner_wait.patient(plan, robot, 0.5, clock=lambda: t[0], sleep=sleep), calls, robot

    BUSY = "cuRobo found no collision-free path: planner busy \u2014 one plan at a time"

    def test_asked_again_until_it_answers(self):
        plan, calls, robot = self.fake([self.BUSY, self.BUSY])
        self.assertEqual(plan(1, 2), "path")
        self.assertEqual((len(calls), robot.checks), (3, 2))

    def test_busy_too_long_says_so_not_no_path(self):
        plan, calls, robot = self.fake([self.BUSY] * 100)
        with self.assertRaises(RuntimeError) as e:
            plan()
        self.assertIn("stayed busy", str(e.exception))
        self.assertNotIn("no collision-free path", str(e.exception))
        self.assertEqual(len(calls), 21)                     # (10 s at 0.5 s)

    def test_a_real_refusal_at_once(self):
        plan, calls, robot = self.fake(["cuRobo found no collision-free path: IK_FAIL"])
        with self.assertRaisesRegex(RuntimeError, "IK_FAIL"):
            plan()
        self.assertEqual(len(calls), 1)

    def test_zero_is_as_before(self):
        plan, calls, robot = self.fake([self.BUSY])
        with setting({"drinking.planner_busy_wait_s": 0.0}):
            with self.assertRaisesRegex(RuntimeError, "planner busy"):
                plan()

    def test_the_carry_waits_out_a_busy_planner(self):
        from rammp_drinking import planner_wait
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="lift")
        real, busy = robot.plan_pose, [2]

        def crowded(*a, **kw):
            if busy[0]:
                busy[0] -= 1
                raise RuntimeError(self.BUSY)
            return real(*a, **kw)
        robot.plan_pose = crowded
        planner_wait.install(robot)
        out = actions.pick_up(robot, arm, gripper(0.53), start_at="carry")
        self.assertEqual((out["step_end"], busy[0]), ("carry", 0))




class CarryPastTheGrownStand(unittest.TestCase):
    """Snorlax 2026-12-07 15:34: the swing to drink_deliver refused, MotionGenStatus.IK_FAIL at the goal -- the planner
    keeps the arm out of the fork's stand grown by the carried cup's reach, and every arm shape at drink_deliver's pose
    put the wrist 40 mm into the grown fork column (last night's, before the growth: to drink_deliver in 2.7-3.2 s). A
    carry the grown world refuses is planned once more with the stand as it stands."""

    def setUp(self):
        import json
        from rammp_feeding.config import state_dir
        self.f = state_dir() / "utensil_state.json"
        self.f.write_text(json.dumps(dict(holding=False, stand=dict(
            centre=[0.30, -0.45, 0.20], long_axis=[0.0, 1.0, 0.0], size_m=[0.0311, 0.0578], depth_m=0.046))))
        from rammp_drinking.mug import stand_obstacles
        CarryPastTheGrownStand.plain = [o for o in stand_obstacles() if o["name"] == "fork_standing"][0]["dims"][0]
        feeding_config._set(cfg, "drinking.stand.grow_carried", True)       # (the growth: off by default)

    def tearDown(self):
        feeding_config._set(cfg, "drinking.stand.grow_carried", False)
        self.f.unlink(missing_ok=True)

    def test_by_default_the_carry_plans_with_the_stand_as_it_stands(self):
        """drinking.stand.grow_carried off (the default): the carry's world has the plain fork column, and no plan
        is asked twice."""
        feeding_config._set(cfg, "drinking.stand.grow_carried", False)
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="carry")
        self.assertFalse(arm.held.grow)
        self.assertFalse(self.grown(robot.worlds[-1]))
        col = [o for o in robot.worlds[-1]["obstacles"] if o["name"].endswith("fork_standing")]
        self.assertTrue(col)                                           # (the stand still in the planner's world)

    @staticmethod
    def grown(world) -> bool:
        col = [o for o in (world.get("obstacles") or []) if o["name"].endswith("fork_standing")] \
            if isinstance(world, dict) else []
        return bool(col) and col[0]["dims"][0] > CarryPastTheGrownStand.plain + 0.01

    def refusing_grown(self, robot):
        own = robot.plan_pose

        def plan_pose(start_deg, T, R, timeout_s, hold=1):
            if self.grown(robot.worlds[-1]):
                raise RuntimeError("cuRobo found no collision-free path: MotionGenStatus.IK_FAIL: no collision-free "
                                   "joint solution AT the goal")
            return own(start_deg, T, R, timeout_s, hold)
        robot.plan_pose = plan_pose

    def test_the_swing_to_drink_deliver_past_the_grown_stand(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="carry")
        self.assertTrue(self.grown(robot.worlds[-1]))                 # (the carry to drink_hold: the stand grown)
        self.refusing_grown(robot)
        n = len(robot.worlds)
        actions.give_sip(robot, arm, None, start_at="swing", stop_after="swing")
        T, _ = arm.tool()
        self.assertLess(float(np.linalg.norm(T - arm.tool(captured("drink_deliver"))[0])), 0.002)
        pushed = [w for w in robot.worlds[n:] if isinstance(w, dict)]
        self.assertTrue(self.grown(pushed[0]))                         # tried grown first ...
        self.assertFalse(self.grown(pushed[-1]))                       # ... then the stand as it stands
        self.assertTrue(arm.held.grow)                                 # (grown again for the next carry)

    def test_a_refusal_without_the_growth_is_still_a_refusal(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="carry")

        def plan_pose(start_deg, T, R, timeout_s, hold=1):
            raise RuntimeError("cuRobo found no collision-free path: MotionGenStatus.IK_FAIL")
        robot.plan_pose = plan_pose
        with self.assertRaisesRegex(MoveError, "IK_FAIL"):
            actions.give_sip(robot, arm, None, start_at="swing", stop_after="swing")
        self.assertTrue(arm.held.grow)


class LiftNearTheHolder(unittest.TestCase):
    """2026-12-07 trajectory campaign, layout d0010: the cup 18 cm from the fork's holder, the lift refused by our own
    carried-cup check with the fingers open in the handle -- the session left "held", the cup on the table, no planned
    way out. The lift is now checked from the found handle before the fingers go in, and a lift refused before it moved
    lets the cup go where it stands."""

    def setUp(self):
        from rammp_feeding.config import state_dir
        self.f = state_dir() / "utensil_state.json"
        self.f.unlink(missing_ok=True)

    def tearDown(self):
        self.f.unlink(missing_ok=True)

    def stand_beside_the_cup(self, gap_m: float):
        import json
        from rammp_drinking.mug import cup_axis
        h = Handle.from_json(config.session()["handle"])
        a = cup_axis(h)[0]
        self.f.write_text(json.dumps(dict(holding=False, stand=dict(
            centre=[float(a[0]) - gap_m, float(a[1]), float(a[2]) + 0.12], long_axis=[0.0, 1.0, 0.0],
            size_m=[0.0311, 0.0578], depth_m=0.046))))

    def test_refused_before_the_fingers_go_in_with_which_way_to_move(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="find")
        self.stand_beside_the_cup(0.07)
        grip = gripper(0.53)
        with self.assertRaisesRegex(MoveError, "cannot be lifted where it stands .*nothing near the cup moved. Move the "
                                               "cup about \\d+ cm .*away from the fork's holder"):
            actions.pick_up(robot, arm, grip, start_at="above", stop_after="lift")
        self.assertNotIn(float(cfg.drinking.grasp.gripper_open), grip.calls)     # (the fingers never opened)
        self.assertFalse(config.session().get("holding"))

    def test_a_lift_refused_before_it_moved_lets_the_cup_go_where_it_stands(self):
        sc, robot, arm = fresh()
        own = arm.straight

        def straight(T, R, speed, label, *a, **k):
            if label == "lift the cup":
                raise MoveError("lift the cup: not moving -- the carried cup within -5 mm of fork_standing")
            return own(T, R, speed, label, *a, **k)
        arm.straight = straight
        grip = gripper(0.53)
        with self.assertRaisesRegex(MoveError, "the cup let go where it stands and the fingers backed out of its handle"):
            actions.pick_up(robot, arm, grip, stop_after="lift")
        self.assertEqual(grip.calls[-1], float(cfg.drinking.grasp.gripper_closed))   # closed back: let go
        self.assertFalse(config.session().get("holding"))
        self.assertIsInstance(arm.held, Gripper)
        h = Handle.from_json(config.session()["handle"])
        self.assertGreater(tool(robot)[2], grasp_poses(h)["inside_top"][0][2] + 0.05)  # out of the handle and up


class StrawInTheModel(unittest.TestCase):
    """A bent straw's tip outside the cup's cylinder (the 2026-12-07 site: 0.123 m from the axis) is carried in every
    check, as spheres from the axis out to the tip."""

    def test_the_straw_reaches_the_tip(self):
        from rammp_drinking.mug import Mug
        M = cfg.drinking.mug
        h = nominal()
        with setting({"drinking.mug.straw_radius_m": 0.006}):
            base = Mug(None, 0.0)
            ax = base._spheres[0][:3]
            tip = np.asarray(M.tip_in_tool_m, float)
            far = tip + 0.12 * (tip - np.asarray(ax)) / max(np.linalg.norm(tip - np.asarray(ax)), 1e-9)
            with setting({"drinking.mug.tip_in_tool_m": [float(v) for v in far]}):
                m = Mug(h, 0.0)
                sp = np.asarray(m._spheres)
                self.assertLess(float(np.min(np.linalg.norm(sp[:, :3] - far, axis=1))), 1e-6)
                self.assertGreater(m.reach()[0], Mug(h, 0.0).reach()[0] - 1e-9)
                with setting({"drinking.mug.straw_radius_m": None}):
                    self.assertLess(len(Mug(h, 0.0)._spheres), len(sp))


class PutDownHomeRefused(unittest.TestCase):
    """2026-12-07 campaign (d0015, d0028, d0036): the way home refused after the cup was set down and let go -- the
    action failed move_failed with the cup on the table. The put-down stands; the arm stays where it is."""

    def test_the_cup_down_the_way_home_refused_is_a_put_down(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.53), stop_after="carry")
        own = arm.travel

        def travel(goal, label, *a, **k):
            if label == "home":
                raise RuntimeError("cuRobo found no collision-free path: LIBRARY_VALIDATION_FAILED")
            return own(goal, label, *a, **k)
        arm.travel = travel
        arm.retrace = lambda *a, **k: False
        put = actions.put_down(robot, arm, gripper(0.53))
        self.assertEqual((put["put_down"], put["home"]), (True, False))
        self.assertEqual(config.session(), {})
        self.assertIn("let go of it", ui_text.done("put_down_drink", put))


if __name__ == "__main__":
    unittest.main()
