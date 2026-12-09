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
        self.assertEqual(G.arm_shape.min_margin_deg, 28.0)
        self.assertEqual(G.insert_guard_n, 2.5)

    def test_the_codes_defaults_are_the_yamls(self):
        import yaml
        own = yaml.safe_load(config.DEFAULTS.read_text())["drinking"]["grasp"]
        for name, d in pick_checks.DEFAULTS.items():
            self.assertEqual(dict(own[name]), d, name)
        self.assertEqual(own["insert_guard_n"], pick_checks.INSERT_GUARD_N)

    def test_an_image_yaml_without_the_keys_runs_them_at_the_proven_values(self):
        G = {k: v for k, v in dict(cfg.drinking.grasp).items() if k not in pick_checks.DEFAULTS and k != "insert_guard_n"}
        self.assertEqual(pick_checks.setting(G, "arm_shape")["min_margin_deg"], 28.0)
        self.assertEqual(pick_checks.insert_guard_n(G), 2.5)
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
        q, info = pick_checks.arm_shape(arm, P, float(G.rise_m), q0, G.ik_seeds_deg, 28.0)
        self.assertIsNotNone(q)
        self.assertGreaterEqual(info["margin"], pick_checks.chain_margin(arm, old, P))
        self.assertAlmostEqual(info["margin"], pick_checks.chain_margin(arm, q, P))

    def test_the_first_roomy_chain_nearest_the_arm(self):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, gripper(0.5), stop_after="find")
        P, G = grasp_poses(Handle.from_json(config.session()["handle"])), cfg.drinking.grasp
        q0 = list(robot.joints())
        q, info = pick_checks.arm_shape(arm, P, float(G.rise_m), q0, G.ik_seeds_deg, 10.0)
        self.assertTrue(info["roomy"])
        self.assertGreaterEqual(info["margin"], 10.0)

    def test_in_the_pick_accepts_tight_continuous_chain(self):
        sc, robot, arm = fresh()
        with setting({"drinking.grasp.arm_shape.min_margin_deg": 90.0}):
            out = actions.pick_up(robot, arm, gripper(0.5), stop_after="above")
        self.assertEqual(out["step_end"], "above")


class Stages(unittest.TestCase):
    def test_start_at_and_stop_after_round_the_checks(self):
        sc, robot, arm = fresh(posts_shift_m=0.003)
        for a, b in (("gaze", "find"), ("above", "above"), ("pre", "pre"), ("in", "top"), ("hold", "hold"),
                     ("lift", "lift")):
            out = actions.pick_up(robot, arm, gripper(0.53), start_at=a, stop_after=b)
            self.assertEqual(out["step_end"], b)
        self.assertTrue(config.session()["holding"])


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
