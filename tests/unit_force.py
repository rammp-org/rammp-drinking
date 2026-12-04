"""rammp_feeding's force switches as drinking uses them, offline on tests/cup_robot.py with synthetic /ee_state traces:
with every switch off nothing reads the force and nothing changes; the cup set down on the force (landed, landed a
little high, stopped high or against something); the sip with the driver's sensitive thresholds round it and the
compliant hold, pushed past its limit; the approach's and the back-off's guards through rammp_feeding's delivery.
(python3 tests/unit_force.py)"""

from __future__ import annotations

import unittest
from contextlib import contextmanager

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import actions, config  # noqa: E402
from rammp_drinking.config import cfg, captured  # noqa: E402
from rammp_drinking.handle import Handle, grasp_poses  # noqa: E402
from rammp_drinking.mug import Gripper  # noqa: E402
from cup_robot import CupRobot, CupScene  # noqa: E402
from fake_robot import FakeFace  # noqa: E402
from rammp_feeding import config as feeding_config, force  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402

RNG = np.random.default_rng(11)
CUP_N = np.array([0.0, 0.0, -7.0, 0.0, 0.0, 0.0])      # a full cup's weight as the driver reads it (no payload model)
ALL = {"delivery.guard_approach": True, "delivery.guard_back_off": True, "delivery.sensitive_contact": True,
       "delivery.hold.use": True, "drinking.set_down.use": True}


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


def noise() -> np.ndarray:
    return np.concatenate([RNG.normal(0.0, 0.15, 3), RNG.normal(0.0, 0.02, 3)])


def grip(position, speed=None, force=None):                  # the fingers: opened in the handle, stopped by it
    grip.calls.append(position)
    return 0.5 if position == 0.0 else 1.0


def picked():
    """The cup picked up (no switch on), at drink_hold: (scene, robot, arm, the handle's true frame)."""
    config.save_session({})
    sc = CupScene()
    robot = CupRobot(sc, captured("home"))
    arm = Arm(robot, kin=robot.kin, held=Gripper())
    grip.calls = []
    actions.pick_up(robot, arm, grip)
    return sc, robot, arm, Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))


def carried(robot) -> None:
    """The fake arm has no weight to hang the cup on: a compliant hold's spring, offset to carry the cup, would lift it
    by the whole offset (63 mm on tilt30). On the arm the cup's weight holds it where it was: so here the hold stays."""
    execute = robot.execute

    def held(positions_rad, times_s, impedance=None, **kw):
        if impedance:
            positions_rad = np.array([positions_rad[0]] * len(positions_rad))
        return execute(positions_rad, times_s, impedance=impedance, **kw)
    robot.execute = held


def tool_z(r) -> float:
    return float(r.kin.fk(r.joints())[0][2])


class Defaults(unittest.TestCase):
    def test_every_switch_is_off_and_nothing_reads_the_force(self):
        for k in list(ALL) + ["drinking.set_down.use"]:
            self.assertFalse(cfg.get(k, False), k)
        sc, robot, arm, truth = picked()
        self.assertEqual(actions.give_sip(robot, arm, FakeFace(robot)), 0)
        actions.put_down(robot, arm, grip)
        self.assertEqual((robot.ee_reads, robot.contact_profiles), (0, []))
        self.assertNotIn("impedance", robot.moves)


class SetDown(unittest.TestCase):
    def _put_down(self, landed_above_m: float, across: bool = False):
        sc, robot, arm, truth = picked()
        stood = grasp_poses(truth)["inside_top"][0][2]
        F = np.r_[4.0, 0, 0, 0, 0, 0] if across else np.r_[0, 0, 7.0, 0, 0, 0]     # the table takes the cup: up
        robot.wrench_fn = lambda r: CUP_N + noise() + (F if tool_z(r) < stood + landed_above_m else 0)
        with setting({"drinking.set_down.use": True}):
            return robot, arm, actions.put_down(robot, arm, grip), stood

    def test_landed_where_it_stood(self):
        robot, arm, out, stood = self._put_down(0.003)
        self.assertTrue(out["put_down"])
        self.assertEqual(config.session(), {})
        self.assertGreater(robot.ee_reads, 10)

    def test_landed_a_little_high_the_fingers_come_out_there(self):
        sc, robot, arm, truth = picked()
        stood = grasp_poses(truth)["inside_top"][0][2]
        robot.wrench_fn = lambda r: CUP_N + noise() + (np.r_[0, 0, 7.0, 0, 0, 0] if tool_z(r) < stood + 0.010 else 0)
        lows = []
        with setting({"drinking.set_down.use": True}):
            actions.put_down(robot, arm, grip, stop_after="release")
            h = Handle.from_json(config.session()["handle"])
            self.assertAlmostEqual(h.p[2] - truth.p[2], 0.010, delta=0.004)     # (the handle kept that much higher)
            robot.wrench_fn = None
            n = len(robot.tool_path)
            actions.put_down(robot, arm, grip, start_at="out")
            lows = [p[2] for p in robot.tool_path[n:]]
        bottom = grasp_poses(truth)["inside_bottom"][0][2]
        self.assertGreater(min(lows), bottom + 0.006)               # out of the handle 10 mm higher: nothing pressed

    def test_stopped_high_is_a_miss_still_held(self):
        with self.assertRaisesRegex(MoveError, "set the cup down STOPPED: .* back up the way down, \\d+ mm above"):
            self._put_down(0.040)
        self.assertTrue(config.session()["holding"])
        self.assertEqual(grip.calls, [1.0, 0.0])                     # (never let go)

    def test_against_something_beside_it_is_a_miss(self):
        with self.assertRaisesRegex(MoveError, "set the cup down STOPPED: .* across the way down"):
            self._put_down(0.010, across=True)
        self.assertTrue(config.session()["holding"])


class LiftCheck(unittest.TestCase):
    def _pick(self, weighs: bool):
        config.save_session({})
        sc = CupScene()
        robot = CupRobot(sc, captured("home"))
        arm = Arm(robot, kin=robot.kin, held=Gripper())
        grip.calls = []
        actions.pick_up(robot, arm, grip, stop_after="hold")
        stood = grasp_poses(Handle.from_json(config.session()["handle"]))["inside_top"][0][2]
        robot.wrench_fn = lambda r: noise() + (CUP_N if weighs and tool_z(r) > stood + 0.01 else 0)
        with setting({"drinking.lift_check.use": True}):
            return robot, arm, actions.pick_up(robot, arm, grip, start_at="lift")

    def test_the_cups_weight_felt_the_pick_goes_on(self):
        robot, arm, out = self._pick(True)
        self.assertTrue(out["holding"])
        self.assertGreater(robot.ee_reads, 10)

    def test_no_weight_stops_at_the_lift_still_held_and_put_down_recovers(self):
        with self.assertRaisesRegex(MoveError, "the cup did not rise with the fingers: -?\\d+\\.\\d N .* put-down"):
            self._pick(False)
        self.assertTrue(config.session()["holding"])
        sc = CupScene()
        robot = CupRobot(sc, config.session()["lifted_joints"])
        arm = Arm(robot, kin=robot.kin, held=Gripper())
        self.assertTrue(actions.put_down(robot, arm, grip)["put_down"])
        self.assertEqual(config.session(), {})


class Sip(unittest.TestCase):
    def test_the_whole_drink_with_every_switch_on(self):
        sc, robot, arm, truth = picked()
        stood = grasp_poses(truth)["inside_top"][0][2]
        robot.wrench_fn = lambda r: CUP_N + noise() + (np.r_[0, 0, 7.0, 0, 0, 0] if tool_z(r) < stood + 0.003 else 0)
        carried(robot)
        with setting(ALL):
            self.assertEqual(actions.give_sip(robot, arm, FakeFace(robot)), 0)
            out = actions.put_down(robot, arm, grip)
        self.assertTrue(out["put_down"])
        self.assertEqual(robot.contact_profiles, ["sensitive", "default"] * 2)   # the approach, the sip
        holds = [g for g in robot.goals if g["impedance"]]
        self.assertEqual(len(holds), 1)
        self.assertIsNone(holds[0]["path_tolerance_rad"])

    def test_a_full_cup_on_the_soft_spring(self):
        """What the hold would have to carry: a full cup's 7 N at drink_deliver on the soft_hold spring -- an offset of
        about 4 deg on the test site (8x the fork's), under max_offset_deg: allowed, but every newton it misreads
        moves the rim 10-20 mm (config/drinking.yaml: not advised)."""
        sc, robot, arm, truth = picked()
        kq = cfg.motion.impedance.soft_hold.kq
        off = np.abs(np.degrees(force.payload_offset(arm.kin, captured("drink_deliver"), CUP_N, kq))).max()
        self.assertTrue(2.0 < off < float(cfg.delivery.hold.max_offset_deg), off)

    def test_the_hold_pushed_past_its_limit_ends_and_the_cup_comes_back(self):
        sc, robot, arm, truth = picked()
        robot.wrench_fn = lambda r: CUP_N + noise()
        carried(robot)
        calls = [0]
        check = robot.check

        def pushed():                                          # the user pushes the cup 60 mm up, early in the hold
            if robot.goals and robot.goals[-1]["impedance"] and robot.traj.done():   # (the hold taken: the fake
                calls[0] += 1                                                          # arm no longer plays it)
            if calls[0] == 2:
                T, R = arm.tool()
                robot.raw = np.radians(arm.ik(T + np.array([0.0, 0.0, 0.06]), R, arm.q()))
            check()
        robot.check = pushed
        with setting({"delivery.hold.use": True, "delivery.sensitive_contact": True}):
            with self.assertRaisesRegex(MoveError, "the sip STOPPED: the drink pushed or pulled \\d+ mm .*at most 40.*"
                                                   "the hold ended there"):
                actions.give_sip(robot, arm, FakeFace(robot))
        self.assertEqual(robot.contact_profiles, ["sensitive", "default"] * 2)   # restored on the stop too
        self.assertEqual(robot.moves[-1:], ["position"])
        (T, R), (Tc, Rc) = arm.tool(), arm.tool(captured("drink_hold"))
        self.assertLess(float(np.linalg.norm(T - Tc)), 0.003)                     # taken back to drink_hold

    def test_the_approach_meets_the_user_backs_off_and_comes_back(self):
        sc, robot, arm, truth = picked()
        mouth = np.asarray(sc.mouth, float)
        tip = np.asarray(cfg.drinking.mug.tip_in_tool_m, float)

        def felt(r):                                           # the user's chin 15 cm from the mouth: 6 N back
            T, R = r.kin.fk(r.joints())
            return CUP_N + noise() + (np.r_[0, 0, 6.0, 0, 0, 0] if np.linalg.norm(T + R @ tip - mouth) < 0.15 else 0)
        robot.wrench_fn = felt
        with setting({"delivery.guard_approach": True}):
            with self.assertRaisesRegex(MoveError, "backed off \\d+ mm along the approach"):
                actions.give_sip(robot, arm, FakeFace(robot))
        (T, R), (Tc, Rc) = arm.tool(), arm.tool(captured("drink_hold"))
        self.assertLess(float(np.linalg.norm(T - Tc)), 0.003)                     # taken back to drink_hold

    def test_the_way_back_waits_while_the_cup_is_held(self):
        sc, robot, arm, truth = picked()
        mouth = np.asarray(sc.mouth, float)
        tip = np.asarray(cfg.drinking.mug.tip_in_tool_m, float)
        nearest = [1.0]

        def felt(r):                                           # the user keeps hold of the cup: 6 N once it pulls away
            T, R = r.kin.fk(r.joints())
            d = float(np.linalg.norm(T + R @ tip - mouth))
            nearest[0] = min(nearest[0], d)
            return CUP_N + noise() + (np.r_[0, 6.0, 0, 0, 0, 0] if d > nearest[0] + 0.005 and nearest[0] < 0.2 else 0)
        robot.wrench_fn = felt
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.5}):
            with self.assertRaisesRegex(MoveError, "back to drink_deliver STOPPED: the drink is held .* stays here"):
                actions.give_sip(robot, arm, FakeFace(robot))


if __name__ == "__main__":
    unittest.main()
