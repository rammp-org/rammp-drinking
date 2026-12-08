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

CLOSED = float(cfg.drinking.grasp.gripper_closed)       # the default close, not a literal (0.9)
from fake_robot import FakeFace  # noqa: E402
from rammp_feeding import config as feeding_config, force  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402

RNG = np.random.default_rng(11)
# The fake arm steps per reading, ~10x faster than real time: force.touch.blank_s (real seconds) would blank whole
# moves (rammp_feeding's unit_force tests the blanking on a fake paced in real time). Off here.
feeding_config._set(cfg, "force.touch.blank_s", 0.0)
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
        for k in list(ALL) + ["drinking.set_down.use", "drinking.set_down.touch", "drinking.touch_bar.use",
                              "drinking.lift_check.use", "drinking.handle.z_from_table", "drinking.release_check.use"]:
            self.assertFalse(cfg.get(k, False), k)
        self.assertEqual((cfg.drinking.set_down.yaw_back_deg, list(cfg.drinking.set_down.offset_m)), (0.0, [0.0, 0.0]))
        for k in ("mug.weight_n", "grasp.release_position", "grasp.release_speed"):
            self.assertIsNone(cfg.get("drinking." + k), k)
        with setting({"drinking.grasp.insert_guard_n": None, "drinking.grasp.seat.use": False}):   # (the pick's own
            sc, robot, arm, truth = picked()                 # force checks, on by default: tests/unit_pick_checks.py)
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
        self.assertEqual(grip.calls, [CLOSED, 0.0])                     # (never let go)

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
        self.robot, self.arm = robot, arm
        with setting({"drinking.lift_check.use": True}):
            return robot, arm, actions.pick_up(robot, arm, grip, start_at="lift")

    def test_the_cups_weight_felt_the_pick_goes_on(self):
        robot, arm, out = self._pick(True)
        self.assertTrue(out["holding"])
        self.assertGreater(robot.ee_reads, 10)

    def test_no_weight_stops_at_the_lift_still_held_and_put_down_recovers(self):
        with self.assertRaisesRegex(MoveError, "the cup did not rise with the fingers: -?0.\\d N more down on them 15 mm "
                                               "up than closed before the hold, at least 1.5 .* put-down"):
            self._pick(False)
        self.assertTrue(config.session()["holding"])
        self.assertNotIn("lifted_joints", config.session())             # (stopped 15 mm up, not lifted)
        self.robot.wrench_fn = None
        self.assertTrue(actions.put_down(self.robot, self.arm, grip)["put_down"])
        self.assertEqual(config.session(), {})


def weight(z_carry: float, sign: float = -1.0, w: float = 7.0, ramp_m: float = 0.004):
    """The cup's weight on the tool as the fingers pass z_carry: sign -1, carried above it (lifted: pulled down);
    +1, the table takes it below it (set down: the pull goes)."""
    return lambda r: noise() + np.r_[0, 0, sign * w * float(np.clip((tool_z(r) - z_carry) * -sign / ramp_m, 0, 1)),
                                     0, 0, 0] + (CUP_N if sign > 0 else 0)


def fresh():
    config.save_session({})
    sc = CupScene()
    robot = CupRobot(sc, captured("home"))
    grip.calls = []
    return sc, robot, Arm(robot, kin=robot.kin, held=Gripper())


BAR = 0.008             # the handle's top bar this much higher than its found inside_top
HANG = 0.020            # the cup taken up by the fingers this far over where they held it (the twin: 17-23 mm)


class TouchBar(unittest.TestCase):
    """drinking.touch_bar: up to the bar by touch; the lift's hang measured."""

    def _pick(self, bar=BAR, hang=HANG, extra=None):
        sc, robot, arm = fresh()
        truth = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        top = grasp_poses(truth)["inside_top"][0][2]
        robot.wrench_fn = weight(top + bar)
        with setting({"drinking.touch_bar.use": True, **(extra or {})}):
            actions.pick_up(robot, arm, grip, stop_after="hold")
            held = config.session()
            if hang is not None:
                robot.wrench_fn = weight(top + bar + hang)
                actions.pick_up(robot, arm, grip, start_at="lift")
        return robot, arm, truth, top, held

    def test_the_bar_found_higher_and_the_hang_measured(self):
        robot, arm, truth, top, held = self._pick()
        s = config.session()
        found = Handle.from_json(held["found_handle"])
        moved = held["bar"]["moved_m"]                 # onset (half the weight, 2 mm on) - the back-off (3 mm)
        self.assertAlmostEqual(moved, top + BAR + 0.002 - 0.003 - grasp_poses(found)["inside_top"][0][2], delta=0.002)
        h = Handle.from_json(held["handle"])
        self.assertAlmostEqual(h.p[2] - found.p[2], moved, delta=1e-6)
        self.assertAlmostEqual(s["hang_m"], HANG + 0.003, delta=0.003)
        self.assertTrue(s["holding"])
        self.assertEqual(grip.calls, [CLOSED, 0.0])

    def test_the_cups_weight_as_its_threshold(self):
        with setting({"drinking.mug.weight_n": 4.0}):  # 0.5 x 4 N: met 1.1 mm on (the 7 N ramp)
            robot, arm, truth, top, held = self._pick(hang=None)
        found = grasp_poses(Handle.from_json(held["found_handle"]))["inside_top"][0][2]
        self.assertAlmostEqual(held["bar"]["moved_m"], top + BAR + 0.0011 - 0.003 - found, delta=0.002)

    def test_no_bar_is_a_miss_the_fingers_still_closed(self):
        sc, robot, arm = fresh()
        robot.wrench_fn = lambda r: noise()
        with setting({"drinking.touch_bar.use": True}):
            with self.assertRaisesRegex(MoveError, "up against the handle: nothing met \\d+ mm up .* recover"):
                actions.pick_up(robot, arm, grip, stop_after="hold")
        self.assertEqual(grip.calls, [CLOSED])
        self.assertFalse(config.session()["holding"])

    def test_met_low_is_not_the_bar(self):
        with self.assertRaisesRegex(MoveError, "up against the handle STOPPED: met something \\d+ mm along, before"):
            self._pick(bar=-0.028, hang=None)

    def test_nothing_carried_stops_the_lift(self):
        sc, robot, arm = fresh()
        truth = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        top = grasp_poses(truth)["inside_top"][0][2]
        robot.wrench_fn = weight(top + BAR)
        with setting({"drinking.touch_bar.use": True}):
            actions.pick_up(robot, arm, grip, stop_after="hold")
            robot.wrench_fn = lambda r: noise()
            z0 = tool_z(robot)
            with self.assertRaisesRegex(MoveError, "the cup onto the fingers: its weight not felt in 40 mm"):
                actions.pick_up(robot, arm, grip, start_at="lift")
        self.assertAlmostEqual(tool_z(robot) - z0, 0.040, delta=0.003)
        self.assertTrue(config.session()["holding"])

    def test_observability_refused_before_moving(self):
        sc, robot, arm = fresh()
        with setting({"drinking.touch_bar.use": True, "force.touch.min_gain": 1.5}):
            with self.assertRaisesRegex(MoveError, "up against the handle REFUSED: the arm's force estimate"):
                actions.pick_up(robot, arm, grip, stop_after="hold")


class SetDownTouch(unittest.TestCase):
    """drinking.set_down.touch: landed by the force, a window round where the hang puts it; the fingers off the bar."""

    def _put(self, z_land_above, extra=None, stop_after=""):
        sc, robot, arm, truth = picked()
        truth = Handle.from_json(config.session()["handle"])          # (where it was found: the set-down's reference)
        top = grasp_poses(truth)["inside_top"][0][2]
        robot.wrench_fn = weight(top + z_land_above, sign=1.0)
        n = len(robot.tool_path)
        with setting({"drinking.set_down.use": True, "drinking.set_down.touch": True, **(extra or {})}):
            out = actions.put_down(robot, arm, grip, stop_after=stop_after)
        return robot, truth, top, out, [p[2] for p in robot.tool_path[n:]]

    def test_the_twins_cup_hanging_31_mm_low_lands(self):
        robot, truth, top, out, zs = self._put(0.031, stop_after="release")    # (set_down.use alone: refused)
        s = config.session()
        self.assertFalse(s["holding"])
        self.assertAlmostEqual(s["landed"]["landed_m"], 0.031 - 0.002, delta=0.003)
        h = Handle.from_json(s["handle"])
        self.assertAlmostEqual(h.p[2], truth.p[2], delta=1e-6)                 # no hang measured: not higher
        self.assertAlmostEqual(tool_z(robot), top - 0.006, delta=0.002)         # the fingers off the bar
        self.assertEqual(grip.calls[-1], CLOSED)

    def test_the_whole_put_down_and_home(self):
        robot, truth, top, out, zs = self._put(0.020)
        self.assertTrue(out["put_down"])
        self.assertEqual(config.session(), {})

    def test_set_down_use_alone_refuses_the_twins_cup(self):
        sc, robot, arm, truth = picked()
        top = grasp_poses(truth)["inside_top"][0][2]
        robot.wrench_fn = weight(top + 0.031, sign=1.0)
        with setting({"drinking.set_down.use": True}):
            with self.assertRaisesRegex(MoveError, "STOPPED: .* back up the way down, \\d+ mm above"):
                actions.put_down(robot, arm, grip)

    def test_landed_lower_the_handle_kept_lower(self):
        robot, truth, top, out, zs = self._put(-0.012, stop_after="release")
        h = Handle.from_json(config.session()["handle"])
        self.assertAlmostEqual(h.p[2] - truth.p[2], -0.014, delta=0.003)
        self.assertAlmostEqual(tool_z(robot), h.p[2] - truth.p[2] + top - 0.006, delta=0.002)

    def test_no_table_is_a_miss_still_held(self):
        with self.assertRaisesRegex(MoveError, "nothing took the cup's weight by 35 mm under .* still held"):
            self._put(-0.10)
        self.assertTrue(config.session()["holding"])
        self.assertEqual(grip.calls, [CLOSED, 0.0])

    def test_met_above_the_window_is_a_miss(self):
        with self.assertRaisesRegex(MoveError, "set the cup down slowly STOPPED: met something"):
            self._put(0.050)
        self.assertTrue(config.session()["holding"])

    def test_met_high_on_the_fast_way_down_is_a_miss(self):
        with self.assertRaisesRegex(MoveError, "set the cup down STOPPED: .* on the way down, \\d+ mm above where it "
                                               "should land"):
            self._put(0.090)
        self.assertTrue(config.session()["holding"])

    def test_the_drift_of_the_long_way_down_is_not_the_table(self):
        """Snorlax's ~0.1 N per mm of travel, up the way down (as the table would push): 16 N over the ~160 mm from
        the lift's top -- the fixed zero of set_down.use alone trips on it high; set_down.touch's moving baselines
        (fast: 0.05-0.1 s, slow: 0.2-0.5 s) land on the table. In real time (the fake paced at 100 Hz)."""
        def drifting(robot, top, land):
            z0 = tool_z(robot)
            robot.effort_fn = lambda t: np.zeros(7)
            table = weight(top + land, sign=1.0)
            return lambda r: table(r) + np.r_[0, 0, 100.0 * (z0 - tool_z(r)), 0, 0, 0]
        sc, robot, arm, truth = picked()
        top = grasp_poses(Handle.from_json(config.session()["handle"]))["inside_top"][0][2]
        robot.wrench_fn = drifting(robot, top, 0.020)
        with setting({"drinking.set_down.use": True}):
            with self.assertRaisesRegex(MoveError, "set the cup down STOPPED: .* back up the way down, \\d+ mm above"):
                actions.put_down(robot, arm, grip)
        sc, robot, arm, truth = picked()
        robot.wrench_fn = drifting(robot, top, 0.020)
        with setting({"drinking.set_down.touch": True}):
            actions.put_down(robot, arm, grip, stop_after="release")
        self.assertAlmostEqual(config.session()["landed"]["landed_m"], 0.020 - 0.002, delta=0.004)

    def test_with_the_bar_and_the_hang_from_the_pick(self):
        sc, robot, arm = fresh()
        truth = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        top = grasp_poses(truth)["inside_top"][0][2]
        robot.wrench_fn = weight(top + BAR)
        on = {"drinking.touch_bar.use": True, "drinking.set_down.use": True, "drinking.set_down.touch": True}
        with setting(on):
            actions.pick_up(robot, arm, grip, stop_after="hold")
            robot.wrench_fn = weight(top + BAR + HANG)
            actions.pick_up(robot, arm, grip, start_at="lift")
            s = config.session()
            robot.wrench_fn = weight(top + BAR + HANG + 0.002, sign=1.0)   # the same table: where it was carried
            with self.assertLogs("rammp", "INFO") as logs:
                actions.put_down(robot, arm, grip, stop_after="release")
        off = config.session()["landed"]["off_m"]
        self.assertLess(abs(off), 0.004, logs.output)
        self.assertTrue(any("the cup landed" in m and "from where its hang puts it" in m for m in logs.output))
        h0, h1 = Handle.from_json(s["handle"]), Handle.from_json(config.session()["handle"])
        self.assertAlmostEqual(h1.p[2], h0.p[2], delta=0.004)


class Correction(unittest.TestCase):
    def test_turned_and_moved_where_it_is_set_down(self):
        sc, robot, arm, truth = picked()
        truth = Handle.from_json(config.session()["handle"])
        with setting({"drinking.set_down.yaw_back_deg": 10.0, "drinking.set_down.offset_m": [0.01, -0.02]}):
            actions.put_down(robot, arm, grip, stop_after="release")
        h = Handle.from_json(config.session()["handle"])
        self.assertTrue(np.allclose(h.p - truth.p, [0.01, -0.02, 0.0], atol=1e-6))
        c, s = np.cos(np.radians(10.0)), np.sin(np.radians(10.0))
        self.assertTrue(np.allclose(h.R, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ truth.R, atol=1e-5))
        T, R = arm.tool()
        self.assertLess(float(np.linalg.norm(T - grasp_poses(h)["inside_top"][0])), 0.002)

    def test_zero_is_the_handle_itself(self):
        h = Handle(np.zeros(3), np.eye(3))
        self.assertIs(actions.corrected(h), h)


class Release(unittest.TestCase):
    def test_slower_and_partly_closed(self):
        sc, robot, arm, truth = picked()
        speeds = []
        calls = grip.calls

        def slow(position, speed=None, force=None):
            speeds.append(speed)
            return grip(position, speed, force)
        slow.calls = calls
        with setting({"drinking.grasp.release_position": 0.6, "drinking.grasp.release_speed": 0.05}):
            actions.put_down(robot, arm, slow, stop_after="release")
        self.assertEqual((grip.calls[-1], speeds[-1]), (0.6, 0.05))


class LiftWeight(unittest.TestCase):
    def _lift(self, fn, extra):
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, grip, stop_after="hold")
        stood = grasp_poses(Handle.from_json(config.session()["handle"]))["inside_top"][0][2]
        robot.wrench_fn = lambda r: fn(r, stood)
        with setting({"drinking.lift_check.use": True, **extra}):
            return actions.pick_up(robot, arm, grip, start_at="lift")

    def test_the_threshold_from_the_cups_weight(self):
        heavy = lambda r, stood: noise() + (CUP_N if tool_z(r) > stood + 0.01 else 0)    # 7 N
        with self.assertRaisesRegex(MoveError, "did not rise with the fingers: 7.\\d N more down .* at least 10.0"):
            self._lift(heavy, {"drinking.mug.weight_n": 20.0})
        self.assertTrue(self._lift(heavy, {"drinking.mug.weight_n": 8.0})["holding"])    # (4 N of 7)

    def test_the_fingers_push_letting_go_is_not_the_cups_weight(self):
        """The twin: the opened fingers push the tool up 1.4 N on the handle; rising, the push lets go -- a change down
        on the tool, as the cup's weight. Read at the hold's pose before and after they open (no pose drift), the
        threshold is raised over it: an empty lift (1.8 N of push here, over min_n 1.5) is still a miss."""
        pushing = [False]

        def opening(position, speed=None, force=None):
            grip.calls.append(position)
            pushing[0] = position == 0.0
            return 0.5 if position == 0.0 else 1.0
        sc, robot, arm = fresh()
        z = [None]

        def felt(r):
            if not pushing[0]:
                return noise()
            z[0] = z[0] or tool_z(r)
            return noise() + np.r_[0, 0, 1.8 if tool_z(r) < z[0] + 0.003 else 0.0, 0, 0, 0]
        robot.wrench_fn = felt
        with setting({"drinking.lift_check.use": True, "drinking.lift_check.still": False}):   # (the touch's way: the
            with self.assertLogs("rammp", "INFO") as logs:                                    # still way, LiftStill)
                with self.assertRaisesRegex(MoveError, "the cup did not rise with the fingers: its weight \\(2.\\d N\\)"):
                    actions.pick_up(robot, arm, opening)
        self.assertAlmostEqual(config.session()["push_n"], 1.8, delta=0.2)
        self.assertTrue(any("over the opened fingers' push" in m for m in logs.output))

    def test_the_drift_of_a_long_lift_is_not_the_cups_weight(self):
        """Snorlax: the estimate drifts ~0.1 N per mm of travel. An empty lift with that drift (down on the tool, as a
        cup would pull) is not taken for the cup: the check is the change over a few mm at the lift's start, in real
        time (the fake paced at 100 Hz by its effort_fn)."""
        sc, robot, arm = fresh()
        actions.pick_up(robot, arm, grip, stop_after="hold")
        z0 = tool_z(robot)
        robot.effort_fn = lambda t: np.zeros(7)
        robot.wrench_fn = lambda r: noise() + np.r_[0, 0, -100.0 * (tool_z(r) - z0), 0, 0, 0]
        with setting({"drinking.lift_check.use": True, "drinking.lift_check.still": False}):   # (the touch's way)
            with self.assertRaisesRegex(MoveError, "the cup did not rise with the fingers"):
                actions.pick_up(robot, arm, grip, start_at="lift")


class ZFromTable(unittest.TestCase):
    def test_moved_up_its_face_to_the_table(self):
        from rammp_drinking.handle import on_table
        a = np.radians(10.0)                        # its x 10 deg off vertical, toward +x
        R = np.array([[np.sin(a), 0, np.cos(a)], [0, 1, 0], [np.cos(a), 0, -np.sin(a)]])
        h = Handle(np.array([0.7, 0.0, 0.20]), R)
        with setting({"drinking.table.height_m": None, "workspace.table_height_m": 0.10}):
            h2 = on_table(h)
        self.assertAlmostEqual(h2.p[2], 0.10 + 0.05, places=9)
        d = h2.p - h.p
        self.assertAlmostEqual(float(np.linalg.norm(np.cross(d, R[:, 0]))), 0.0, places=9)   # along its own x
        self.assertTrue(np.allclose(h2.R, R))

    def test_refused_without_the_tables_height(self):
        from rammp_drinking.handle import on_table
        with setting({"drinking.table.height_m": None, "workspace.table_height_m": None}):
            with self.assertRaisesRegex(RuntimeError, "z_from_table needs the table's height"):
                on_table(Handle(np.zeros(3), np.eye(3)[:, [2, 1, 0]]))


class HoldSettle(unittest.TestCase):
    def test_fingers_creeping_open_are_a_miss(self):
        """The twin's pick: the gripper's loop ended at 0.64 while the cup pivoted and crept them open (to 0.59 over
        9 s, then 0): judged where they come to rest -- still moving at hold_settle.timeout_s, a miss, backed out."""
        import time
        t0 = [None]

        def creeping(position, speed=None, force=None):
            grip.calls.append(position)
            t0[0] = time.time() if position == 0.0 else None
            return 0.64 if position == 0.0 else 1.0
        creeping.position = lambda: 0.64 - 0.05 * (time.time() - t0[0]) if t0[0] else 1.0
        sc, robot, arm = fresh()
        with setting({"drinking.grasp.hold_settle.timeout_s": 1.0}):
            with self.assertRaisesRegex(MoveError, "missed the handle: the fingers still moving 1.0 s after they first "
                                                   "stopped \\(0.64, now 0.5\\d\\)"):
                actions.pick_up(robot, arm, creeping)
        self.assertEqual(grip.calls[-1], CLOSED)
        self.assertFalse(config.session().get("holding"))

    def test_fingers_at_rest_on_the_handle_hold(self):
        def held(position, speed=None, force=None):
            grip.calls.append(position)
            return 0.5 if position == 0.0 else 1.0
        held.position = lambda: 0.5
        sc, robot, arm = fresh()
        self.assertTrue(actions.pick_up(robot, arm, held)["holding"])


class HeldCheck(unittest.TestCase):
    """drinking.grasp.held_check (on by default): the fingers' reading against the hold value kept at the pick. The
    twin: front-edge seats let the cup slip off 1.5 s into the lift, the fingers at 0.02, and pick_up_drink SUCCEEDED;
    six put-downs after a slipped or dropped cup pressed the fingers into the cup under them."""

    def _grip(self, reading):
        def g(position, speed=None, force=None):
            grip.calls.append(position)
            return reading[0] if position == 0.0 else 1.0
        g.position = lambda: reading[0]
        g.calls = grip.calls
        return g

    def _picked(self, reading):
        sc, robot, arm = fresh()
        g = self._grip(reading)
        with setting({"drinking.grasp.seat.use": False}):     # (the twin's 0.74 hold: not the demo cup's seat band)
            actions.pick_up(robot, arm, g, stop_after="hold")
        self.assertAlmostEqual(config.session()["held_at"], 0.74)
        return robot, arm, g

    def test_the_fingers_open_at_the_end_of_the_lift_fail_the_pick(self):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        execute = robot.execute

        def slips(*a, **k):                                   # the cup slips off as the lift goes: the fingers open
            out = execute(*a, **k)
            reading[0] = 0.02
            return out
        robot.execute = slips
        with self.assertRaisesRegex(actions.CupLost, "at the end of the lift: the fingers are at 0.0200, held at 0.7400 "
                                                     ".*open, nothing between them"):
            actions.pick_up(robot, arm, g, start_at="lift")
        s = config.session()
        self.assertFalse(s["holding"])
        self.assertEqual(s["lost"]["where"], "at the end of the lift")
        self.assertNotIn("to_hold", s)                         # (never carried to drink_hold)

    def test_the_fingers_moved_past_tol_fail_the_pick_still_held(self):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        reading[0] = 0.68
        with self.assertRaisesRegex(actions.CupLost, "the fingers are at 0.6800, held at 0.7400 .*slipping"):
            actions.pick_up(robot, arm, g, start_at="lift")
        self.assertTrue(config.session()["holding"])

    def test_the_fingers_where_the_hold_left_them_go_on(self):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        reading[0] = 0.74 - 0.0088                             # (one count: within tol)
        self.assertTrue(actions.pick_up(robot, arm, g, start_at="lift")["holding"])

    def test_off_is_as_before(self):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        reading[0] = 0.02
        with setting({"drinking.grasp.held_check.use": False}):
            self.assertTrue(actions.pick_up(robot, arm, g, start_at="lift")["holding"])

    def test_before_the_swing_to_the_user(self):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        actions.pick_up(robot, arm, g, start_at="lift")
        reading[0] = 0.02
        n = len(robot.moves)
        with self.assertRaisesRegex(actions.CupLost, "before the swing to the user: .* nothing taken to the user"):
            actions.give_sip(robot, arm, FakeFace(robot), fingers=g.position)
        self.assertEqual(len(robot.moves), n)

    def _put_down(self, at):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        actions.pick_up(robot, arm, g, start_at="lift")
        reading[0] = at
        n, T0 = len(robot.moves), arm.tool()[0]
        with self.assertRaises(actions.CupLost) as e:
            actions.put_down(robot, arm, g)
        self.assertEqual(len(robot.moves), n)                  # nothing moved toward the table
        self.assertLess(float(np.linalg.norm(arm.tool()[0] - T0)), 1e-6)
        self.assertFalse(config.session()["holding"])          # (pick_up_drink may run again)
        self.assertEqual(g.calls[-1], 0.0)                     # (the fingers not commanded)
        return str(e.exception)

    def test_the_put_down_refused_with_the_fingers_open(self):
        msg = self._put_down(0.02)
        self.assertRegex(msg, "before the set-down: .* REFUSED, nothing moved toward the table.* not in the fingers "
                              "\\(open\\).* run pick_up_drink again")

    def test_the_put_down_refused_with_the_fingers_drifted_past_tol(self):
        msg = self._put_down(0.67)
        self.assertRegex(msg, "held at 0.7400 .* slipping in the fingers.* run pick_up_drink again")

    def test_the_put_down_check_off_is_as_before(self):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        actions.pick_up(robot, arm, g, start_at="lift")
        reading[0] = 0.02
        with setting({"drinking.grasp.held_check.put_down": False}):
            self.assertTrue(actions.put_down(robot, arm, g)["put_down"])


class ReleaseCheck(unittest.TestCase):
    """drinking.release_check: backed out after the set-down, the force against the empty fingers' at the same place
    before the pick -- the cup still hanging on them is caught (the twin: put_down true with the cup on the fingers)."""

    def _cycle(self, hangs: bool):
        sc, robot, arm = fresh()
        robot.wrench_fn = lambda r: noise()
        with setting({"drinking.release_check.use": True}):
            actions.pick_up(robot, arm, grip)
            self.assertIn("empty_pre_f", config.session())
            if hangs:
                robot.wrench_fn = lambda r: noise() + CUP_N
            return actions.put_down(robot, arm, grip)

    def test_let_go(self):
        self.assertTrue(self._cycle(False)["put_down"])

    def test_still_hanging_is_stopped_in_front_of_the_handle(self):
        with self.assertRaisesRegex(MoveError, "the cup still on the fingers\\? [67].\\d N .*\\(at most 1.0\\)"):
            self._cycle(True)


class EngineRecord(unittest.TestCase):
    def test_the_node_keeps_a_run_record_named_as_the_clis(self):
        """The node's actions open the run record (record.enabled), named drink_<the CLI's command>: rammp kit eval
        drink reads them. The engine library, its UI and its messages stubbed (not in the offline image)."""
        import sys
        import types
        from rammp_feeding import record
        from rammp_feeding.config import runs_dir
        from rammp_feeding.kit_eval import DRINK_RUNS

        class Engine:
            def __init__(self, engine_id):
                self.mock, self.arm, self._group, self._reset, self._assigned_token = False, None, None, None, b""

            def declare_parameter(self, name, default):
                return types.SimpleNamespace(value=default)

            def create_publisher(self, *a):
                return None

        class UI:
            user_stopped = False

            def __init__(self, *a, **k):
                pass

            def motion(self, msg, fn, **k):
                return fn()

            def moving(self, *a):
                pass

            def error(self, *a):
                pass

            def done(self, *a, **k):
                pass
        stubs = {"capability_engine": types.SimpleNamespace(Action=lambda *a, **k: types.SimpleNamespace(
                     action_id=a[0], label=a[1]), Cancelled=Exception, CapabilityEngine=Engine, EngineError=Exception,
                     run=None),
                 "capability_ui": types.SimpleNamespace(RunUI=UI, cancel_own_run=None),
                 "rammp_orchestrator_interfaces": types.ModuleType("rammp_orchestrator_interfaces"),
                 "rammp_orchestrator_interfaces.msg": types.SimpleNamespace(ActionAvailability=None),
                 "std_msgs": types.ModuleType("std_msgs"), "std_msgs.msg": types.SimpleNamespace(Empty=None)}
        saved = {k: sys.modules.get(k) for k in [*stubs, "rammp_drinking.engine"]}
        sys.modules.update(stubs)
        sys.modules.pop("rammp_drinking.engine", None)
        env = dict(__import__("os").environ)
        try:
            from rammp_drinking import engine
            e = engine.Drinking.__new__(engine.Drinking)
            Engine.__init__(e, "drinking")
            e._face, e._mock_holding = None, False
            config.save_session({})
            sc = CupScene()
            robot = CupRobot(sc, captured("home"))
            robot.close = lambda: None
            e._robot = lambda check: robot
            e._grip = grip
            grip.calls = []
            ctx = types.SimpleNamespace(cancelled=lambda: False, checkpoint=lambda: None, progress=lambda *a, **k: None)
            before = set(runs_dir().glob("*_drink_pick")) if runs_dir().exists() else set()
            with setting({"record.enabled": True}):
                self.assertTrue(e.execute("pick_up_drink", {}, ctx)["holding"])
            new = set(runs_dir().glob("*_drink_pick")) - before
            self.assertEqual(len(new), 1)
            self.assertTrue((new.pop() / "log.txt").is_file())
            self.assertIsNone(record._dir["session"])                 # (closed: the next action starts its own)
            self.assertTrue(all("drink_" + n in DRINK_RUNS for n in engine.RUN_NAMES.values()))
        finally:
            for k, v in saved.items():
                sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)
            __import__("os").environ.clear()
            __import__("os").environ.update(env)
            config.save_session({})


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
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.5, "delivery.back_off_settle_s": 0.5}):
            with self.assertRaisesRegex(MoveError, "back to drink_deliver STOPPED: the drink is held .* stays here"):
                actions.give_sip(robot, arm, FakeFace(robot))

    def test_a_push_at_the_mouth_stops_the_sip_and_the_cup_comes_back(self):
        """drinking.sip_guard: the approach's guard kept on through the 5 s at the mouth, against its zero there -- a
        3 N push back along the straw (the tool's z) stops the sip and the cup is taken back to drink_hold."""
        sc, robot, arm, truth = picked()
        mouth = np.asarray(sc.mouth, float)
        tip = np.asarray(cfg.drinking.mug.tip_in_tool_m, float)
        still = [0]

        def felt(r):
            T, R = r.kin.fk(r.joints())
            return CUP_N + noise() + (np.r_[-3.0 * R[:, 2], 0, 0, 0] if still[0] > 5 else 0)
        check = robot.check

        def counted():                                         # the arm still at the mouth: the sip's own polling
            T, R = arm.tool()
            if robot.traj.done() and np.linalg.norm(T + R @ tip - mouth) < float(cfg.delivery.stop_m) + 0.01:
                still[0] += 1
            check()
        robot.wrench_fn, robot.check = felt, counted
        with setting({"delivery.guard_approach": True}):
            with self.assertRaisesRegex(MoveError, "the sip STOPPED: .*taking the cup back"):
                actions.give_sip(robot, arm, FakeFace(robot))
        (T, R), (Tc, Rc) = arm.tool(), arm.tool(captured("drink_hold"))
        self.assertLess(float(np.linalg.norm(T - Tc)), 0.003)                     # taken back to drink_hold

    def test_the_sip_guard_on_a_quiet_sip(self):
        sc, robot, arm, truth = picked()
        robot.wrench_fn = lambda r: CUP_N + noise()
        with setting({"delivery.guard_approach": True}):
            self.assertEqual(actions.give_sip(robot, arm, FakeFace(robot)), 0)
        self.assertGreater(robot.ee_reads, 0)
        with setting({"delivery.guard_approach": True, "drinking.sip_guard.use": False}):
            self.assertFalse(actions.sip_guarded())


class UserBoxes(unittest.TestCase):
    def _mouth(self, m, age_s):
        import json
        p = config.state_dir() / "last_mouth.json"
        p.write_text(json.dumps(dict(mouth=[float(v) for v in m], t=__import__("time").time() - age_s)))
        return p

    def test_the_swing_plans_with_the_last_mouth_and_drops_it_after(self):
        from rammp_drinking import mug
        from rammp_feeding import scene
        sc, robot, arm, truth = picked()
        p = self._mouth(sc.mouth, 60.0)
        seen = []
        travel = arm.travel

        def watched(goal, label, *a, **kw):
            seen.append((label, [b["name"] for b in mug.user_boxes()]))
            return travel(goal, label, *a, **kw)
        arm.travel = watched
        try:
            self.assertEqual(actions.give_sip(robot, arm, FakeFace(robot)), 0)
        finally:
            p.unlink()
        self.assertEqual(seen[0], ("to drink_deliver", ["user_head", "user_torso"]))
        self.assertIsNone(scene.user_mouth())                                       # dropped as the sip ended
        Te, Re = arm.tool(captured("drink_deliver"))
        head = scene.user_obstacles(sc.mouth, np.asarray(sc.mouth) - (Te + Re @ np.asarray(cfg.drinking.mug.tip_in_tool_m)))[0]
        self.assertTrue(np.linalg.norm(np.asarray(head["position"]) - np.asarray(sc.mouth)) < 0.15)

    def test_an_old_mouth_is_not_used(self):
        from rammp_feeding import scene
        sc, robot, arm, truth = picked()
        p = self._mouth(sc.mouth, 1e6)
        try:
            self.assertFalse(actions.user_boxes_from_last_mouth(arm))
        finally:
            p.unlink()
        self.assertIsNone(scene.user_mouth())


if __name__ == "__main__":
    unittest.main()
