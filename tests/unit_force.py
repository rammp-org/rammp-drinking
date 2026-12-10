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
feeding_config._set(cfg, "drinking.sip_s", 0.6)
CUP_N = np.array([0.0, 0.0, -7.0, 0.0, 0.0, 0.0])      # a full cup's weight as the driver reads it (no payload model)
ALL = {"delivery.guard_approach": True, "delivery.guard_back_off": True, "delivery.sensitive_contact": True,
       "drinking.set_down.use": True}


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
        for k in list(ALL) + ["drinking.set_down.use", "drinking.handle.z_from_table"]:
            self.assertFalse(cfg.get(k, False), k)
        with setting({"drinking.grasp.insert_guard_n": None}):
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
        self.assertEqual(grip.calls, [CLOSED, 0.0])                     # (never let go)

    def test_against_something_beside_it_is_a_miss(self):
        with self.assertRaisesRegex(MoveError, "set the cup down STOPPED: .* across the way down"):
            self._put_down(0.010, across=True)
        self.assertTrue(config.session()["holding"])


def fresh():
    config.save_session({})
    sc = CupScene()
    robot = CupRobot(sc, captured("home"))
    grip.calls = []
    return sc, robot, Arm(robot, kin=robot.kin, held=Gripper())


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
        with setting({"drinking.grasp.hold_settle.timeout_s": 0.3, "drinking.grasp.hold_settle.window_s": 0.3}):
            with self.assertRaisesRegex(MoveError, "missed the handle: the fingers still moving 0.3 s after they first "
                                                   "stopped \\(0.64, now 0.6\\d\\)"):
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

    def test_the_put_down_clears_stale_hold_with_the_fingers_open(self):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        actions.pick_up(robot, arm, g, start_at="lift")
        reading[0] = 0.02
        n, T0 = len(robot.moves), arm.tool()[0]
        res = actions.put_down(robot, arm, g)
        self.assertEqual(res, {"put_down": True, "already_down": True})
        self.assertEqual(len(robot.moves), n)                  # nothing moved toward the table
        self.assertLess(float(np.linalg.norm(arm.tool()[0] - T0)), 1e-6)
        self.assertFalse(config.session()["holding"])          # (pick_up_drink may run again)
        self.assertEqual(g.calls[-1], 0.0)                     # (the fingers not commanded)

    def test_the_put_down_refused_with_the_fingers_drifted_past_tol(self):
        msg = self._put_down(0.67)
        self.assertRegex(msg, "held at 0.7400 .* slipping in the fingers.* run pick_up_drink again")

    def test_the_put_down_check_off_is_as_before(self):
        reading = [0.74]
        robot, arm, g = self._picked(reading)
        actions.pick_up(robot, arm, g, start_at="lift")
        reading[0] = 0.67
        with setting({"drinking.grasp.held_check.put_down": False}):
            self.assertTrue(actions.put_down(robot, arm, g)["put_down"])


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
        with setting(ALL):
            self.assertEqual(actions.give_sip(robot, arm, FakeFace(robot)), 0)
            out = actions.put_down(robot, arm, grip)
        self.assertTrue(out["put_down"])
        self.assertEqual(robot.contact_profiles, ["sensitive", "default"] * 2)   # the approach, the sip

    def test_the_approach_meets_the_user_backs_off_and_comes_back(self):
        sc, robot, arm, truth = picked()
        mouth = np.asarray(sc.mouth, float)
        tip = np.asarray(cfg.drinking.mug.tip_in_tool_m, float)

        hit_m = float(cfg.delivery.stop_m) + 0.05

        def felt(r):                                           # contact 5 cm before stop_m: 6 N back
            T, R = r.kin.fk(r.joints())
            return CUP_N + noise() + (np.r_[0, 0, 6.0, 0, 0, 0] if np.linalg.norm(T + R @ tip - mouth) < hit_m else 0)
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
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.15, "delivery.back_off_settle_s": 0.25}):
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
            return CUP_N + noise() + (np.r_[-5.0 * R[:, 2], 0, 0, 0] if still[0] > 2 else 0)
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
