"""The look at the cup computed from the tapped cup (drinking.gaze_from_selection: rammp_drinking/gaze.py, actions._to_gaze,
rammp_feeding.selection), against the fake robot (tests/cup_robot.py), with world-state snapshots shaped as the
orchestrator sends them (rammp-orchestrator's ObjectRecord) and Snorlax's scene camera mount (static_tf 2026-12-02):
  - on, a fresh tapped cup moved 12 cm from where drink_gaze looks: the arm goes to the computed look (the tool at the aim
    + offset_m in drink_gaze's orientation), the handle found as well as from drink_gaze, the session says which and how
    far the handle is from the tracker's cup
  - on by default (0.2.24); off: drink_gaze, said in the log and on the screen (2026-12-08 trial 21: nothing said)
  - each doubt is drink_gaze in the same action, with why: a stale tapped cup with no fresh one near (its re-born id near
    is taken), a wrong class, a missing id, no snapshot, an old snapshot, no IK, the planner's refusal
  - 2026-12-08 (0.2.27): a cup 408 mm from where drink_gaze looks is looked at, not drink_gaze; a retry 24 s after the
    tap reads the world state now (a re-born id where the cup is now); no handle from the computed look is more looks
    round the tracked cup (higher, then either side) before drink_gaze, said, and drink_gaze last said as the cup not
    found where it was tapped; a cup out of the pick's reach is refused before anything moves, with which way to move it;
    the handle finder reports its best mask's reason, not the last mask's
(FEEDING_SRC=../rammp-feeding python3 tests/unit_gaze.py)"""

from __future__ import annotations

import time
import unittest
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import actions, config, gaze  # noqa: E402
from rammp_drinking.config import captured  # noqa: E402
from rammp_drinking.handle import Handle  # noqa: E402
from rammp_drinking.mug import Gripper  # noqa: E402
from cup_robot import TABLE_Z, CupRobot, CupScene  # noqa: E402
from rammp_feeding import selection  # noqa: E402
from rammp_feeding.arm import Arm, PlanError  # noqa: E402
from rammp_feeding.geometry import quat_matrix  # noqa: E402
from rammp_feeding import config as feeding_config  # noqa: E402
from contextlib import contextmanager  # noqa: E402


@contextmanager
def setting(values: dict):
    """Config keys set for a block, put back after (rammp_feeding's tests/unit_motion.py's)."""
    cfg = feeding_config.cfg
    old = {k: cfg.get(k, KeyError) for k in values}
    for k, v in values.items():
        feeding_config._set(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            feeding_config._set(cfg, k, v) if v is not KeyError else None

FRAME = "scene_camera_color_optical_frame"
M = np.eye(4)
M[:3, :3], M[:3, 3] = quat_matrix([0.0215, 0.0612, 0.1964, 0.9784]), [0.1946, -0.6378, 0.3914]
O = np.eye(4)
O[:3, :3] = quat_matrix([-0.5, 0.5, -0.5, 0.5])
T_BASE = M @ O                                             # arm_mount <- the scene camera's optical frame (Snorlax)
HANDLE = (0.80, 0.07, TABLE_Z + 0.05)                     # the cup 12 cm left of where the fixture's drink_gaze looks
AXIS = 0.06                                               # fixture.MUG's handle_to_axis_m: the axis behind the face
SIZE = (0.09, 0.09, 0.12)


def cup_xy(handle=HANDLE):
    return np.array(handle[:2]) + AXIS * np.array([1.0, 0.0])       # (the face looks at the arm, -x: the axis behind)


def record(iid, xy, seen=0.3, cls="drink cup", at=None, bias=0.5):
    """The tracker's box of a cup whose axis is at xy, as the orchestrator records it (in FRAME, its centre toward the
    scene camera by its front-surface bias, 5 cm high)."""
    at = time.time() if at is None else at
    r = 0.25 * (SIZE[0] + SIZE[1])
    away = np.subtract(xy, T_BASE[:2, 3])
    c = np.r_[np.asarray(xy) - bias * r * away / np.linalg.norm(away), TABLE_Z + 0.06 + 0.05]
    p = np.linalg.inv(T_BASE) @ np.r_[c, 1.0]
    return dict(instance_id=iid, perception_class=cls, pose_frame_id=FRAME, last_seen=at - seen,
                last_pose=dict(x=p[0], y=p[1], z=p[2], qx=0.0, qy=0.0, qz=0.0, qw=1.0),
                last_size=dict(zip("xyz", SIZE)), location="", opened=None, box=[0.0] * 4, stream_id="")


def keep(tapped, *recs):
    selection.keep(tapped, dict(gripper={"holding": None}, objects={r["instance_id"]: r for r in recs}))


class Gaze(unittest.TestCase):
    def setUp(self):
        selection.forget()
        self.addCleanup(selection.forget)
        config.save_session({})
        self.on = lambda: setting({"drinking.gaze_from_selection.use": True})
        self.aim_z = mock.patch.object(gaze, "_aim_z", lambda: TABLE_Z + 0.05)   # (the fixture sets no table height)
        self.aim_z.start()
        self.addCleanup(self.aim_z.stop)

    def robot(self, handle=HANDLE):
        sc = CupScene(handle_p=handle)
        robot = CupRobot(sc, captured("home"))
        robot.transform = lambda target, source, wait_s=3.0: T_BASE
        arm = Arm(robot, kin=robot.kin, held=Gripper())
        return sc, robot, arm

    def pick(self, robot, arm):
        with self.assertLogs("rammp", "INFO") as logs:
            actions.pick_up(robot, arm, lambda *a, **k: 0.5 if a[0] == 0.0 else 1.0, stop_after="find")
        return config.session(), "\n".join(logs.output)

    def test_on_the_look_is_computed_and_the_handle_found_from_it(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        travelled = []
        real = arm.travel
        arm.travel = lambda goal, label, **k: (travelled.append((list(goal), label)), real(goal, label, **k))[1]
        with self.on():
            s, out = self.pick(robot, arm)
        self.assertEqual(s["gaze"]["source"], "selection", out)
        self.assertEqual(travelled[0][1], "to look at the tapped cup")
        T, R = arm.tool(travelled[0][0])
        _, Rg = arm.tool(captured("drink_gaze"))
        np.testing.assert_allclose(T, np.r_[cup_xy(), TABLE_Z + 0.05] + gaze.offset(), atol=0.003)
        self.assertLess(np.abs(R - Rg).max(), 0.01)                              # (drink_gaze's orientation)
        h = Handle.from_json(s["handle"])
        self.assertLess(np.linalg.norm(h.p - HANDLE), 0.006)
        self.assertRegex(out, r"the look at the cup from the tapped cup \(the tapped drink_cup_1, seen 0\.3 s")
        self.assertRegex(out, r"the handle (5\d|6\d) mm from the tracker's cup \(drink_cup_1\); the handle is 60 mm off")
        self.assertAlmostEqual(s["gaze"]["handle_from_cup_m"], AXIS, delta=0.01)

    def test_on_by_default(self):
        self.assertTrue(gaze.on())                         # (0.2.24: the tracker's place first, drink_gaze the fallback)

    def test_off_drink_gaze_said_in_the_log_and_on_the_screen(self):
        # 2026-12-08 trial 21: the switch absent from the site, off, every pick to drink_gaze with nothing said
        sc, robot, arm = self.robot()
        keep("drink_cup_8091", record("drink_cup_8091", cup_xy()))
        said = []
        with setting({"drinking.gaze_from_selection.use": False}), self.assertLogs("rammp", "INFO") as logs:
            actions.pick_up(robot, arm, lambda *a, **k: 0.5 if a[0] == 0.0 else 1.0,
                            step=lambda n, f, m: said.append(m), stop_after="find")
        s, out = config.session(), "\n".join(logs.output)
        self.assertEqual(s["gaze"], dict(source="captured", why="drinking.gaze_from_selection.use false"))
        self.assertIn("the look at the cup: the captured drink_gaze -- drinking.gaze_from_selection.use false (the "
                      "tapped drink_cup_8091 not looked up)", out)
        self.assertIn(actions.GAZE_FALLBACK_SAID, said)

    def test_no_usable_position_is_drink_gaze_on_the_screen_too(self):
        sc, robot, arm = self.robot()
        said = []
        with self.on(), self.assertLogs("rammp", "INFO") as logs:   # (no activate: nothing kept)
            actions.pick_up(robot, arm, lambda *a, **k: 0.5 if a[0] == 0.0 else 1.0,
                            step=lambda n, f, m: said.append(m), stop_after="find")
        self.assertEqual(config.session()["gaze"]["source"], "captured")
        self.assertIn("the captured drink_gaze -- no selection kept", "\n".join(logs.output))
        self.assertIn(actions.GAZE_FALLBACK_SAID, said)

    def test_from_the_tapped_cup_nothing_said_of_drink_gaze(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        said = []
        with self.on():
            actions.pick_up(robot, arm, lambda *a, **k: 0.5 if a[0] == 0.0 else 1.0,
                            step=lambda n, f, m: said.append(m), stop_after="find")
        self.assertEqual(config.session()["gaze"]["source"], "selection")
        self.assertNotIn(actions.GAZE_FALLBACK_SAID, said)

    def test_each_doubt_is_drink_gaze_in_the_same_action(self):
        cases = (
            (lambda: keep("drink_cup_1", record("drink_cup_1", cup_xy(), seen=30.0)), r"last seen 30\.0 s"),
            (lambda: keep("drink_cup_1", record("drink_cup_1", cup_xy(), seen=30.0),
                          record("drink_cup_9", cup_xy() + 0.3, seen=0.1)), r"nearest drink_cup_9 at"),
            (lambda: keep("food_container_1", record("food_container_1", cup_xy(), cls="food container")),
             r"'food container', not a cup or drink cup or mug"),
            (lambda: keep("drink_cup_2", record("drink_cup_1", cup_xy())), r"not in the orchestrator's world state"),
            (lambda: selection.forget(), r"no selection kept"),
        )
        for setup, why in cases:
            config.save_session({})
            sc, robot, arm = self.robot()
            setup()
            with self.on():
                s, out = self.pick(robot, arm)
            self.assertEqual(s["gaze"]["source"], "captured", why)
            self.assertRegex(s["gaze"]["why"], why)
            self.assertRegex(out, r"the look at the cup: the captured drink_gaze -- ")
            self.assertLess(np.linalg.norm(Handle.from_json(s["handle"]).p - HANDLE), 0.006)

    def test_a_reborn_id_near_the_tapped_ones_place_is_taken(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy(), seen=40.0), record("drink_cup_2", cup_xy() + 0.02, seen=0.1))
        with self.on():
            s, out = self.pick(robot, arm)
        self.assertEqual((s["gaze"]["source"], s["gaze"]["instance_id"]), ("selection", "drink_cup_2"))
        self.assertRegex(out, r"drink_cup_2, the fresh track nearest the tapped drink_cup_1")

    def test_an_old_snapshot_is_never_taken(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        k = selection._KEPT
        k["t"] -= 60.0
        k["world"]["objects"]["drink_cup_1"]["last_seen"] -= 60.0
        with self.on():
            s, _ = self.pick(robot, arm)
        self.assertRegex(s["gaze"]["why"], r"kept selection \(drink_cup_1\) is 60 s old")

    def test_no_ik_or_the_planners_refusal_for_a_tracked_cup_ends_there_drink_gaze_only_if_allowed(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        travelled = []
        arm.travel = lambda goal, label, **k: travelled.append(label)
        with self.on(), mock.patch.object(arm, "ik", lambda *a: None), mock.patch.object(gaze, "pickable",
                                                                                          lambda *a, **k: True):
            with self.assertRaises(actions.MoveError) as e:
                actions.pick_up(robot, arm, lambda *a, **k: 1.0, stop_after="find")
        self.assertRegex(str(e.exception), r"REFUSED, nothing moved: no view of the tapped cup the arm can reach \(no IK")
        self.assertEqual(travelled, [])
        config.save_session({})
        sc, robot, arm = self.robot()
        real = arm.travel

        def refuse(goal, label, **k):
            if label == "to look at the tapped cup":
                raise PlanError("the planner: no path (test)")
            return real(goal, label, **k)
        arm.travel = refuse
        with self.on():
            with self.assertRaises(PlanError):
                self.pick(robot, arm)
        config.save_session({})
        sc, robot, arm = self.robot()
        real = arm.travel                                                       # (refuse: this arm's own)
        arm.travel = refuse
        with self.on(), setting({"drinking.gaze_from_selection.captured_fallback": True}):
            s, out = self.pick(robot, arm)
        self.assertEqual(s["gaze"]["source"], "captured")
        self.assertRegex(s["gaze"]["why"], r"no path \(test\)")
        self.assertLess(np.linalg.norm(Handle.from_json(s["handle"]).p - HANDLE), 0.006)

    def test_no_handle_from_the_computed_look_is_a_look_round_the_tracked_cup_before_drink_gaze(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        real, calls, said, travelled = actions.find, [], [], []
        rt = arm.travel
        arm.travel = lambda goal, label, **k: (travelled.append(label), rt(goal, label, **k))[1]

        def find(robot, arm, out=None):
            calls.append(arm.tool()[0])
            if len(calls) == 1:
                raise RuntimeError("SAM3 found no handle (test)")
            return real(robot, arm, out)
        with self.on(), mock.patch.object(actions, "find", find), self.assertLogs("rammp", "INFO") as logs:
            actions.pick_up(robot, arm, lambda *a, **k: 0.5 if a[0] == 0.0 else 1.0,
                            step=lambda n, f, m: said.append(m), stop_after="find")
        s, out = config.session(), "\n".join(logs.output)
        self.assertEqual(len(calls), 2)
        self.assertEqual(travelled, ["to look at the tapped cup", "to look at the cup (higher)"])   # (not drink_gaze)
        aim = np.r_[cup_xy(), TABLE_Z + 0.05]
        np.testing.assert_allclose(calls[1], aim + float(gaze.RETRY["wider_scale"]) * gaze.offset(), atol=0.004)
        self.assertIn("Looking at the cup again from higher up", said)
        self.assertNotIn(actions.NOT_WHERE_TAPPED_SAID, said)
        self.assertEqual((s["gaze"]["source"], s["gaze"]["look"], s["gaze"]["looks"]), ("selection", "higher", 2))
        self.assertRegex(out, r"no handle from the look at the tapped cup .*looking again round the tracked cup")
        self.assertLess(np.linalg.norm(Handle.from_json(s["handle"]).p - HANDLE), 0.006)

    def test_no_handle_from_any_view_round_a_tracked_cup_ends_there_never_at_drink_gaze(self):
        # 2026-12-08, the owner: "it looks where I tap for a second then runs way to the left of the robot to where I
        # remember a hardcoded pose going" -- the jump to drink_gaze after no handle from the look at the tapped cup
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        said, travelled = [], []
        rt = arm.travel
        arm.travel = lambda goal, label, **k: (travelled.append(label), rt(goal, label, **k))[1]
        with self.on(), mock.patch.object(actions, "find", side_effect=RuntimeError("SAM3 found no handle (none)")):
            with self.assertRaises(RuntimeError) as e:
                actions.pick_up(robot, arm, lambda *a, **k: 1.0, step=lambda n, f, m: said.append(m),
                                stop_after="find")
        self.assertNotIn("to drink_gaze", travelled)
        self.assertEqual(travelled[0], "to look at the tapped cup")
        looks = [t for t in travelled if t.startswith("to look at the cup (")]
        self.assertTrue(1 <= len(looks) <= int(gaze.RETRY["looks"]), travelled)
        self.assertNotIn(actions.NOT_WHERE_TAPPED_SAID, said)
        self.assertNotIn(actions.GAZE_FALLBACK_SAID, said)
        n = 1 + len(looks)
        self.assertRegex(str(e.exception), r"no handle seen from %d views round the tapped cup \(drink_cup_1 at" % n)
        from rammp_drinking import ui_text
        text = ui_text.failure("cup_not_found", str(e.exception), moved=True, stage="find", error=e.exception)
        self.assertIn("I couldn't see the cup's handle from %d views around the cup you tapped." % n, text)
        self.assertIn("Source: camera / SAM3 segmentation", text)
        self.assertLess(np.linalg.norm(arm.tool()[0][:2] - cup_xy()), 0.45)     # (the arm still by the cup)

    def test_captured_fallback_on_drink_gaze_last_said_as_not_where_tapped(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        real, calls, said, travelled = actions.find, [], [], []
        rt = arm.travel
        arm.travel = lambda goal, label, **k: (travelled.append(label), rt(goal, label, **k))[1]

        def find(robot, arm, out=None):
            calls.append(arm.tool()[0])
            if len(calls) <= 4:
                raise RuntimeError("SAM3 found no handle (test %d)" % len(calls))
            return real(robot, arm, out)
        with self.on(), setting({"drinking.gaze_from_selection.captured_fallback": True}), \
                mock.patch.object(actions, "find", find):
            actions.pick_up(robot, arm, lambda *a, **k: 0.5 if a[0] == 0.0 else 1.0,
                            step=lambda n, f, m: said.append(m), stop_after="find")
        s = config.session()
        self.assertEqual(travelled[-1], "to drink_gaze")                       # (drink_gaze only after the looks)
        self.assertIn(actions.NOT_WHERE_TAPPED_SAID, said)
        self.assertLess(said.index("Looking at the cup again from higher up"), said.index(actions.NOT_WHERE_TAPPED_SAID))
        Tg, _ = arm.tool(captured("drink_gaze"))
        self.assertLess(np.linalg.norm(calls[-1] - Tg), 0.005)
        self.assertEqual(s["gaze"]["source"], "captured")
        self.assertRegex(s["gaze"]["fell_back"], r"no handle from \d view\(s\) round the tapped cup: the computed look: "
                                                 r"SAM3 found no handle \(test 1\)")

    def test_no_tracked_cup_and_no_handle_at_drink_gaze_names_the_tracker(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy(), seen=30.0))         # (stale, nothing fresh near)
        with self.on(), mock.patch.object(actions, "find", side_effect=RuntimeError("SAM3 found no handle (none)")):
            with self.assertRaises(RuntimeError) as e:
                actions.pick_up(robot, arm, lambda *a, **k: 1.0, stop_after="find")
        self.assertRegex(str(e.exception), r"the tracker gave no place for the tapped cup \(the tapped drink_cup_1 "
                                           r"was last seen 30\.0 s")
        from rammp_drinking import ui_text
        text = ui_text.failure("cup_not_found", str(e.exception), stage="find", error=e.exception)
        self.assertIn("Source: orchestrator / object tracker", text)
        self.assertIn("the object tracker had no place for it", text)

    # ---------------------------------------------------------------- 2026-12-08's numbers
    def test_a_cup_408_mm_from_where_drink_gaze_looks_is_looked_at(self):
        # 2026-12-08: drink_cup_15973 at (0.516, 0.059), 408 mm from where drink_gaze looks (0.573, 0.463): drink_gaze
        # was taken ("more than 300"), the arm looked 40 cm to the left of the tapped cup. Here: 408 mm the same way.
        sc0, robot0, arm0 = self.robot()
        ref = gaze.captured_aim(arm0)[:2]
        d = np.array([-0.057, -0.404])                                         # (0.516 - 0.573, 0.059 - 0.463)
        handle = (*(ref + d - np.array([AXIS, 0.0])), HANDLE[2])
        sc, robot, arm = self.robot(handle)
        keep("drink_cup_15973", record("drink_cup_15973", cup_xy(handle)))
        travelled = []
        real = arm.travel
        arm.travel = lambda goal, label, **k: (travelled.append((list(goal), label)), real(goal, label, **k))[1]
        with self.on():
            s, out = self.pick(robot, arm)
        self.assertAlmostEqual(np.hypot(*(cup_xy(handle) - ref)), 0.408, delta=0.001)
        self.assertEqual(s["gaze"]["source"], "selection", out)
        self.assertEqual(travelled[0][1], "to look at the tapped cup")
        self.assertNotIn("to drink_gaze", [t[1] for t in travelled])
        np.testing.assert_allclose(arm.tool(travelled[0][0])[0], np.r_[cup_xy(handle), TABLE_Z + 0.05] + gaze.offset(),
                                   atol=0.003)
        self.assertRegex(out, r"aimed at .*, 408 mm from where drink_gaze looks")
        self.assertLess(np.linalg.norm(Handle.from_json(s["handle"]).p - np.asarray(handle)), 0.006)

    def test_a_retry_24_s_after_the_tap_reads_the_world_state_now(self):
        # 2026-12-08: "the kept selection (drink_cup_15973) is 24 s old, more than 20: no activate before this goal" --
        # a retry in the same goal. Now: the tap belongs to the goal; the cup's place is read afresh (its id re-born).
        sc, robot, arm = self.robot()
        keep("drink_cup_15973", record("drink_cup_15973", cup_xy() + np.array([0.0, 0.05])))
        selection._KEPT["t"] -= 24.0                                           # (the activate, 24 s ago ...)
        now_world = dict(gripper={"holding": None}, objects={
            "drink_cup_16100": record("drink_cup_16100", cup_xy(), seen=0.2),
            "drink_cup_99": record("drink_cup_99", cup_xy() + np.array([0.0, 0.45]), seen=0.1)})
        reads = []
        gaze.bind(lambda: (reads.append(1), now_world)[1], selection._KEPT["t"] + 0.5)   # (... the goal right after it)
        self.addCleanup(gaze.unbind)
        with self.on():
            s, out = self.pick(robot, arm)
        self.assertEqual(len(reads), 1)
        self.assertEqual((s["gaze"]["source"], s["gaze"]["instance_id"], s["gaze"]["tracked"]),
                         ("selection", "drink_cup_16100", "now"), out)
        np.testing.assert_allclose(s["gaze"]["cup_xy"], cup_xy(), atol=0.003)   # (where it is now, not where tapped)
        self.assertRegex(out, r"drink_cup_16100 in the world state now, the fresh track nearest where the tapped "
                              r"drink_cup_15973 was \(50 mm")
        # with no world-state reader (the CLI, an older orchestrator): the tap's snapshot, its age still from the goal
        config.save_session({})
        gaze.bind(lambda: None, selection._KEPT["t"] + 0.5)
        sc, robot, arm = self.robot()
        with self.on():
            s, out = self.pick(robot, arm)
        self.assertEqual(s["gaze"]["tracked"], "tap")
        self.assertRegex(out, r"the tap's snapshot: the world state now not read")
        # a tap older than max_kept_s at the goal's start is still never taken
        config.save_session({})
        gaze.bind(lambda: now_world, selection._KEPT["t"] + 60.0)
        sc, robot, arm = self.robot()
        with self.on():
            s, _ = self.pick(robot, arm)
        self.assertRegex(s["gaze"]["why"], r"kept selection \(drink_cup_15973\) is 60 s old at the goal's start")

    def test_a_cup_out_of_the_picks_reach_is_refused_before_moving_with_the_way_to_move_it(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        ref = gaze.captured_aim(arm)[:2]
        travelled = []
        arm.travel = lambda goal, label, **k: travelled.append(label)
        near = lambda arm, xy, q0=None: float(np.linalg.norm(np.asarray(xy) - ref)) < 0.03   # (reach: by drink_gaze)
        with self.on(), mock.patch.object(gaze, "pickable", near):
            with self.assertRaises(actions.MoveError) as e:
                actions.pick_up(robot, arm, lambda *a, **k: 1.0, stop_after="find")
        self.assertEqual(travelled, [])                                          # (nothing moved)
        msg = str(e.exception)
        self.assertRegex(msg, r"REFUSED, nothing moved: the tapped cup \(drink_cup_1\) at .* is out of the arm's reach "
                              r"for a pick")
        self.assertRegex(msg, r"Move the cup about 1\d cm to your right\.")      # (12 cm left of drink_gaze's look)
        from rammp_drinking import ui_text
        self.assertIn("out of the arm's reach", msg)                            # (engine: a retryable miss, Try again)
        text = ui_text.pick_retry("pickup_failed", msg, stage="gaze", error=e.exception)
        self.assertIn("Source: drinking engine check", text)
        self.assertRegex(text, r"Move the cup about 1\d cm to your right\. Try picking up the cup again")
        # beyond reach_m of the base: refused the same way, before any IK
        config.save_session({})
        keep("drink_cup_1", record("drink_cup_1", np.array([1.3, 0.0])))
        with self.on():
            with self.assertRaises(actions.MoveError) as e:
                actions.pick_up(robot, arm, lambda *a, **k: 1.0, stop_after="find")
        self.assertRegex(str(e.exception), r"out of the arm's reach \(drinking.gaze_from_selection.reach_m 300-950 mm\)"
                                           r" -- Move the cup about \d+ cm nearer to you")
        self.assertEqual(travelled, [])

    def test_a_tracked_box_too_short_for_the_cup_or_at_the_holder_is_refused_before_moving(self):
        # 2026-12-08's taps: boxes 62-106 mm high against the 226 mm cup; drink_cup_18543 66 mm from the fork's holder
        from rammp_drinking import ui_text
        sc, robot, arm = self.robot()
        travelled = []
        arm.travel = lambda goal, label, **k: travelled.append(label)
        short = record("drink_cup_18543", cup_xy())
        short["last_size"] = dict(x=0.097, y=0.02, z=0.079)                    # (y: the optical frame's ~vertical)
        keep("drink_cup_18543", short)
        cup_h = float(config.D().mug.height_m)
        with self.on(), setting({"drinking.mug.height_m": 0.226}):
            with self.assertRaises(actions.MoveError) as e:
                actions.pick_up(robot, arm, lambda *a, **k: 1.0, stop_after="find")
        self.assertEqual(travelled, [])
        self.assertRegex(str(e.exception), r"REFUSED, nothing moved: that doesn't look like the cup: it is too short -- "
                                           r"the tracked drink_cup_18543's box is \d+ mm high, the cup 226 mm")
        text = ui_text.failure("pickup_failed", str(e.exception), moved=False, stage="gaze", error=e.exception)
        self.assertIn("That doesn't look like the cup: it is too short.", text)
        self.assertIn("Source: orchestrator / object tracker", text)
        self.assertAlmostEqual(cup_h, float(config.D().mug.height_m))
        # at the fork's holder
        config.save_session({})
        keep("drink_cup_18543", record("drink_cup_18543", cup_xy()))
        from rammp_drinking import handle as handle_mod
        with self.on(), mock.patch.object(handle_mod, "fork_stand_xy", lambda: cup_xy() + np.array([0.05, 0.03])):
            with self.assertRaises(actions.MoveError) as e:
                actions.pick_up(robot, arm, lambda *a, **k: 1.0, stop_after="find")
        self.assertRegex(str(e.exception), r"it is the fork's holder -- the tracked drink_cup_18543 at .* is 58 mm from "
                                           r"the holder")
        self.assertEqual(travelled, [])
        # tonight's five boxes, Snorlax's scene camera: how many the check refuses at the default (identity box turns)
        heights = [gaze.box_height(dict(last_size=dict(zip("xyz", sz)), last_pose={}), T_BASE) for sz in (
            (0.107, 0.075, 0.098), (0.084, 0.056, 0.131), (0.081, 0.052, 0.124), (0.097, 0.047, 0.079),
            (0.144, 0.080, 0.153))]
        refused = [h < 0.4 * 0.226 for h in heights]
        self.assertEqual(refused, [False, True, True, True, False], heights)
        # the fixture's cup box (120 mm, the 100 mm cup) is the cup
        self.assertEqual(gaze.not_the_cup(dict(height_m=gaze.box_height(record("x", cup_xy()), T_BASE),
                                               xy=list(cup_xy()), instance_id="x")), "")

    def test_a_start_inside_our_own_fork_standing_box_is_stepped_out_of_then_planned(self):
        # 2026-12-08 03:09: "to drink_gaze: ... INVALID_START_STATE_WORLD_COLLISION ... [start collides with
        # drinking_fork_standing (56 mm)]": the drink ended before it began
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        arm.travel(captured("drink_gaze"), "to drink_gaze (the test's start)", pose=True)   # (room to rise)
        real, tries, ups = arm.travel, [], []
        rs = arm.straight

        def travel(goal, label, **k):
            tries.append(label)
            if len(tries) == 1:
                raise PlanError("to %s: cuRobo found no collision-free path: MotionGenStatus."
                                "INVALID_START_STATE_WORLD_COLLISION: the start state collides with the world [start "
                                "collides with drinking_fork_standing (56 mm)]" % label)
            return real(goal, label, **k)
        arm.travel = travel
        arm.straight = lambda T, R, mps, label, **k: (ups.append((np.array(T), label, k.get("inside"))),
                                                       rs(T, R, mps, label, **k))[1]
        T0 = arm.tool()[0]
        with self.on(), setting({"planner.update_scene.prefix": "drinking_"}):
            s, out = self.pick(robot, arm)
        self.assertEqual(tries[:2], ["to look at the tapped cup", "to look at the tapped cup"])
        self.assertEqual(ups[0][1], "up, clear of the fork's stand")
        np.testing.assert_allclose(ups[0][0], T0 + np.array([0.0, 0.0, 0.086]), atol=0.002)
        self.assertIn("fork_standing", ups[0][2])
        self.assertEqual(s["gaze"]["source"], "selection")
        self.assertRegex(out, r"the start inside our own fork_standing \(56 mm\): 86 mm straight up")
        # any other box in the refusal (the chair, the user): not ours to step out of
        self.assertFalse(actions.rise_off_own(arm, PlanError("[start collides with seat/armrest (30 mm)]")))
        with setting({"planner.update_scene.prefix": "drinking_"}):
            self.assertFalse(actions.rise_off_own(arm, PlanError(
                "[start collides with drinking_fork_standing (20 mm), seat/armrest (3 mm)]")))

    def test_the_finder_reports_its_best_masks_reason_not_the_last(self):
        # 2026-12-08: a 1839-point mask failed its window, then a 2-point mask: "the handle's mask has 2 depth points"
        from rammp_drinking import handle as handle_mod
        sc, robot, arm = self.robot()
        arm.travel(captured("drink_gaze"), "to drink_gaze", pose=True)       # (the handle in view)
        real_detect = robot.detect

        def detect(role, prompts, threshold):
            dets = real_detect(role, prompts, threshold)
            if not dets:
                return dets
            d = dets[0]
            tiny = np.zeros_like(d.mask)
            tiny[0, 0] = True
            return [d, type(d)("blue handle", 0.40, [0.0, 0.0, 1.0, 1.0], tiny)]
        robot.detect = detect
        with mock.patch.object(handle_mod, "frame_from_points", side_effect=ValueError("the face (test)")):
            with self.assertRaises(RuntimeError) as e:
                handle_mod.find(robot, arm)
        self.assertRegex(str(e.exception), r"^the face \(test\) \(SAM3 'blue handle'\) \(the first of 2 SAM3 masks; "
                                           r"the others: the handle's mask has \d depth points")

    def test_standoff_m_centers_aim_on_wrist_camera_optical_axis(self):
        from rammp_feeding import scene as fscene
        sc, robot, arm = self.robot()
        p_aim = np.r_[cup_xy(), TABLE_Z + 0.05]
        t_tc, R_tc = fscene.cam_in_tool(), fscene.cam_rot()
        with setting({"drinking.gaze_from_selection.standoff_m": 0.35}):
            for scale, yaw in ((1.0, 0.0), (1.3, 0.0), (1.0, 30.0), (1.0, -30.0)):
                q, _ = gaze.joints(arm, p_aim, scale=scale, yaw_deg=yaw)
                self.assertIsNotNone(q, (scale, yaw))
                T, R = arm.tool(q)
                c_cam = T + R @ t_tc
                R_cam = R @ R_tc
                pc = R_cam.T @ (p_aim - c_cam)
                self.assertAlmostEqual(float(pc[0]), 0.0, delta=0.002)
                self.assertAlmostEqual(float(pc[1]), 0.0, delta=0.002)
                self.assertAlmostEqual(float(pc[2]), 0.35 * scale, delta=0.002)

    def test_pickable_tries_reach_turns_deg_before_refusing(self):
        sc, robot, arm = self.robot()
        seen_turns = []
        real_nom = gaze.nominal_handle

        def spy_nom(xy, turn_deg=0.0):
            seen_turns.append(float(turn_deg))
            return real_nom(xy, turn_deg=turn_deg)

        calls = [0]

        def fake_arm_shape(*a, **k):
            calls[0] += 1
            return (None, {}) if calls[0] == 1 else ([0.0] * 7, {"margin": 20.0})

        with mock.patch.object(gaze, "nominal_handle", spy_nom), \
                mock.patch("rammp_drinking.pick_checks.arm_shape", fake_arm_shape), \
                setting({"drinking.gaze_from_selection.reach_turns_deg": [0.0, -20.0, 20.0]}):
            self.assertTrue(gaze.pickable(arm, cup_xy()))
        self.assertEqual(seen_turns, [0.0, -20.0])


if __name__ == "__main__":
    unittest.main()
