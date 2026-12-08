"""The look at the cup computed from the tapped cup (drinking.gaze_from_selection: rammp_drinking/gaze.py, actions._to_gaze,
rammp_feeding.selection), against the fake robot (tests/cup_robot.py), with world-state snapshots shaped as the
orchestrator sends them (rammp-orchestrator's ObjectRecord) and Snorlax's scene camera mount (static_tf 2026-12-02):
  - on, a fresh tapped cup moved 12 cm from where drink_gaze looks: the arm goes to the computed look (the tool at the aim
    + offset_m in drink_gaze's orientation), the handle found as well as from drink_gaze, the session says which and how
    far the handle is from the tracker's cup
  - on by default (0.2.24); off: drink_gaze, said in the log and on the screen (2026-12-08 trial 21: nothing said)
  - each doubt is drink_gaze in the same action, with why: a stale tapped cup with no fresh one near (its re-born id near
    is taken), a wrong class, a missing id, no snapshot, an old snapshot, a cup far from where drink_gaze looks, no IK,
    the planner's refusal, no handle found from the computed look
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
        far = cup_xy() + np.array([0.0, 0.40])
        cases = (
            (lambda: keep("drink_cup_1", record("drink_cup_1", cup_xy(), seen=30.0)), r"last seen 30\.0 s"),
            (lambda: keep("drink_cup_1", record("drink_cup_1", cup_xy(), seen=30.0),
                          record("drink_cup_9", cup_xy() + 0.3, seen=0.1)), r"nearest drink_cup_9 at"),
            (lambda: keep("food_container_1", record("food_container_1", cup_xy(), cls="food container")),
             r"'food container', not a cup or drink cup or mug"),
            (lambda: keep("drink_cup_2", record("drink_cup_1", cup_xy())), r"not in the orchestrator's world state"),
            (lambda: selection.forget(), r"no selection kept"),
            (lambda: keep("drink_cup_1", record("drink_cup_1", far)), r"from where drink_gaze looks .* more than 300"),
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

    def test_no_ik_or_the_planners_refusal_is_drink_gaze(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        with self.on(), mock.patch.object(arm, "ik", lambda *a: None):
            s, _ = self.pick(robot, arm)
        self.assertRegex(s["gaze"]["why"], r"no IK for the look at")
        config.save_session({})
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        real = arm.travel

        def refuse(goal, label, **k):
            if label == "to look at the tapped cup":
                raise PlanError("the planner: no path (test)")
            return real(goal, label, **k)
        arm.travel = refuse
        with self.on():
            s, out = self.pick(robot, arm)
        self.assertEqual(s["gaze"]["source"], "captured")
        self.assertRegex(s["gaze"]["why"], r"no path \(test\)")
        self.assertLess(np.linalg.norm(Handle.from_json(s["handle"]).p - HANDLE), 0.006)

    def test_no_handle_from_the_computed_look_is_drink_gaze_and_found_from_there(self):
        sc, robot, arm = self.robot()
        keep("drink_cup_1", record("drink_cup_1", cup_xy()))
        real, calls = actions.find, []

        def find(robot, arm, out=None):
            calls.append(arm.tool()[0])
            if len(calls) == 1:
                raise RuntimeError("SAM3 found no handle (test)")
            return real(robot, arm, out)
        with self.on(), mock.patch.object(actions, "find", find):
            s, out = self.pick(robot, arm)
        self.assertEqual(len(calls), 2)
        Tg, _ = arm.tool(captured("drink_gaze"))
        self.assertLess(np.linalg.norm(calls[1] - Tg), 0.005)                 # (the second from drink_gaze)
        self.assertEqual(s["gaze"]["source"], "captured")
        self.assertRegex(s["gaze"]["fell_back"], r"SAM3 found no handle \(test\)")
        self.assertRegex(out, r"no handle from the look at the tapped cup .*the captured drink_gaze instead")
        self.assertLess(np.linalg.norm(Handle.from_json(s["handle"]).p - HANDLE), 0.006)
        with mock.patch.object(actions, "find", side_effect=RuntimeError("none")):    # from drink_gaze: raised
            config.save_session({})
            with self.assertRaises(RuntimeError):
                actions.pick_up(robot, arm, lambda *a, **k: 1.0, stop_after="find")


if __name__ == "__main__":
    unittest.main()
