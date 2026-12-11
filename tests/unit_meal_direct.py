"""The meal's drink straight to the can (drinking.meal_direct; rammp_drinking/meal_direct.py), offline against the fake
robot with a can (tests/can_robot.py): params.drink validated (frame, place, age) and every way it is refused; the
pick from the meal's look straight above in front of the can -- no look over the table, no SAM3 from afar -- with the
close look at pre placing the grip; given up for today's search when the close look disagrees by more than
max_off_m, sees nothing, no way in reaches the can, or the planner refuses the way above it; the put-down inside a
meal ending where the pick began (not home); the way in found last tried first; and the engine's decision.
(python3 tests/unit_meal_direct.py)"""

from __future__ import annotations

import ast
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ["RAMMP_TEST_VESSEL"] = "can"
import fixture  # noqa: E402,F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import actions, can, config, meal_direct, vessel  # noqa: E402
from rammp_drinking.config import captured, cfg  # noqa: E402
from rammp_drinking.mug import Gripper  # noqa: E402
from can_robot import CanRobot, CanScene, FakeGripper  # noqa: E402
from rammp_feeding.arm import Arm, PlanError  # noqa: E402
from rammp_feeding.geometry import max_step  # noqa: E402

CLOSED = float(cfg.drinking.grasp.gripper_closed)
BASE = str(cfg.arm.base_frame)
ENGINE_PY = Path(__file__).resolve().parents[1] / "rammp_drinking" / "engine.py"


def setup(q0=None):
    """The can scene, the robot at q0 (None: drink_gaze's joints, standing in for feeding's meal_look)."""
    config.save_session({})
    sc = CanScene()
    cfg["workspace"]["table_height_m"] = sc.table_z
    robot = CanRobot(sc, list(captured("drink_gaze") if q0 is None else q0))
    arm = Arm(robot, kin=robot.kin, held=Gripper())
    return sc, robot, arm, FakeGripper(stop_at=0.18)


def params(xy, **kw):
    """A meal goal's params with its drink at xy (top z the can's), t now; kw over the drink's keys."""
    tz = float(cfg.workspace.table_height_m)
    d = dict(xyz=[float(xy[0]), float(xy[1]), tz + float(cfg.drinking.can.height_m)], frame=BASE, t=time.time(),
             radius_m=0.033, height_m=float(cfg.drinking.can.height_m), label="soda can", how="depth",
             instance_id="meal_drink_2")
    d.update(kw)
    return {"meal": True, "drink": d}


class Validate(unittest.TestCase):
    def setUp(self):
        cfg["workspace"]["table_height_m"] = CanScene().table_z
        self.xy = CanScene().can_xy

    def test_a_meal_drink_is_taken(self):
        d, why = meal_direct.validate(params(self.xy))
        self.assertEqual(why, "")
        self.assertEqual(d["xy"], [float(v) for v in self.xy])
        self.assertAlmostEqual(d["height_m"], 0.130)
        self.assertEqual(d["instance_id"], "meal_drink_2")
        self.assertLess(d["age_s"], 2.0)

    def test_a_leading_slash_on_the_frame_and_a_foot_placed_drink(self):
        p = params(self.xy, frame="/" + BASE, height_m=float("nan"))
        p["drink"]["xyz"][2] = None                                   # (placed by its foot: no top of its own)
        d, why = meal_direct.validate(p)
        self.assertEqual(why, "")
        self.assertIsNone(d["top_z"])
        self.assertIsNone(d["height_m"])

    def refused(self, p, words, now=None):
        d, why = meal_direct.validate(p, now=now)
        self.assertIsNone(d)
        self.assertIn(words, why)

    def test_every_refusal_says_why(self):
        xy = self.xy
        self.refused({"drink": params(xy)["drink"]}, "not a meal goal")
        self.refused({"meal": False, "drink": params(xy)["drink"]}, "not a meal goal")
        self.refused({"meal": True}, "no params.drink")
        self.refused({"meal": True, "drink": [0.8, 0.0, 0.3]}, "not an object")
        self.refused(params(xy, frame="camera_color_optical_frame"), "not the arm's base frame")
        self.refused(params(xy, frame=None), "not the arm's base frame")
        self.refused(params(xy, xyz=[0.8, 0.0]), "not [x, y, z]")
        self.refused(params(xy, xyz=[float("nan"), 0.0, 0.3]), "x and y must be numbers")
        self.refused(params(xy, xyz=["a", 0.0, 0.3]), "x and y must be numbers")
        self.refused(params(xy, t=None), "params.drink.t")
        self.refused(params(xy, t=time.time() - 3601.0), "s old (at most 3600")
        self.refused(params(xy, t=time.time() + 60.0), "in the future")
        self.refused(params((0.10, 0.05)), "from the arm's base")
        self.refused(params((1.50, 0.0)), "from the arm's base")
        self.refused(params((0.35, -0.45)), "off the cup's table")
        self.refused(params(xy, xyz=[xy[0], xy[1], 1.2]), "not over the table")

    def test_off_by_its_switch_or_for_the_mug(self):
        with mock.patch.dict(cfg["drinking"], {"meal_direct": dict(cfg.drinking.meal_direct, use=False)}):
            self.refused(params(self.xy), "use false")
        with vessel.using("mug"):
            self.refused(params(self.xy), "the vessel is the mug")

    def test_its_age_limit_is_the_settings(self):
        p = params(self.xy, t=1000.0)
        self.refused(p, "at most 3600", now=5000.0)
        with mock.patch.dict(cfg["drinking"], {"meal_direct": dict(cfg.drinking.meal_direct, max_age_s=6000.0)}):
            self.assertIsNotNone(meal_direct.validate(p, now=5000.0)[0])

    def test_the_grip_height_from_its_height_within_the_cans_tolerance(self):
        d, _ = meal_direct.validate(params(self.xy, height_m=0.122))
        gh, measured = meal_direct.grip_height_for(d)
        self.assertAlmostEqual(gh, vessel.grip_height(0.122))
        self.assertEqual(measured["height_m"], 0.122)
        d, _ = meal_direct.validate(params(self.xy, height_m=0.30))  # (a bottle, or a bad top: the can's own)
        gh, measured = meal_direct.grip_height_for(d)
        self.assertAlmostEqual(gh, vessel.grip_height(0.130))
        self.assertIsNone(measured)
        p = params(self.xy, height_m=None)                            # (no height: its top z over the table)
        p["drink"]["xyz"][2] = float(cfg.workspace.table_height_m) + 0.125
        gh, measured = meal_direct.grip_height_for(meal_direct.validate(p)[0])
        self.assertAlmostEqual(measured["height_m"], 0.125, places=4)


class Direct(unittest.TestCase):
    """The pick from the meal's look: drink_scan captured (so today's search would look over the table first)."""

    def setUp(self):
        from rammp_feeding.config import state_dir
        self.f = state_dir() / "drink_scan.json"
        self.f.write_text(json.dumps(dict(label="drink_scan (test)", joints_deg=captured("drink_gaze"))))
        can._LAST.clear()

    def tearDown(self):
        self.f.unlink()
        can._LAST.clear()

    def run_pick(self, off=(0.0, 0.0), pre_seen=True, reach=None, refuse_above=0, q0=None):
        """pick_up with the meal's drink `off` the can's true place -> (sc, robot, arm, g, the session, the travels'
        labels, can.measure's calls by name and today's find's ("find"), the meal_direct events)."""
        sc, robot, arm, g = setup(q0)
        d, why = meal_direct.validate(params(np.asarray(sc.can_xy) + np.asarray(off)))
        self.assertIsNotNone(d, why)
        labels, names, events = [], [], []
        real_travel, real_measure, real_reach, real_event = arm.travel, can.measure, can.reach, actions.record.event
        refused = [0]

        def travel(goal, label, **kw):
            labels.append(label)
            if label == "above in front of the handle" and refused[0] < refuse_above:
                refused[0] += 1
                raise PlanError("cuRobo: goal collides with seat (test)")
            return real_travel(goal, label, **kw)

        def measure(robot_, arm_, out=None, near_xy=None, near_m=None, name="can"):
            names.append(name)
            if name == "can_pre" and not pre_seen:
                return None, "SAM3 found no can (test)"
            return real_measure(robot_, arm_, out, near_xy, near_m, name)

        def event(kind, **kw):
            if kind == "meal_direct":
                events.append(kw)
            return real_event(kind, **kw)

        def find(robot_, arm_, out=None, near_xy=None, near_m=None):   # today's find from afar, stubbed: the can where
            names.append("find")                                       # it stands (the fake can's far fit is
            turn, _ = can.choose_turn(arm_, sc.can_xy, sc.table_z)     # round-vessel's own, not this test's)
            return can.grip_at(sc.can_xy, sc.table_z, turn)
        loc = lambda robot_: dict(none="no selection kept (test)")    # noqa: E731
        with mock.patch.object(arm, "travel", travel), mock.patch.object(can, "measure", measure), \
                mock.patch.object(can, "reach", reach or real_reach), mock.patch.object(actions.record, "event", event), \
                mock.patch.object(can, "find", find), mock.patch("rammp_drinking.gaze.locate", loc):
            actions.pick_up(robot, arm, g, stop_after="hold", direct=d)
        s = config.session()
        self.assertTrue(s["holding"])
        h = actions._held(s)[0]
        self.assertLess(np.linalg.norm(h.p[:2] - np.asarray(sc.can_xy)), 0.004, h.p)   # gripped where it stands
        return sc, robot, arm, g, s, labels, names, events

    def test_straight_from_the_meals_look_to_the_can(self):
        sc, robot, arm, g, s, labels, names, events = self.run_pick(off=(0.02, -0.01))
        self.assertEqual(s["gaze"]["source"], "meal")
        self.assertIsNone(s["to_gaze"])
        self.assertEqual(labels, ["above in front of the handle"])   # the one planned move: no scan, no drink_gaze
        self.assertEqual(names, ["can_pre"])                          # SAM3 only from in front of it
        self.assertEqual([e["stage"] for e in events], ["way_in"])
        self.assertEqual([p for p, _, _ in g.grips], [CLOSED, 0.0, can.target()])
        self.assertIsNotNone(s["to_pre"])

    def test_the_close_look_further_than_max_off_m_searches_as_today(self):
        sc, robot, arm, g, s, labels, names, events = self.run_pick(off=(0.05, 0.0))
        self.assertEqual(s["gaze"]["source"], "scan")
        self.assertEqual(labels[:2], ["above in front of the handle", "to look over the table"])
        self.assertEqual(names[:3], ["can_pre", "find", "can_pre"])   # given up, found from afar, lined up again
        self.assertEqual(events[-1]["stage"], "given_up")
        self.assertIn("at most 40", events[-1]["why"])
        grips = [p for p, _, _ in g.grips]
        self.assertEqual(grips[:2], [CLOSED, CLOSED])                 # never opened before it was given up

    def test_not_seen_from_in_front_searches_as_today(self):
        sc, robot, arm, g, s, labels, names, events = self.run_pick(pre_seen=False)
        self.assertEqual(s["gaze"]["source"], "scan")
        self.assertEqual(events[-1]["stage"], "given_up")
        self.assertIn("not seen from there", events[-1]["why"])

    def test_no_way_in_from_the_meals_place_moves_nothing_first(self):
        calls = []
        real = can.reach

        def reach(arm_, xy, tz, q0=None, deadline=None, gh=None):
            calls.append(xy)
            if len(calls) == 1:
                return None, False, "every way in to the can passes the fork's stand (test)"
            return real(arm_, xy, tz, q0, deadline, gh)
        sc, robot, arm, g, s, labels, names, events = self.run_pick(reach=reach)
        self.assertEqual(labels[0], "to look over the table")         # nothing planned toward the meal's place
        self.assertEqual(s["gaze"]["source"], "scan")
        self.assertIn("no way in", events[-1]["why"])

    def test_the_planner_refusing_the_way_above_searches_as_today(self):
        sc, robot, arm, g, s, labels, names, events = self.run_pick(refuse_above=2)
        self.assertEqual(labels[:3], ["above in front of the handle", "above in front of the handle",
                                      "to look over the table"])
        self.assertEqual(s["gaze"]["source"], "scan")
        self.assertIn("the planner refused", events[-1]["why"])

    def test_the_put_down_inside_a_meal_ends_at_the_meals_look(self):
        q0 = list(captured("drink_gaze"))
        sc, robot, arm, g, s, labels, names, events = self.run_pick(off=(0.015, 0.01), q0=q0)
        r = actions.put_down(robot, arm, g, end_home=False)
        self.assertTrue(r["put_down"])
        self.assertEqual(r["end"], "meal")
        self.assertNotIn("home", r)                                   # (home False: the way home refused -- not this)
        self.assertEqual(config.session(), {})
        self.assertLess(max_step(arm.q(), q0), 1.0)                   # back where the pick began
        self.assertGreater(max_step(arm.q(), captured("home")), 5.0)  # and not home

    def test_the_put_down_outside_a_meal_still_goes_home(self):
        sc, robot, arm, g, s, labels, names, events = self.run_pick()
        r = actions.put_down(robot, arm, g)
        self.assertNotIn("end", r)
        self.assertLess(max_step(arm.q(), captured("home")), 1.0)


class LastWayIn(unittest.TestCase):
    def tearDown(self):
        can._LAST.clear()

    def test_the_last_way_in_first_near_it_else_the_configured_order(self):
        xy = (0.56, 0.16)
        turns = can.turns_for(xy)
        b = float(np.degrees(np.arctan2(xy[1], xy[0])))
        can._LAST.clear()
        self.assertEqual(can._ordered(xy, turns), turns)              # nothing found yet
        can._LAST.update(xy=np.array([0.565, 0.155]), off_deg=-30.0)
        got = can._ordered(xy, turns)
        self.assertAlmostEqual(got[0], b - 30.0)
        self.assertEqual(sorted(got), sorted(turns))                  # the same turns, each checked as before
        self.assertEqual(can._ordered((0.80, -0.05), can.turns_for((0.80, -0.05))),
                         can.turns_for((0.80, -0.05)))                # another place: as configured
        can._LAST.update(off_deg=-7.0)                                # (not one of the configured turns)
        self.assertEqual(can._ordered(xy, turns), turns)

    def test_reach_keeps_its_last_way_in(self):
        sc, robot, arm, g = setup()
        tz = sc.table_z
        t, ok, how = can.reach(arm, sc.can_xy, tz)
        self.assertTrue(ok, how)
        b = float(np.degrees(np.arctan2(sc.can_xy[1], sc.can_xy[0])))
        self.assertAlmostEqual(can._LAST["off_deg"], t - b)
        t2, ok2, how2 = can.reach(arm, np.asarray(sc.can_xy) + [0.01, 0.0], tz)
        self.assertTrue(ok2)
        self.assertIn("1 tried", how2)


def _engine():
    """Drinking's _meal_direct and _in_meal, loaded through `ast` (engine.py imports the ROS packages at module
    level)."""
    tree = ast.parse(ENGINE_PY.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Drinking")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_meal_direct", "_in_meal")]
    scope = {"log": __import__("logging").getLogger("rammp")}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(ENGINE_PY), "exec"), scope)
    return scope["Drinking"]


class Engine(unittest.TestCase):
    def setUp(self):
        cfg["workspace"]["table_height_m"] = CanScene().table_z

    def test_the_decision(self):
        E = _engine()
        xy = CanScene().can_xy
        self.assertIsNotNone(E._meal_direct("drink", params(xy)))
        self.assertIsNone(E._meal_direct("drink", {"meal": True}))                      # no drink: home first
        self.assertIsNone(E._meal_direct("drink", dict(params(xy), meal=False)))        # not a meal
        self.assertIsNone(E._meal_direct("drink", params(xy, t=time.time() - 7200.0)))  # stale

    def test_execute_skips_home_only_with_the_meals_can_and_ends_there_in_a_meal(self):
        src = ENGINE_PY.read_text()
        self.assertIn("if direct[0] is None:\n                actions.start_from_home(", src)
        self.assertIn("end_home=not in_meal", src)
        self.assertIn("direct = [self._meal_direct(action_id, params) if needs_empty else None]", src)
        self.assertIn("d, direct[0] = direct[0], None", src)                            # used once: a retry searches


if __name__ == "__main__":
    unittest.main()
