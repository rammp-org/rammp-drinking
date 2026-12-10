"""The soda can (drinking.vessel can; rammp_drinking/can.py) against the fake robot (tests/can_robot.py): found from its
mask's outline (round_fit, the can's radius; the grip 30% from its top, at least 95 mm over the table), the squeeze to
0.31 closed (stopped by the can or at the limit, never closed past it, no miss/slip verdict), the put-down (the fingers
OPEN, back out level, then up; stale hold cleared when fingers are already open), level-in-place before carry, the look
over the table first (drink_scan) and its fall-backs -- and the mug's settings untouched with vessel: mug."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

os.environ["RAMMP_TEST_VESSEL"] = "can"
import fixture  # noqa: E402,F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import actions, can, config, ui_text, vessel  # noqa: E402
from rammp_drinking.config import captured, cfg  # noqa: E402
from rammp_drinking.handle import grasp_poses  # noqa: E402
from rammp_drinking.mug import Gripper, Mug  # noqa: E402
from can_robot import CanRobot, CanScene, FakeGripper  # noqa: E402
from rammp_feeding.arm import Arm, MoveError, PlanError  # noqa: E402

CLOSED = float(cfg.drinking.grasp.gripper_closed)


def setup(**grip_kw):
    config.save_session({})
    sc = CanScene()
    cfg["workspace"]["table_height_m"] = sc.table_z                 # (the can's grip height is from the table's: the
    #                                                                 site's own, workspace.table_height_m)
    robot = CanRobot(sc, captured("home"))
    arm = Arm(robot, kin=robot.kin, held=Gripper())
    g = FakeGripper(**grip_kw)
    return sc, robot, arm, g


class Numbers(unittest.TestCase):
    def test_vessel_and_gap_mapping(self):
        self.assertTrue(vessel.is_can())
        self.assertAlmostEqual(can.target(), 0.31, places=6)                           # ~31% closed: a firm grip
        self.assertLess(can.gap_at(can.target()), 0.065)                               # (narrower than the can)
        self.assertAlmostEqual(can.position_for(0.065), 0.93 - 0.065 / 0.085, places=6)   # 0.165
        self.assertAlmostEqual(can.gap_at(0.0), 0.085 * 0.93, places=6)                # 79 mm open
        self.assertAlmostEqual(vessel.grip_height(), 0.095, places=6)                  # 95 mm min clearance over table
        self.assertAlmostEqual(vessel.grip_height(0.118), 0.093, places=6)             # capped 25 mm under lid rim
        self.assertAlmostEqual(float(cfg.drinking.can.grip.force), 0.05, places=4)     # gentle force ceiling

    def test_dynamic_vessel_using_switches_between_mug_and_can(self):
        """vessel.using('mug') and vessel.using('can') isolate grasp/mug geometry dynamically per action."""
        with vessel.using("mug"):
            self.assertFalse(vessel.is_can())
            self.assertGreater(float(vessel.M().handle_to_axis_m), 0.0)
            self.assertTrue(bool((vessel.G().get("align_check") or {}).get("use", False)))
        with vessel.using("can"):
            self.assertTrue(vessel.is_can())
            self.assertEqual(float(vessel.M().handle_to_axis_m), 0.0)
            self.assertFalse(bool((vessel.G().get("align_check") or {}).get("use", False)))

    def test_can_model_is_a_cylinder_at_its_place(self):
        M = vessel.M()
        self.assertEqual(float(M.handle_to_axis_m), 0.0)
        self.assertAlmostEqual(float(M.handle_centre_above_bottom_m), 0.095, places=4)
        h = can.grip_at((0.6, 0.1), 0.15)
        b, up = actions.cup_axis(h)
        self.assertTrue(np.allclose(b, [0.6, 0.1, 0.15]))                               # its base on the table
        P = grasp_poses(h)
        T, R = P["inside_top"]
        self.assertAlmostEqual(T[2], 0.15 + 0.095, places=4)
        self.assertTrue(np.allclose(T[:2], [0.6 - 0.025, 0.1], atol=1e-6))              # 25 mm toward the arm
        self.assertAlmostEqual(float(R[:, 2] @ np.array([1.0, 0.0, 0.0])), 1.0, places=6)   # level, along +x
        self.assertTrue(np.allclose(P["pre"][0], T - [0.12, 0.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(P["lifted"][0], T + [0.0, 0.0, 0.22], atol=1e-6))
        tip = np.asarray(M.tip_in_tool_m, float)                                       # the top's centre, in the tool
        self.assertTrue(np.allclose(T + R @ tip, [0.6, 0.1, 0.15 + 0.130], atol=1e-6))
        sp = np.asarray(Mug(h, 0.15)._spheres, float)                                  # the carried cylinder's spheres
        self.assertTrue(np.all(sp[:, 3] > 0.0325))

    def test_a_taller_wider_topped_cup_as_measured(self):
        """The find's own height and widest radius (the session's "measured": a cup as wide at the grip but taller,
        its lid wider) for the carried cylinder and the mouth point; none: the can's."""
        config.save_session(dict(measured=dict(height_m=0.155, radius_m=0.042)))
        try:
            M = vessel.M()
            self.assertAlmostEqual(float(M.height_m), 0.155, places=4)
            self.assertAlmostEqual(float(M.radius_m), 0.042, places=4)
            self.assertAlmostEqual(float(M.handle_centre_above_bottom_m), 0.70 * 0.155, places=4)   # 30% from top
            h = can.grip_at((0.6, 0.1), 0.15)
            T, R = grasp_poses(h)["inside_top"]
            self.assertTrue(np.allclose(T + R @ np.asarray(M.tip_in_tool_m, float), [0.6, 0.1, 0.15 + 0.155], atol=1e-6))
        finally:
            config.save_session({})
        self.assertAlmostEqual(float(vessel.M().height_m), 0.130, places=4)

    def test_the_can_is_gripped_level_whatever_the_mugs_trim(self):
        """The site's mug trim (drinking.grasp.level_roll_deg, Snorlax 92.1) never reaches the can: gripped level (90),
        as drink_hold was captured, so the carry's level hold starts as it ends (the planner refuses more than 2 deg)."""
        with mock.patch.dict(cfg["drinking"]["grasp"], {"level_roll_deg": 92.1}):
            self.assertEqual(float(vessel.G().level_roll_deg), 90.0)
            with vessel.using("mug"):
                self.assertEqual(float(vessel.G().level_roll_deg), 92.1)

    def test_squeeze_to_outside_its_band_is_a_site_error(self):
        for bad in (0.10, 0.70):                                                       # no squeeze / through the can
            with mock.patch.dict(cfg["drinking"]["can"]["grip"], {"squeeze_to": bad}):
                with self.assertRaises(ValueError):
                    can.target()

    def test_no_cup_open_and_closed_bounds(self):
        self.assertTrue(actions.no_cup(0.0))                                           # fully open: no can
        self.assertFalse(actions.no_cup(0.25))                                         # gripping a 65 mm can
        self.assertFalse(actions.no_cup(can.target()))                                 # at squeeze_to: held
        self.assertTrue(actions.no_cup(0.60))                                          # closed past can: no can


class Pick(unittest.TestCase):
    def _no_finger_close_past_target(self, g):
        tgt = can.target()
        opened = False
        for p, _, _ in g.grips:                                      # between the open at pre and the let-go: never
            if p == 0.0:                                             # past the target (the 55 mm gap)
                opened = not opened if opened else True
            elif opened and p > tgt + 1e-9 and p != CLOSED:
                self.fail("commanded %.3f past the target %.3f" % (p, tgt))
        self.assertTrue(all(p <= tgt + 1e-9 for p, _, _ in g.grips if p not in (CLOSED, 0.0)), g.grips)

    def test_full_can_found_held_and_put_down(self):
        sc, robot, arm, g = setup(stop_at=0.18)
        out = actions.pick_up(robot, arm, g)
        s = config.session()
        h = actions._held(s)[0]
        self.assertTrue(s["holding"])
        self.assertLess(np.linalg.norm(h.p[:2] - np.asarray(sc.can_xy)), 0.004, h.p)
        self.assertAlmostEqual(h.p[2], sc.table_z + 0.095, places=3)
        self.assertAlmostEqual(s["held_at"], 0.18, places=3)
        self.assertFalse(s["held_at_limit"])
        self.assertEqual([p for p, _, _ in g.grips], [CLOSED, 0.0, can.target()])   # closed travel; open at pre; squeeze
        self.assertAlmostEqual(g.grips[-1][2], float(cfg.drinking.can.grip.force))   # the configured gentle force
        self._no_finger_close_past_target(g)
        self.assertTrue(out["holding"])
        actions.check_held(g.position, "a re-check", s)                             # held where they stopped: passes
        n0 = len(robot.tool_path)
        P = grasp_poses(h)
        r = actions.put_down(robot, arm, g)
        self.assertTrue(r["put_down"])
        self.assertEqual([p for p, _, _ in g.grips][-2:], [0.0, CLOSED])            # OPENED to let go, closed for home
        self.assertEqual(config.session(), {})
        path = np.asarray(robot.tool_path[n0:], float)
        k_in = int(np.argmin(np.linalg.norm(path - P["inside_top"][0], axis=1)))
        k_pre = k_in + int(np.argmin(np.linalg.norm(path[k_in:] - P["pre"][0], axis=1)))
        self.assertLess(np.linalg.norm(path[k_in] - P["inside_top"][0]), 0.006)    # down to where it was picked
        self.assertLess(np.linalg.norm(path[k_pre] - P["pre"][0]), 0.006)          # then out to in front of it ...
        self.assertLess(np.abs(path[k_in:k_pre + 1, 2] - P["pre"][0][2]).max(), 0.003)   # ... level, before rising

    def test_whole_drink_with_a_can(self):
        from fake_robot import FakeFace
        from rammp_feeding.geometry import max_step
        sc, robot, arm, g = setup(stop_at=0.18)
        actions.pick_up(robot, arm, g)
        rc = actions.give_sip(robot, arm, FakeFace(robot), fingers=g.position)
        self.assertEqual(rc, 0)
        stop = float(cfg.delivery.stop_m)                            # the can's top, upright, stop_m short of the mouth
        self.assertLess(abs(min(robot.mouth_dist) - stop), 0.01, min(robot.mouth_dist))
        actions.put_down(robot, arm, g)
        self.assertEqual(config.session(), {})
        self.assertLess(max_step(arm.q(), captured("home")), 1.0)

    def test_empty_can_yields_to_the_target_with_contact(self):
        sc, robot, arm, g = setup(stop_at=None)
        actions.pick_up(robot, arm, g, stop_after="hold")
        s = config.session()
        self.assertTrue(s["holding"])
        self.assertTrue(s["held_at_limit"])
        self.assertAlmostEqual(s["held_at"], can.target(), places=3)
        self._no_finger_close_past_target(g)
        actions.check_held(g.position, "a re-check", s)                             # at the limit, where it stopped

    def test_squeeze_at_limit_holds_without_miss_verdict(self):
        """0.2.44: no miss verdict or slip check on the can -- stopping at squeeze_to (0.31) holds cleanly."""
        sc, robot, arm, g = setup(stop_at=None, can=False)
        actions.pick_up(robot, arm, g, stop_after="hold")
        s = config.session()
        self.assertTrue(s["holding"])
        self.assertTrue(s["held_at_limit"])
        self.assertAlmostEqual(s["held_at"], can.target(), places=3)
        self.assertFalse(bool((vessel.G().get("held_check") or {}).get("use", True)))
        actions.check_held(g.position, "the end of the lift", s)                       # held_check off: no-op
        self._no_finger_close_past_target(g)

    def test_stale_hold_cleared_when_can_removed_by_hand(self):
        """A can taken out by hand (fingers open): put_down clears the session and moves nothing."""
        sc, robot, arm, g = setup(stop_at=0.18)
        actions.pick_up(robot, arm, g)
        g.pos = 0.0
        n = len(robot.moves)
        res = actions.put_down(robot, arm, g)
        self.assertEqual(res, {"put_down": True, "already_down": True})
        self.assertEqual(len(robot.moves), n)
        self.assertFalse(config.session().get("holding"))

    def test_fresh_find_ignores_stale_measured_from_prior_tall_cup(self):
        """A prior tall paper cup's measured height in session never poisons finding a new 130 mm can."""
        sc, robot, arm, g = setup(stop_at=0.18)
        config.save_session(dict(holding=False, measured=dict(height_m=0.156, radius_m=0.042, grip_h_m=0.1092)))
        actions.pick_up(robot, arm, g, stop_after="hold")
        s = config.session()
        h = actions._held(s)[0]
        self.assertTrue(s["holding"])
        self.assertAlmostEqual(h.p[2], sc.table_z + 0.095, places=3)

    def test_level_where_it_is_levels_tilted_start_before_carry(self):
        """A level carry starting tilted turns the can upright in place first so HOLD_LEVEL is not refused."""
        from rammp_feeding.geometry import rodrigues
        sc, robot, arm, g = setup(stop_at=0.18)
        q_hold = captured("drink_hold")
        T, R = arm.tool(q_hold)
        Rt = R @ rodrigues(np.array([np.radians(10.0), 0.0, 0.0]))
        q_tilt = arm.ik(T, Rt, q_hold)
        self.assertIsNotNone(q_tilt)
        robot = CanRobot(sc, q_tilt)
        h = can.grip_at(sc.can_xy, sc.table_z)
        arm = Arm(robot, kin=robot.kin, held=Mug(h, sc.table_z, kin=robot.kin))
        actions.level_where_it_is(arm, q_hold)
        _, Rn = arm.tool()
        _, Rg = arm.tool(q_hold)
        ez = np.array([0.0, 0.0, 1.0])
        off = float(np.degrees(np.arccos(np.clip((Rn.T @ ez) @ (Rg.T @ ez), -1.0, 1.0))))
        self.assertLess(off, 1.0)


class LiningUp(unittest.TestCase):
    """can.centre: one more look from right in front of it (pre), the grip moved there."""

    def run_pick(self, off, stop_after="hold", seen=True, **grip_kw):
        """pick_up with can.measure's answers moved: off(name) -> the xy offset of the measurement named name ("can" --
        the find; "can_pre" -- centre's look); seen False: centre's look sees nothing. -> (sc, arm, g, the look's
        events, steps, error)."""
        sc, robot, arm, g = setup(**grip_kw)
        real, events, steps = can.measure, [], []

        def measure(robot_, arm_, out=None, near_xy=None, near_m=None, name="can"):
            if name == "can_pre" and not seen:
                return None, "SAM3 found no can (test)"
            got, why = real(robot_, arm_, out, near_xy, near_m, name)
            if got is not None:
                got["xy"] = [float(v) for v in np.asarray(got["xy"]) + np.asarray(off(name), float)]
            return got, why
        rec = can.record.event

        def event(kind, **kw):
            if kind == "can_centre":
                events.append(kw)
            return rec(kind, **kw)
        err = None
        with mock.patch.object(can, "measure", measure), mock.patch.object(can.record, "event", event):
            try:
                actions.pick_up(robot, arm, g, step=lambda *a: steps.append(a[2]), stop_after=stop_after)
            except MoveError as e:
                err = e
        return sc, arm, g, events, steps, err

    def test_one_look_from_pre(self):
        sc, arm, g, ev, steps, err = self.run_pick(lambda n: (0.0, 0.0), stop_after="pre")
        self.assertIsNone(err)
        self.assertEqual(len(ev), 1, ev)
        for k in ("range_m", "spread_m", "rows", "from_depth"):
            self.assertIn(k, ev[0])
        self.assertLess(ev[0]["spread_m"], 0.003, ev[0])                            # one round thing
        self.assertLess(ev[0]["off_m"], 0.004, ev[0])
        h = actions._held(config.session())[0]
        T, _ = arm.tool()
        self.assertLess(np.linalg.norm(T - grasp_poses(h)["pre"][0]), 0.002)       # at pre

    def test_find_36_mm_off_the_look_from_pre_is_taken(self):
        # the find 36 mm off (Snorlax 2026-12-08: +32 mm x, -17 mm y); the look from in front right: moved there, in
        sc, arm, g, ev, steps, err = self.run_pick(
            lambda n: (-0.032, 0.017) if n == "can" else (0.0, 0.0), stop_after="hold", stop_at=0.18)
        self.assertIsNone(err)
        self.assertEqual(len(ev), 1, ev)
        self.assertAlmostEqual(ev[0]["off_m"], 0.0362, delta=0.004)
        s = config.session()
        self.assertTrue(s["holding"])
        h = actions._held(s)[0]
        self.assertLess(np.linalg.norm(h.p[:2] - np.asarray(sc.can_xy)), 0.004, h.p)

    def test_not_seen_from_pre_keeps_the_find(self):
        sc, arm, g, ev, steps, err = self.run_pick(lambda n: (0.0, 0.0), stop_after="pre", seen=False)
        self.assertIsNone(err)
        self.assertEqual(ev[0]["seen"], False)
        h = actions._held(config.session())[0]
        self.assertLess(np.linalg.norm(h.p[:2] - np.asarray(sc.can_xy)), 0.004, h.p)

    def test_beyond_max_m_refused_in_can_words(self):
        sc, arm, g, ev, steps, err = self.run_pick(lambda n: (0.0, 0.0) if n == "can" else (0.07, 0.0),
                                                   stop_after="hold")
        self.assertIsNotNone(err)
        self.assertEqual(len(ev), 1)
        self.assertIn("at most 60", str(err))
        self.assertIn("the can not lined up", str(err))
        said = ui_text.pick_retry("pickup_failed", str(err))
        self.assertIn("can", said)
        self.assertNotIn("handle", said)
        self.assertFalse(config.session().get("holding"))
        self.assertTrue(all(p == CLOSED for p, _, _ in g.grips), g.grips)          # never opened, never went in


class Scan(unittest.TestCase):
    """drink_scan captured: the look over the whole table first and the can found there -- no look at the tapped cup.
    The planner refusing the scan's pose, or no can seen from it: the look at the tapped cup (here, no tap: drink_gaze),
    as without a scan."""

    def setUp(self):
        from rammp_feeding.config import state_dir
        self.f = state_dir() / "drink_scan.json"                    # (the test site's scan: drink_gaze's view)
        self.f.write_text(json.dumps(dict(label="drink_scan (test)", joints_deg=captured("drink_gaze"))))

    def tearDown(self):
        self.f.unlink()

    def run_pick(self, refuse=False, miss_first=False, tracked=None):
        sc, robot, arm, g = setup(stop_at=0.18)
        labels, real_travel, real_find = [], actions._travel, can.find
        calls = []

        def travel(arm_, goal, label, **kw):
            labels.append(label)
            if refuse and label == "to look over the table" and (refuse == "both" or not kw.get("pose")):
                raise PlanError("cuRobo: goal collides with seat (test)")
            return real_travel(arm_, goal, label, **kw)

        def find(*a, **kw):
            calls.append(kw)
            if miss_first and len(calls) == 1:
                raise RuntimeError("SAM3 found no can (test)")
            return real_find(*a, **kw)
        loc = (lambda robot_: dict(xy=tracked, instance_id="drink_cup_7")) if tracked else \
            (lambda robot_: dict(none="no selection kept (test)"))
        with mock.patch.object(actions, "_travel", travel), mock.patch.object(can, "find", find), \
                mock.patch("rammp_drinking.gaze.locate", loc):
            actions.pick_up(robot, arm, g, stop_after="hold")
        s = config.session()
        h = actions._held(s)[0]
        self.assertTrue(s["holding"])
        self.assertLess(np.linalg.norm(h.p[:2] - np.asarray(sc.can_xy)), 0.004, h.p)
        return s, labels, calls

    def test_found_from_the_look_over_the_table(self):
        s, labels, calls = self.run_pick()
        self.assertEqual(s["gaze"]["source"], "scan")
        self.assertEqual(labels[0], "to look over the table")
        self.assertNotIn("to drink_gaze", labels)
        self.assertIsNone(calls[0]["near_xy"])                       # (no tap: SAM3's best)

    def test_nearest_the_tapped_cup_the_tracker_reads_off(self):
        s, labels, calls = self.run_pick(tracked=[0.98, -0.05])      # the tracker 0.18 m out (odom3d's +x bias)
        self.assertEqual(s["gaze"]["source"], "scan")
        self.assertEqual(calls[0]["near_xy"], [0.98, -0.05])
        self.assertIsNone(calls[0].get("near_m"))                    # (the nearest: no limit on how far)

    def test_scan_shape_refused_its_view_planned(self):
        s, labels, calls = self.run_pick(refuse="joints")
        self.assertEqual(labels[:2], ["to look over the table", "to look over the table"])
        self.assertEqual(s["gaze"]["source"], "scan")

    def test_scan_refused_by_the_planner_looks_at_the_cup(self):
        s, labels, calls = self.run_pick(refuse="both")
        self.assertEqual(labels[:3], ["to look over the table", "to look over the table", "to drink_gaze"])
        self.assertEqual(s["gaze"]["source"], "captured")

    def test_no_can_seen_from_the_scan_looks_at_the_cup(self):
        s, labels, calls = self.run_pick(miss_first=True)
        self.assertEqual(labels[:2], ["to look over the table", "to drink_gaze"])
        self.assertEqual(s["gaze"]["source"], "captured")
        self.assertEqual(len(calls), 2)

    def test_mug_never_scans(self):
        cfg["drinking"]["vessel"] = "mug"
        try:
            self.assertFalse(actions._scan_on())
        finally:
            cfg["drinking"]["vessel"] = "can"

    def test_merge_candidates_deduplicates_and_picks_closest_to_base(self):
        """Multi-view scan merge collapses duplicate detections of the same can (keeping tighter spread) and
        orders by distance to the robot base when no drink was tapped (e.g. tapped food container)."""
        c_far = dict(xy=[0.78, 0.25], tz=0.155, points=40, score=0.98, depth=dict(spread_m=0.001))
        c_near_noisy = dict(xy=[0.56, 0.14], tz=0.155, points=30, score=0.92, depth=dict(spread_m=0.004))
        c_near_clean = dict(xy=[0.555, 0.15], tz=0.155, points=55, score=0.95, depth=dict(spread_m=0.001))
        merged = can.merge_candidates([c_far, c_near_noisy, c_near_clean], radius_m=0.0325,
                                      near_xy=None, prefer_closest=True)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["xy"], [0.555, 0.15])              # closest to base AND cleaner duplicate kept
        self.assertEqual(merged[1]["xy"], [0.78, 0.25])
        # When a tracked drink WAS tapped near the far can, near_xy still wins
        by_tap = can.merge_candidates([c_far, c_near_clean], radius_m=0.0325, near_xy=[0.80, 0.26])
        self.assertEqual(by_tap[0]["xy"], [0.78, 0.25])

    def test_horizontal_left_scan_sweeps_left_and_merges(self):
        """Configurable horizontal-left scan sweeps center + left_m stops, merges base-frame detections, and picks
        the closest reachable can to the arm base (even when only visible in the left stop)."""
        sc, robot, arm, g = setup(stop_at=0.18)
        labels, real_travel = [], actions._travel

        def travel(arm_, goal, label, **kw):
            labels.append(label)
            return real_travel(arm_, goal, label, **kw)

        # Simulate center view seeing only a far can; left stop seeing a closer can
        calls = []

        def fake_view(robot_, arm_, out=None, near_xy=None, near_m=None, name="can"):
            calls.append(name)
            rgb = np.zeros((100, 120, 3), np.uint8)
            mask = np.zeros((100, 120), bool)
            mask[30:70, 40:80] = True
            q = arm_.q()
            if name.endswith("_0"):
                cand = dict(xy=[0.84, 0.10], tz=sc.table_z, points=40, score=0.96, size_m=[0.130, 0.065],
                            label="can", mask=mask, q=q, how="center", measured=dict(height_m=0.13, radius_m=0.0325),
                            depth=dict(range_m=0.7, spread_m=0.001, rows=40, view_table_z=sc.table_z,
                                       from_depth=True, others=0))
                return [cand], rgb, None
            cand = dict(xy=[0.74, -0.05], tz=sc.table_z, points=45, score=0.94, size_m=[0.130, 0.065],
                        label="can", mask=mask, q=q, how="left", measured=dict(height_m=0.13, radius_m=0.0325),
                        depth=dict(range_m=0.6, spread_m=0.001, rows=45, view_table_z=sc.table_z,
                                   from_depth=True, others=0))
            return [cand], rgb, None

        loc = lambda robot_: dict(none="tapped food container (test)")
        with mock.patch.object(actions, "_travel", travel), \
                mock.patch.object(can, "_measure_view", fake_view), \
                mock.patch("rammp_drinking.gaze.locate", loc), \
                mock.patch.dict(cfg["drinking"]["can"]["scan"], {"left_m": 0.16, "steps": 1}):
            actions.pick_up(robot, arm, g, stop_after="find")
        self.assertEqual(calls, ["can_scan_0", "can_scan_1"])
        self.assertTrue(any("to scan left" in l for l in labels), labels)
        h = actions._held(config.session())[0]
        self.assertTrue(np.allclose(h.p[:2], [0.74, -0.05], atol=1e-3), h.p)   # closer can from left view chosen!

    def test_slice_vertical_joined_masks(self):
        from types import SimpleNamespace
        H, W = 400, 640
        m0 = np.zeros((2 * H, W), bool)
        m0[120:220, 200:260] = True                  # detection in top half (view 0)
        m1 = np.zeros((2 * H, W), bool)
        m1[H + 150:H + 250, 100:170] = True          # detection in bottom half (view 1)
        dets = [
            SimpleNamespace(label="can", score=0.95, box=[200, 120, 260, 220], mask=m0),
            SimpleNamespace(label="can", score=0.92, box=[100, 550, 170, 650], mask=m1),
        ]
        sliced = can._slice_vertical_detections(dets, H, W, 2)
        self.assertEqual(len(sliced), 2)
        self.assertEqual(len(sliced[0]), 1)
        self.assertEqual(len(sliced[1]), 1)
        self.assertEqual(sliced[0][0].mask.shape, (H, W))
        self.assertEqual(sliced[1][0].mask.shape, (H, W))
        self.assertEqual(sliced[0][0].box, [200.0, 120.0, 259.0, 219.0])
        self.assertEqual(sliced[1][0].box, [100.0, 150.0, 169.0, 249.0])


class MugUnchanged(unittest.TestCase):
    def test_mug_settings_as_before(self):
        cfg["drinking"]["vessel"] = "mug"
        try:
            self.assertFalse(vessel.is_can())
            self.assertIs(type(vessel.G()), type(config.D().grasp))
            self.assertEqual(dict(vessel.G()), dict(config.D().grasp))
            self.assertEqual(dict(vessel.M()), dict(config.D().mug))
            self.assertEqual(vessel.release_position(), CLOSED)
            self.assertEqual(vessel.face_m(), 0.0)
            self.assertIn("cup handle", ui_text.pick_retry("pickup_failed", "missed the handle: x"))
        finally:
            cfg["drinking"]["vessel"] = "can"


if __name__ == "__main__":
    unittest.main()
