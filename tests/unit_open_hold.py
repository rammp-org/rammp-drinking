"""The fingers opened fully on the handle (drinking.grasp.open_hold), offline on tests/cup_robot.py, from Snorlax's
2026-12-08 trial 21 (runs 20261208_004337_drink_pick and 004618): the owner's rule -- fully open AND the force on the
tool shows the handle bearing on them is held, the lift's still weight check then decides (lift_check on or off);
fully open with nothing on them stays a miss, as do the recorded stops outside the seated band.
(python3 tests/unit_open_hold.py)"""

from __future__ import annotations

import unittest
from contextlib import contextmanager

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import actions, config, pick_checks  # noqa: E402
from rammp_drinking.config import captured, cfg  # noqa: E402
from rammp_drinking.handle import Handle, grasp_poses  # noqa: E402
from rammp_drinking.mug import Gripper  # noqa: E402
from cup_robot import CupRobot, CupScene  # noqa: E402
from rammp_feeding import config as feeding_config  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402

feeding_config._set(cfg, "force.touch.blank_s", 0.0)   # (the fake arm runs ~10x real time: as tests/unit_force.py)
RNG = np.random.default_rng(5)
G = cfg.drinking.grasp
OPEN, CLOSED = float(G.gripper_open), float(G.gripper_closed)
CUP_N = np.array([0.0, 0.0, -7.0, 0.0, 0.0, 0.0])       # the cup's weight on the tool, carried (tests/unit_force.py's)

# Trial 21's recorded numbers (events.jsonl "seat"; the gripper reports in steps of 1/228)
TRY4_STOP = 0.6973683834075928                          # 004337 try 4, openings 1-3, then 0.00
TRY4_PUSH = (-0.8157869625517404, -0.9142068709162572, -0.6601386975911092)
RUN2_STOPS = (0.5789473652839661, 0.5482456088066101, 0.5482456088066101, 0.6271929740905762, 0.6140351295471191,
              0.5789473652839661, 0.5482456088066101, 0.5745614171028137, 0.5482456088066101, 0.5438596606254578)
RUN2_PUSH = (6.195, 7.380, 6.747, 3.331, 4.797, 7.333, 7.737, 6.840, 4.297, -1.017)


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
    return np.concatenate([RNG.normal(0.0, 0.1, 3), RNG.normal(0.0, 0.02, 3)])


def openings(*stops):
    """The fingers: each opening in the handle stops at the next of stops (the last repeated); closed, 1.0. Its
    position re-reader (held_check) reads the last stop while open, CLOSED after a close."""
    seq = list(stops)

    def grip(position, speed=None, force=None):
        grip.calls.append(position)
        if position != OPEN:
            grip.now = 1.0
            return 1.0
        grip.now = seq.pop(0) if len(seq) > 1 else seq[0]
        return grip.now
    grip.calls, grip.now = [], 1.0
    grip.position = lambda: grip.now
    return grip


def tool_z(r) -> float:
    return float(r.kin.fk(r.joints())[0][2])


def at_the_handle():
    """The fingers closed in the handle, up against it (the pick to `top`): (robot, arm, the height they held at)."""
    config.save_session({})
    robot = CupRobot(CupScene(), captured("home"))
    arm = Arm(robot, kin=robot.kin, held=Gripper())
    actions.pick_up(robot, arm, openings(0.53), stop_after="top")
    stood = grasp_poses(Handle.from_json(config.session()["handle"]))["inside_top"][0][2]
    return robot, arm, stood


def bearing(grip, stood, across_n=3.0, carried=True):
    """The tool's wrench: across_n across it while the fingers are open on the handle (a finger on a post), and the
    cup's weight once the fingers are 10 mm over where they held it (carried)."""
    def w(r):
        f = noise()
        if grip.calls[-1:] == [OPEN] and grip.now < 0.05:
            f = f + np.r_[0.0, across_n, 0.0, 0, 0, 0]
        if carried and tool_z(r) > stood + 0.010:
            f = f + CUP_N
        return f
    return w


class Verdict(unittest.TestCase):
    """pick_checks.open_hold and seat_verdict on the recorded readings."""

    def S(self, **kw):
        return dict(pick_checks.setting(G, "open_hold"), **kw)

    def test_the_defaults(self):
        self.assertEqual(pick_checks.setting(G, "open_hold"), dict(use=True, min_n=2.0))

    def test_no_force_read_is_not_held(self):
        self.assertFalse(pick_checks.open_hold(0.0, None, self.S())[0])

    def test_the_trials_still_arm_readings_are_nothing_between_them(self):
        # the push readings of trial 21 at rest-level: try 4's flanks and the in-band seat, -0.7 .. -1.0 N up
        for z in (*TRY4_PUSH, RUN2_PUSH[-1]):
            ok, n, words = pick_checks.open_hold(0.0, [0.0, 0.0, z], self.S())
            self.assertFalse(ok, z)
            self.assertIn("nothing between them", words)

    def test_the_handle_bearing_on_them_is_held(self):
        ok, n, words = pick_checks.open_hold(0.0, [0.4, 2.9, -0.6], self.S())
        self.assertTrue(ok)
        self.assertAlmostEqual(n, 3.0, places=1)
        self.assertIn("the handle bearing on the opened fingers", words)

    def test_off_is_every_full_opening_a_miss(self):
        self.assertFalse(pick_checks.open_hold(0.0, [0.0, 9.0, 0.0], self.S(use=False))[0])

    def test_the_trials_stops_against_the_band(self):
        S = pick_checks.setting(G, "seat")
        kinds = [pick_checks.seat_verdict(a, p, S)[1] for a, p in zip(RUN2_STOPS, RUN2_PUSH)]
        self.assertEqual(kinds, ["flank"] * 9 + ["seated"])                    # as the robot judged them
        self.assertEqual(pick_checks.seat_verdict(TRY4_STOP, TRY4_PUSH[0], S)[1], "flank")

    def test_the_stopgap_band_seats_the_count_over_it_not_a_flank(self):
        # stop_max 0.55: the gripper's 125/228 (0.548) is seated -- run 2's opening 2, not its 10th; try 4's 0.70 is not
        S = dict(pick_checks.setting(G, "seat"), stop_max=0.55, max_up_n=10.0)
        first = next(i for i, (a, p) in enumerate(zip(RUN2_STOPS, RUN2_PUSH)) if pick_checks.seat_verdict(a, p, S)[0])
        self.assertEqual(first + 1, 2)
        self.assertEqual(pick_checks.seat_verdict(TRY4_STOP, TRY4_PUSH[0], S)[1], "flank")


class OnTheArm(unittest.TestCase):
    def test_try_3_fully_open_nothing_on_them_is_a_miss_never_lifted(self):
        robot, arm, stood = at_the_handle()
        grip = openings(0.0)
        robot.wrench_fn = bearing(grip, stood, across_n=0.0, carried=False)
        with self.assertRaisesRegex(MoveError, r"missed the handle: the fingers opened fully \(0\.00\), 0\.\d N on them "
                                               r"\(at least 2\.0 .*\): nothing between them -- closed again and backed out"):
            actions.pick_up(robot, arm, grip, start_at="hold", stop_after="lift")
        self.assertEqual(grip.calls[-1], CLOSED)
        self.assertFalse(config.session().get("holding"))
        self.assertNotIn("lifted_joints", config.session())

    def test_fully_open_on_the_handle_its_weight_felt_is_held_lift_check_off(self):
        self.assertFalse(bool(cfg.drinking.lift_check.use))                    # (Snorlax's site: off)
        robot, arm, stood = at_the_handle()
        grip = openings(0.0)
        robot.wrench_fn = bearing(grip, stood)
        with self.assertLogs("rammp", "INFO") as logs:
            out = actions.pick_up(robot, arm, grip, start_at="hold", stop_after="lift")
        text = "\n".join(logs.output)
        self.assertTrue(out["holding"])
        s = config.session()
        self.assertTrue(s["held_open"])
        self.assertEqual(s["held_at"], 0.0)
        self.assertIn("lifted_joints", s)
        self.assertRegex(text, r"the fingers opened fully \(0\.00\) with 3\.\d N on them")
        self.assertRegex(text, r"the cup on the fingers: [67]\.\d N more down 15 mm up")      # (the still check ran)
        self.assertRegex(text, r"the cup in the fingers at the end of the lift: at 0\.0000")   # (open is its hold)

    def test_fully_open_on_the_handle_the_cup_not_rising_is_let_go_as_a_miss(self):
        robot, arm, stood = at_the_handle()
        grip = openings(0.0)
        robot.wrench_fn = bearing(grip, stood, carried=False)
        with self.assertRaisesRegex(MoveError, r"^missed the handle: the fingers opened fully and the cup did not rise "
                                               r"with the fingers: .* -- closed again and backed out$"):
            actions.pick_up(robot, arm, grip, start_at="hold", stop_after="carry")
        s = config.session()
        self.assertFalse(s["holding"])
        self.assertFalse(s["held_open"])
        self.assertNotIn("lifted_joints", s)
        self.assertEqual(grip.calls[-1], CLOSED)
        h = Handle.from_json(s["handle"])
        self.assertGreater(tool_z(robot), grasp_poses(h)["pre"][0][2] + 0.09)  # (backed out and up, clear of it)

    def test_try_4_three_flanks_then_fully_open_on_the_handle_is_held(self):
        # 004337 try 4: 0.70 three times (jiggled in place between), then the 4th opening went to 0.00
        robot, arm, stood = at_the_handle()
        grip = openings(TRY4_STOP, TRY4_STOP, TRY4_STOP, 0.0)
        robot.wrench_fn = bearing(grip, stood)
        actions.pick_up(robot, arm, grip, start_at="hold", stop_after="lift")
        self.assertEqual(grip.calls.count(OPEN), 4)
        self.assertTrue(config.session()["held_open"])
        self.assertTrue(config.session()["holding"])

    def test_an_in_band_seat_is_as_before(self):
        robot, arm, stood = at_the_handle()
        grip = openings(RUN2_STOPS[-1])
        robot.wrench_fn = lambda r: noise()
        with self.assertLogs("rammp", "INFO") as logs:
            actions.pick_up(robot, arm, grip, start_at="hold", stop_after="lift")
        self.assertFalse(config.session()["held_open"])
        self.assertNotIn("the cup on the fingers", "\n".join(logs.output))     # (lift_check off: no weight check)

    def test_off_every_full_opening_is_a_miss(self):
        robot, arm, stood = at_the_handle()
        grip = openings(0.0)
        robot.wrench_fn = bearing(grip, stood)
        with setting({"drinking.grasp.open_hold.use": False}):
            with self.assertRaisesRegex(MoveError, r"missed the handle: the fingers opened fully \(0\.00\).*open_hold off"):
                actions.pick_up(robot, arm, grip, start_at="hold", stop_after="lift")

    def test_open_hold_still_reads_force_when_seat_check_is_off(self):
        robot, arm, stood = at_the_handle()
        grip = openings(0.0)
        robot.wrench_fn = bearing(grip, stood)
        with setting({"drinking.grasp.seat.use": False, "drinking.lift_check.use": False,
                      "drinking.touch_bar.use": False}):
            out = actions.pick_up(robot, arm, grip, start_at="hold", stop_after="lift")
        self.assertTrue(out["holding"])
        self.assertTrue(config.session()["held_open"])


if __name__ == "__main__":
    unittest.main()
