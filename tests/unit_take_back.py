"""A sip that fails at the user takes the cup back to drink_hold whatever the failure is.

Before: only a MoveError did. A camera or driver error (RobotError) during the look or the approach skipped the
take-back, and the action ended with the cup in front of the user's face. A Stop (Cancelled) still leaves the arm where
it stopped.

    python tests/unit_take_back.py
"""
from __future__ import annotations

import unittest
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import actions  # noqa: E402
from rammp_drinking.config import cfg, captured  # noqa: E402
from fake_robot import FakeFace  # noqa: E402
from rammp_feeding import deliver  # noqa: E402
from rammp_feeding.arm import MoveError  # noqa: E402
from rammp_feeding.ros import RobotError  # noqa: E402
from unit_force import CUP_N, noise, picked  # noqa: E402


class Cancelled(Exception):
    """The engine's Stop, by its name (capability_engine.Cancelled: matched by name, as actions.py does)."""


def from_hold(arm) -> float:
    (T, _), (Tc, _) = arm.tool(), arm.tool(captured("drink_hold"))
    return float(np.linalg.norm(T - Tc))


def to_mouth(arm, sc) -> float:
    T, R = arm.tool()
    return float(np.linalg.norm(T + R @ np.asarray(cfg.drinking.mug.tip_in_tool_m, float) - np.asarray(sc.mouth, float)))


def then_raise(error: Exception):
    """deliver.approach run as it is, then error raised with the cup at the mouth."""
    real = deliver.approach

    def approach(arm, mouth):
        real(arm, mouth)
        raise error
    return mock.patch.object(deliver, "approach", approach)


class TakeBack(unittest.TestCase):
    def setUp(self):
        self.sc, self.robot, self.arm, _ = picked()
        self.robot.wrench_fn = lambda r: CUP_N + noise()

    def test_a_camera_error_at_the_look_takes_the_cup_back(self):
        face = FakeFace(self.robot)
        face.mouth = mock.Mock(side_effect=RobotError("no colour frame in 2.0 s"))
        face.find = mock.Mock(side_effect=RobotError("no colour frame in 2.0 s"))
        face.wait_open = mock.Mock(side_effect=RobotError("no colour frame in 2.0 s"))
        steps = []
        with self.assertRaisesRegex(RobotError, "no colour frame"):
            actions.give_sip(self.robot, self.arm, face, step=lambda name, frac, text: steps.append(name))
        self.assertLess(from_hold(self.arm), 0.003)                      # back at drink_hold, not at drink_deliver
        self.assertEqual(steps[-1], "back")                              # (the engine's _back_at_hold reads the stage)

    def test_a_driver_error_at_the_mouth_takes_the_cup_back(self):
        with then_raise(RobotError("the driver did not answer joint_states in 1.0 s")):
            with self.assertRaisesRegex(RobotError, "did not answer"):
                actions.give_sip(self.robot, self.arm, FakeFace(self.robot))
        self.assertLess(from_hold(self.arm), 0.003)

    def test_any_other_error_at_the_mouth_takes_the_cup_back(self):
        with then_raise(ValueError("a bad reading")):
            with self.assertRaisesRegex(ValueError, "a bad reading"):
                actions.give_sip(self.robot, self.arm, FakeFace(self.robot))
        self.assertLess(from_hold(self.arm), 0.003)

    def test_a_stop_at_the_mouth_leaves_the_arm_where_it_stopped(self):
        with then_raise(Cancelled("Stop")):
            with self.assertRaises(Cancelled):
                actions.give_sip(self.robot, self.arm, FakeFace(self.robot))
        self.assertLess(to_mouth(self.arm, self.sc), float(cfg.delivery.stop_m) + 0.01)   # still at the mouth
        self.assertGreater(from_hold(self.arm), 0.05)

    def test_a_take_back_that_fails_too_says_both(self):
        with then_raise(RobotError("the driver did not answer")), \
                mock.patch.object(actions, "back", side_effect=RobotError("still no answer")):
            with self.assertRaisesRegex(MoveError, "did not answer; then taking it back: still no answer"):
                actions.give_sip(self.robot, self.arm, FakeFace(self.robot))

    def test_a_stop_during_the_take_back_is_the_stop(self):
        with then_raise(RobotError("the driver did not answer")), \
                mock.patch.object(actions, "back", side_effect=Cancelled("Stop")):
            with self.assertRaises(Cancelled):
                actions.give_sip(self.robot, self.arm, FakeFace(self.robot))


if __name__ == "__main__":
    unittest.main(verbosity=2)
