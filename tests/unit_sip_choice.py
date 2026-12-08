"""give_sip's own buttons (drinking.sip.choice), offline: Give me a sip / Put the cup down before the cup goes to the
user, Another sip / Put the cup down after each sip, one sip as before with the choice off or no UI; and put_down_drink
with no cup in the gripper a Done that moves nothing. The engine's methods are loaded through `ast` (engine.py imports
the ROS packages at module level), the UI is a fake RunUI. (python3 tests/unit_sip_choice.py)"""

from __future__ import annotations

import ast
import types
import unittest
from contextlib import contextmanager
from pathlib import Path

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402

from rammp_drinking import config, ui_text  # noqa: E402
from rammp_drinking.config import cfg  # noqa: E402
from rammp_feeding import config as feeding_config  # noqa: E402

ENGINE_PY = Path(__file__).resolve().parents[1] / "rammp_drinking" / "engine.py"


class Cancelled(Exception):
    """capability_engine's Cancelled."""


def _load(methods=("_sips", "_ask_sip", "_choice", "_back_at_hold", "_already_down", "_label", "_notice_due")):
    """Drinking with only `methods` and its class-level assigns, plus engine.py's module-level button constants."""
    tree = ast.parse(ENGINE_PY.read_text())
    consts = [n for n in tree.body if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", "") in ("SIP_BUTTON", "ANOTHER_BUTTON", "RETRY_BUTTON", "PUT_DOWN_BUTTON", "RESEND_S")]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Drinking")
    cls.bases = []
    cls.body = [n for n in cls.body if (isinstance(n, ast.FunctionDef) and n.name in methods)
                or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("actions",))]
    scope = {"Action": lambda action_id, label, **kw: types.SimpleNamespace(action_id=action_id, label=label),
             "config": config, "ui_text": ui_text, "time": __import__("time"),
             "log": __import__("logging").getLogger("rammp"), "RunUI": FakeUI, "cancel_own_run": lambda e: None,
             "Cancelled": Cancelled}
    exec(compile(ast.fix_missing_locations(ast.Module(body=consts + [cls], type_ignores=[])), str(ENGINE_PY), "exec"),
         scope)
    return scope


class FakeUI:
    """RunUI's ask/done as the engine uses them: answers taken from `answers` in turn (None: no answer in time)."""
    last = None

    def __init__(self, ctx=None, title="", cancel=None, logger=None, answers=(), connected=True):
        self.answers, self.connected = list(answers), connected
        self.asked, self.notices = [], []
        FakeUI.last = self

    def ask(self, message, buttons, timeout_s=None, **kw):
        self.asked.append((message, [b["label"] for b in buttons], timeout_s))
        if not self.connected:
            return None
        return self.answers.pop(0) if self.answers else None

    def done(self, message, mock=False):
        self.notices.append(message)


class Ctx:
    def __init__(self):
        self.progress_items, self.checkpoints = [], 0

    def progress(self, phase, pct, message="", pausable=True):
        self.progress_items.append(phase)

    def checkpoint(self):
        self.checkpoints += 1


@contextmanager
def setting(key, value):
    old = cfg.get(key, KeyError)
    feeding_config._set(cfg, key, value)
    try:
        yield
    finally:
        feeding_config._set(cfg, key, old) if old is not KeyError else None


class Sips(unittest.TestCase):
    def setUp(self):
        scope = _load()
        self.node = scope["Drinking"].__new__(scope["Drinking"])
        self.node._holding = lambda: True
        self.ctx = Ctx()
        self.calls = []
        self.stage = ["setup"]

    def run_sips(self, answers, rcs=(0, 0, 0), connected=True):
        rcs = list(rcs)
        ui = FakeUI(answers=answers, connected=connected)

        def sip():
            self.calls.append("sip")
            rc = rcs.pop(0)
            if isinstance(rc, Exception):
                raise rc
            return rc

        def put_down():
            self.calls.append("put_down")
            return {"put_down": True, "step_end": "home"}
        return ui, self.node._sips(self.ctx, ui, sip, put_down, stage=lambda: self.stage[0])

    def test_put_the_cup_down_before_any_sip_moves_nothing_toward_the_user(self):
        ui, out = self.run_sips(["put_down"])
        self.assertEqual(self.calls, ["put_down"])
        self.assertEqual(out, {"sip_given": False, "sips": 0, "put_down": True})
        self.assertEqual(ui.asked[0][1], ["Give me a sip", "Put the cup down"])
        self.assertIn("back on the table", ui_text.done("give_sip", out, choice=True))

    def test_a_sip_then_another_then_put_down(self):
        ui, out = self.run_sips(["sip", "sip", "put_down"])
        self.assertEqual(self.calls, ["sip", "sip", "put_down"])
        self.assertEqual(out, {"sip_given": True, "sips": 2, "put_down": True})
        self.assertEqual([a[1][0] for a in ui.asked], ["Give me a sip", "Another sip", "Another sip"])

    def test_after_a_declined_sip_the_choice_says_so(self):
        ui, out = self.run_sips(["sip", "put_down"], rcs=(7,))
        self.assertEqual(out, {"sip_given": False, "sips": 0, "put_down": True, "declined": True})
        self.assertIn("No open mouth", ui.asked[1][0])
        self.assertIn("still in the gripper", ui.asked[1][0])

    def test_no_answer_asks_again_first_soon_then_every_poll(self):
        with setting("drinking.sip.choice.poll_s", 12.0):
            ui, out = self.run_sips([None, None, "put_down"])
        self.assertEqual([a[2] for a in ui.asked], [1.0, 12.0, 12.0])  # (the first re-sent after RESEND_S, once)
        self.assertEqual(self.ctx.progress_items, ["choice"] * 3)        # a heartbeat before every ask
        self.assertEqual(self.calls, ["put_down"])

    def test_no_ui_one_sip_as_before(self):
        ui, out = self.run_sips([], connected=False)
        self.assertEqual(self.calls, ["sip"])
        self.assertEqual(out, {"sip_given": True, "sips": 1})

    def test_choice_off_one_sip_as_before(self):
        with setting("drinking.sip.choice.use", False):
            ui, out = self.run_sips(["put_down"])
        self.assertEqual(ui.asked, [])
        self.assertEqual(self.calls, ["sip"])
        self.assertEqual(out, {"sip_given": True})
        with setting("drinking.sip.choice.use", False):
            ui, out = self.run_sips([], rcs=(7,))
        self.assertEqual(out, {"sip_given": False, "declined": True})

    def test_on_by_default_in_code_too(self):
        from unittest import mock
        with mock.patch.object(config, "D", lambda: {}):                # (an older image's drinking.yaml: no sip)
            self.assertEqual(self.node._choice(), {"use": True, "poll_s": 30.0, "timeout_s": 120.0})
        self.assertTrue(cfg.get("drinking.sip.choice.use"))           # (and in config/drinking.yaml)

    def test_stop_while_asked_is_a_cancel(self):
        ui = FakeUI(answers=[])

        def stop(*a, **k):
            raise Cancelled()
        ui.ask = stop
        with self.assertRaises(Cancelled):
            self.node._sips(self.ctx, ui, lambda: self.calls.append("sip"), lambda: self.calls.append("put_down"))
        self.assertEqual(self.calls, [])


    def test_a_sip_that_failed_with_the_cup_taken_back_asks_again(self):
        self.stage = ["back"]
        e = RuntimeError("the approach: IK fails at 89% (joint 2 at -61.6 deg there) -- the user out of reach from here")
        ui, out = self.run_sips(["sip", "sip", "put_down"], rcs=(e, 0))
        self.assertEqual(self.calls, ["sip", "sip", "put_down"])
        self.assertEqual(ui.asked[1][1], ["Try the sip again", "Put the cup down"])
        self.assertIn("couldn't reach your mouth", ui.asked[1][0])
        self.assertIn("still in the gripper", ui.asked[1][0])
        self.assertEqual(ui.asked[2][1][0], "Another sip")
        self.assertEqual(out["sips"], 1)
        self.assertTrue(out["put_down"])

    def test_a_failed_sip_then_put_down_says_both(self):
        self.stage = ["back"]
        ui, out = self.run_sips(["sip", "put_down"], rcs=(RuntimeError("approach STOPPED: 2.4 N back"),))
        self.assertEqual(self.calls, ["sip", "put_down"])
        self.assertIn("approach STOPPED", out["sip_failed"])
        self.assertIn("back on the table", ui_text.done("give_sip", out, choice=True))

    def test_a_failure_not_back_at_hold_is_raised(self):
        for stage, e in (("swing", RuntimeError("to drink_deliver: no path")),
                         ("back", RuntimeError("approach STOPPED; then taking it back: no path")),
                         ("back", type("CupLost", (RuntimeError,), {})("the cup is not held"))):
            self.stage, self.calls = [stage], []
            with self.assertRaises(RuntimeError):
                self.run_sips(["sip", "put_down"], rcs=(e,))
            self.assertEqual(self.calls, ["sip"])

    def test_a_failure_is_raised_as_before_with_the_choice_off_or_no_ui(self):
        self.stage = ["back"]
        with setting("drinking.sip.choice.use", False):
            with self.assertRaises(RuntimeError):
                self.run_sips([], rcs=(RuntimeError("approach STOPPED"),))
        with self.assertRaises(RuntimeError):
            self.run_sips([], rcs=(RuntimeError("approach STOPPED"),), connected=False)

    def test_nothing_tapped_puts_the_cup_down(self):
        with setting("drinking.sip.choice.timeout_s", 0.0):
            ui, out = self.run_sips([None, None])
        self.assertEqual(self.calls, ["put_down"])
        self.assertTrue(out["put_down"])


class AlreadyDown(unittest.TestCase):
    def test_put_down_with_no_cup_is_done_and_moves_nothing(self):
        scope = _load()
        node = scope["Drinking"].__new__(scope["Drinking"])
        ctx = Ctx()
        out = node._already_down(ctx, "put_down_drink")
        self.assertEqual(out, {"put_down": True, "already_down": True})
        self.assertEqual(FakeUI.last.notices, [ui_text.ALREADY_DOWN])
        self.assertEqual(ctx.progress_items, ["done"])                 # (the notice's heartbeat)

    def test_a_pick_with_the_fork_held_is_refused_before_anything_moves(self):
        """(held_state's gate: the orchestrator against the fingers, tests/unit_held_state.py) before the run starts."""
        src = ENGINE_PY.read_text()
        gate = src.index("holding = self._held_gate(ctx, action_id, holding)")
        self.assertLess(gate, src.index("self._said_holding = holding"))
        body = src[src.index("    def _held_gate("):]
        self.assertIn('"fork_held"', body[:body.index("\n    def ", 10)])

    def test_execute_takes_it_before_the_not_holding_refusal(self):
        src = ENGINE_PY.read_text()
        self.assertLess(src.index("self._already_down(ctx, action_id)"), src.index('"already_holding" if holding'))


    def test_a_pick_with_the_cup_held_becomes_the_sip_choice(self):
        src = ENGINE_PY.read_text()
        remap = src.index('if action_id in ("pick_up_drink", "drink") and holding and self._choice()["use"]:')
        self.assertLess(remap, src.index('action_id = "give_sip"'))
        self.assertLess(src.index('action_id = "give_sip"'), src.index("needs_empty = action_id in"))


class Words(unittest.TestCase):
    def test_the_pick_says_what_take_a_sip_offers(self):
        self.assertIn("put down", ui_text.done("pick_up_drink", {"holding": True}, choice=True))
        self.assertNotIn("put down", ui_text.done("pick_up_drink", {"holding": True}))

    def test_a_sip_kept_holding_is_said_as_before(self):
        self.assertIn("still holds the cup", ui_text.done("give_sip", {"sip_given": True, "sips": 1}, choice=True))


class MouthCheck(unittest.TestCase):
    """drinking.sip.max_from_last_m / mouth_box_m: the 2026-12-07 reading 0.6 m from the seated user's ignored."""
    SEATED, FAR = (-0.253, -0.311, 0.686), (-0.519, -0.863, 0.912)

    def setUp(self):
        import json
        import time as _time
        from rammp_drinking import mouth_check
        from rammp_feeding import deliver, record, scene
        self.M, self.deliver = mouth_check, deliver
        self.file = deliver._last_mouth_file()
        self.file.write_text(json.dumps({"mouth": list(self.SEATED), "t": _time.time()}))
        self.addCleanup(lambda: self.file.unlink() if self.file.exists() else None)
        from unittest import mock
        for target, name, value in ((record, "event", lambda *a, **k: None), (scene, "measured_mouth", lambda *a: None)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.arm = types.SimpleNamespace(tool=lambda: (np.zeros(3), np.eye(3)), moves=[])
        self.arm.straight = lambda *a, **k: self.arm.moves.append(a)

    def observe(self, readings, timeout_s=5.0):
        from unittest import mock
        readings = list(readings)

        def fake(robot, arm, face, out, wait_open, open_timeout_s):
            rc, m = readings.pop(0)
            if m is not None:
                self.deliver._save_mouth(np.array(m, float), None)      # (as observe_mouth does)
            return rc, None if m is None else np.array(m, float)
        with mock.patch.object(self.deliver, "observe_mouth", fake):
            return self.M.observe(None, self.arm, None, None, True, timeout_s)

    def test_the_far_reading_is_ignored_and_the_next_taken(self):
        rc, mouth = self.observe([(0, self.FAR), (0, (-0.26, -0.30, 0.69))])
        self.assertEqual(rc, 0)
        np.testing.assert_allclose(mouth, (-0.26, -0.30, 0.69))

    def test_only_far_readings_until_the_wait_runs_out_is_no_open_mouth(self):
        rc, mouth = self.observe([(0, self.FAR)], timeout_s=0.0)
        self.assertEqual((rc, mouth), (7, None))
        np.testing.assert_allclose(self.deliver._load_mouth(None), self.SEATED)   # (the last accepted kept)

    def test_no_open_mouth_passes_through(self):
        self.assertEqual(self.observe([(7, None)]), (7, None))

    def test_near_or_no_last_mouth_taken_as_before(self):
        rc, mouth = self.observe([(0, (-0.30, -0.35, 0.70))])
        self.assertEqual(rc, 0)
        self.file.unlink()
        rc, mouth = self.observe([(0, self.FAR)])
        self.assertEqual(rc, 0)

    def test_the_chair_box(self):
        S = {"max_from_last_m": None, "box": [[-0.5, -0.6, 0.5], [0.0, 0.0, 0.9]]}
        self.assertIsNone(self.M.implausible(self.SEATED, None, S))
        self.assertIn("mouth_box_m", self.M.implausible(self.FAR, None, S))

    def test_an_old_last_mouth_is_not_used(self):
        text, last = self.M.last_mouth(10.0, now=__import__("time").time() + 3600)
        self.assertIsNotNone(text)
        self.assertIsNone(last)


class UiGoal(unittest.TestCase):
    """rammp_feeding 0.8.18's re-send (rammp_drinking.ui_goal): an update refused "no active RequestUserInput goal"
    against the goal still held is sent again to it, not dropped for a new goal the bridge would reject."""

    def setUp(self):
        import threading
        from rammp_drinking import ui_goal
        self.G = ui_goal
        self.supers, self.updates = [], []
        outer = self

        class Base:
            def _ui_on_update_response(self, run, token, goal_handle, future):
                outer.supers.append(goal_handle)

            def _ui_update_panel(self, ctx, panel_json=None, objects=None, selected_instance_id=None):
                outer.updates.append(panel_json)

        class Engine(ui_goal.UiGoalRetry, Base):
            pass
        self.engine = Engine()
        self.goal = object()
        self.run = types.SimpleNamespace(ui_lock=threading.Lock(), ui_closed=False, ui_goal_handle=self.goal,
                                         ui_desired_state={"panel_json": '{"message": "Try the sip again?"}'})
        from unittest import mock
        patcher = mock.patch.object(ui_goal, "UI_UPDATE_RETRY_S", (0.0, 0.0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def refused(self, message="no active RequestUserInput goal"):
        future = types.SimpleNamespace(result=lambda: types.SimpleNamespace(accepted=False, message=message))
        self.engine._ui_on_update_response(self.run, b"t", self.goal, future)
        __import__("time").sleep(0.1)

    def test_sent_again_to_the_goal_held_then_the_library_reopen(self):
        self.refused()
        self.refused()
        self.assertEqual(self.updates, [{"message": "Try the sip again?"}] * 2)
        self.assertEqual(self.supers, [])
        self.refused()                                             # (the retries spent: the library's own reopen)
        self.assertEqual(self.supers, [self.goal])

    def test_other_refusals_go_to_the_library(self):
        self.refused("token doesn't match")
        self.assertEqual((self.updates, self.supers), ([], [self.goal]))

    def test_the_engine_uses_it(self):
        self.assertIn("class Drinking(UiGoalRetry, CapabilityEngine)", ENGINE_PY.read_text())


if __name__ == "__main__":
    unittest.main()
