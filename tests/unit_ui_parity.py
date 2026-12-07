"""Unit tests for drinking UI parity: WristView live overlay, _SipPress carry/mouth panel, _pick_loop retries,
continuous drink flow (first_immediate + finish_put_down), _require_session, and location-aware ui_text.
(python3 tests/unit_ui_parity.py)"""

from __future__ import annotations

import ast
import threading
import types
import unittest
from pathlib import Path

import fixture  # noqa: F401
import numpy as np  # noqa: E402

from rammp_drinking import config, handle, ui_goal, ui_text, wrist_view  # noqa: E402

ENGINE_PY = Path(__file__).resolve().parents[1] / "rammp_drinking" / "engine.py"


class Cancelled(Exception):
    pass


class EngineError(Exception):
    def __init__(self, error_code, message, recoverable=False):
        super().__init__(message)
        self.error_code = error_code
        self.recoverable = recoverable


def _load_engine():
    tree = ast.parse(ENGINE_PY.read_text())
    keep_assigns = {
        "CODES", "SIP_BUTTON", "ANOTHER_BUTTON", "RETRY_BUTTON", "PUT_DOWN_BUTTON",
        "DONE_SIP_BUTTON", "NOT_NOW_BUTTON", "CANCEL_SIP_BUTTON", "TRY_PICK_BUTTON",
        "CANCEL_PICK_BUTTON", "NO_SESSION_TOKEN", "RESEND_S", "REPEAT_AT",
    }
    keep_classes = {"CancelSip", "_SipPress"}
    keep_methods = {
        "_sips", "_ask_sip", "_ask_choice", "_choice", "_back_at_hold",
        "_pick_retryable", "_pick_loop", "_require_session", "_label", "_near_user",
    }
    body = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in keep_assigns:
            body.append(n)
        elif isinstance(n, ast.ClassDef) and n.name in keep_classes:
            body.append(n)
        elif isinstance(n, ast.ClassDef) and n.name == "Drinking":
            n.bases = []
            n.body = [m for m in n.body if (isinstance(m, ast.FunctionDef) and m.name in keep_methods)
                      or (isinstance(m, ast.Assign) and getattr(m.targets[0], "id", "") == "actions")]
            body.append(n)
    scope = {
        "Action": lambda action_id, label, **kw: types.SimpleNamespace(action_id=action_id, label=label),
        "config": config, "ui_text": ui_text, "time": __import__("time"), "threading": threading,
        "log": __import__("logging").getLogger("rammp"), "Cancelled": Cancelled, "EngineError": EngineError,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(ENGINE_PY), "exec"), scope)
    return scope


class FakePanelUI:
    def __init__(self, answers=(), connected=True):
        self.answers, self.connected = list(answers), connected
        self.asked, self.sent, self.quieted, self.stopped = [], [], 0, 0

    def ask(self, message, buttons, timeout_s=None, **kw):
        self.asked.append((message, buttons, timeout_s))
        if not self.connected:
            return None
        return self.answers.pop(0) if self.answers else None

    def quiet(self):
        self.quieted += 1

    def send(self, message, buttons):
        self.sent.append((message, [b["button_id"] for b in buttons]))

    def _stop(self):
        self.stopped += 1


class FakeCtx:
    def __init__(self, events=()):
        self.events = list(events)
        self.progress_items = []
        self._cancelled = False

    def poll_ui_event(self):
        return self.events.pop(0) if self.events else None

    def cancelled(self):
        return self._cancelled

    def checkpoint(self):
        if self._cancelled:
            raise Cancelled()

    def progress(self, phase, pct, message="", pausable=True):
        self.progress_items.append((phase, pct))


class SipPressTests(unittest.TestCase):
    def setUp(self):
        self.scope = _load_engine()
        self.SipPress = self.scope["_SipPress"]
        self.CancelSip = self.scope["CancelSip"]

    def test_carry_cancel_sip_raises_once(self):
        ui = FakePanelUI()
        ctx = FakeCtx(events=[{"type": "button", "button_id": "cancel_sip"}])
        p = self.SipPress(ui, ctx)
        p.update("Bringing the drink over")
        self.assertEqual(ui.sent[-1], ("Bringing the drink over", ["cancel_sip", "stop"]))
        p.poll_once()
        with self.assertRaises(self.CancelSip):
            p.raise_if_cancelled()
        p.raise_if_cancelled()  # only raised once

    def test_mouth_buttons_done_and_not_now(self):
        for btn in ("done", "not_now"):
            ui = FakePanelUI()
            ctx = FakeCtx(events=[None, {"type": "button", "button_id": btn}])
            p = self.SipPress(ui, ctx)
            self.assertIsNone(p())  # shows mouth panel
            self.assertEqual(ui.sent[-1], (ui_text.AT_MOUTH, ["done", "not_now", "stop"]))
            p.t_poll = 0.0
            self.assertEqual(p(), btn)

    def test_stop_button_cancels(self):
        ui = FakePanelUI()
        ctx = FakeCtx(events=[{"type": "button", "button_id": "stop"}])
        p = self.SipPress(ui, ctx)
        with self.assertRaises(Cancelled):
            p.poll_once()
        self.assertEqual(ui.stopped, 1)


class DrinkFlowTests(unittest.TestCase):
    def setUp(self):
        self.scope = _load_engine()
        self.node = self.scope["Drinking"].__new__(self.scope["Drinking"])
        self.node._holding = lambda: False

    def test_continuous_drink_first_immediate_and_always_puts_down(self):
        self.node._holding = lambda: True
        ui = FakePanelUI(answers=["sip", "put_down"])
        ctx = FakeCtx()
        calls = []
        rcs = [0, 8]  # first sip succeeds, second sip tapped Not now (rc=8)

        def sip():
            calls.append("sip")
            return rcs.pop(0)

        def put_down():
            calls.append("put_down")
            return {"put_down": True}

        out = self.node._sips(ctx, ui, sip, put_down, first_immediate=True, finish_put_down=True)
        self.assertEqual(calls, ["sip", "sip", "put_down"])
        self.assertEqual(out, {"sip_given": True, "sips": 1, "put_down": True})
        self.assertEqual(len(ui.asked), 2)
        self.assertTrue(ui.asked[0][1][0].get("default"))
        self.assertIn("Sip cancelled", ui.asked[1][0])

    def test_pick_loop_retries_clean_miss_and_escalates(self):
        ui = FakePanelUI(answers=["retry", "retry", "retry", "cancel"])
        ctx = FakeCtx()
        calls = [0]
        high_pct = [0.62]

        def fail_pick():
            calls[0] += 1
            raise RuntimeError("missed the handle")

        with self.assertRaises(EngineError) as cm:
            self.node._pick_loop(ctx, ui, fail_pick, stage=lambda: "grasp", high_pct=high_pct)
        self.assertTrue(cm.exception.recoverable)
        self.assertEqual(cm.exception.error_code, "pickup_failed")
        self.assertEqual(calls[0], 4)
        self.assertNotIn("3 times", ui.asked[0][0])
        self.assertIn("3 times", ui.asked[2][0])
        # Prompt progress stays monotonic at high_pct (never drops to 0.5).
        self.assertTrue(all(p >= 0.62 for _, p in ctx.progress_items))

    def test_pick_retryable_rejects_driver_abort_estop_and_insert_contact(self):
        for st in ("find", "gaze", "grasp"):
            self.assertFalse(self.node._pick_retryable(RuntimeError("e-stop active"), st))
            self.assertFalse(self.node._pick_retryable(RuntimeError("driver aborted trajectory"), st))
        # Contact on insert guard means the cup may have moved -> never auto-offered as a blind retry
        self.assertFalse(self.node._pick_retryable(RuntimeError("met the handle on the way in"), "grasp"))
        self.assertTrue(self.node._pick_retryable(RuntimeError("SAM3 found no cup handle"), "find"))
        self.assertTrue(self.node._pick_retryable(RuntimeError("missed the handle"), "grasp"))

    def test_back_at_hold_rejects_failed_take_back_at_mouth(self):
        self.node._holding = lambda: True
        self.assertFalse(self.node._back_at_hold(RuntimeError("cancel sip; then taking it back: blocked"), "back"))
        self.assertFalse(self.node._back_at_hold(RuntimeError("no open mouth; then taking it back: blocked"), "back"))
        self.assertTrue(self.node._back_at_hold(RuntimeError("mouth closed during approach"), "back"))

    def test_near_user_reads_cached_joint_after_cancel_and_falls_back_when_absent(self):
        # Real Robot.joint_sample() calls check() and raises Cancelled after Stop; _near_user must read robot._joint
        # directly and never call joint_sample() or arm.q().
        from unittest import mock
        from rammp_drinking import actions

        def boom():
            raise Cancelled()

        seen_q = []
        arm = types.SimpleNamespace(
            q=boom,
            robot=types.SimpleNamespace(
                joint_sample=boom,
                _joint=(1.0, np.radians([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]), np.zeros(7)),
            ),
        )
        with mock.patch.object(actions, "at_user", side_effect=lambda a, q=None: (seen_q.append(q), True)[1]):
            self.assertTrue(self.node._near_user(arm, stage="grasp"))
        self.assertEqual(len(seen_q), 1)
        self.assertAlmostEqual(seen_q[0][0], 10.0, places=5)
        self.assertAlmostEqual(seen_q[0][6], 70.0, places=5)

        # Without a cached _joint sample -> falls back to stage (including mid-swing toward user).
        arm_no_cache = types.SimpleNamespace(q=boom, robot=types.SimpleNamespace(joint_sample=boom, _joint=None))
        self.assertTrue(self.node._near_user(arm_no_cache, stage="swing"))
        self.assertTrue(self.node._near_user(arm_no_cache, stage="approach"))
        self.assertFalse(self.node._near_user(arm_no_cache, stage="grasp"))

    def test_cancel_sip_wraps_user_boxes_and_clears_measured_mouth_in_finally(self):
        # Verify engine.py puts user_boxes_from_last_mouth inside the CancelSip try/except MoveError/finally block
        tree = ast.parse(ENGINE_PY.read_text())
        found_finally = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and getattr(node.type, "id", "") == "CancelSip":
                for sub in node.body:
                    if isinstance(sub, ast.Try) and sub.finalbody:
                        body_src = ast.unparse(sub.body)
                        fin_src = ast.unparse(sub.finalbody)
                        if ("actions.user_boxes_from_last_mouth(" in body_src
                                and "actions.back(" in body_src
                                and "scene.measured_mouth(None)" in fin_src):
                            found_finally = True
        self.assertTrue(found_finally, "CancelSip must check user_boxes inside try and clear measured_mouth in finally")

    def test_ask_sip_progress_monotonic_with_high_pct(self):
        self.node._holding = lambda: True
        ui = FakePanelUI(answers=["sip", "put_down"])
        ctx = FakeCtx()
        high_pct = [0.75]
        out = self.node._sips(ctx, ui, lambda: 0, lambda: {"put_down": True},
                              first_immediate=True, finish_put_down=True, high_pct=high_pct)
        self.assertEqual(out["sips"], 2)
        self.assertEqual(len(ctx.progress_items), 2)
        self.assertTrue(all(p >= 0.75 for _, p in ctx.progress_items))

    def test_pick_loop_does_not_swallow_robot_error(self):
        ui = FakePanelUI(answers=["retry"])
        ctx = FakeCtx()
        RobotError = type("RobotError", (RuntimeError,), {})
        with self.assertRaises(RobotError):
            self.node._pick_loop(ctx, ui, lambda: (_ for _ in ()).throw(RobotError("down")), stage=lambda: "grasp")

    def test_require_session_refuses_zero_token_when_orchestrated(self):
        self.node.orchestrated = True
        self.node._assigned_token = bytes(16)
        with self.assertRaises(EngineError) as cm:
            self.node._require_session("drink")
        self.assertEqual(cm.exception.error_code, "no_session_token")
        self.assertTrue(cm.exception.recoverable)
        self.node._assigned_token = b"\x01" + bytes(15)
        self.node._require_session("drink")


class WristViewTests(unittest.TestCase):
    def test_draw_produces_800x500_with_green_tint_and_yellow_outline(self):
        from rammp_feeding import scene

        class FakeCam:
            def pixel(self, pc):
                fx = fy = 400.0
                cx, cy = 320.0, 200.0
                return fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy

        arm = types.SimpleNamespace(cam=FakeCam())
        orig = scene.camera_pose
        scene.camera_pose = lambda a, q: (np.zeros(3), np.eye(3))
        try:
            wv = wrist_view.WristView(ui=None, robot=None, arm=arm, start=False)
            rgb = np.full((400, 640, 3), 100, dtype=np.uint8)
            mask = np.zeros((400, 640), dtype=bool)
            mask[150:250, 270:370] = True
            h = handle.Handle(np.array([0.0, 0.0, 0.35]), np.eye(3), points=500, score=0.9, size_m=[0.08, 0.06])
            h._view = types.SimpleNamespace(mask=mask, q=[0.0] * 7, window_m=[0.08, 0.05])
            wv.aim(h)
            with wv._lock:
                state = dict(wv._state)
            out = wv.draw(rgb, [0.0] * 7, state)
            self.assertEqual(out.shape, (500, 800, 3))
            # green tint applied on mask pixels (G > R)
            self.assertGreater(int(out[:, :, 1].max()), 140)
            # yellow outline drawn (R=255, G=230, B=60)
            yellow = (out[:, :, 0] > 230) & (out[:, :, 1] > 200) & (out[:, :, 2] < 90)
            self.assertGreater(int(yellow.sum()), 200)
        finally:
            scene.camera_pose = orig


class TextAndGoalTests(unittest.TestCase):
    def test_location_aware_failure_and_stopped_note(self):
        msg_near = ui_text.failure("delivery_failed", "approach STOPPED", held=True, near_user=True)
        self.assertIn("near your face", msg_near)
        self.assertIn("Put the drink down", msg_near)
        msg_away = ui_text.failure("delivery_failed", "approach STOPPED", held=True, near_user=False)
        self.assertNotIn("near your face", msg_away)
        self.assertIn("Put the drink down", msg_away)
        self.assertNotIn("docs/porting.md", ui_text.failure("not_set_up", "missing pose", moved=False))
        self.assertIsNone(ui_text.stopped_note(False))
        self.assertIn("near your face", ui_text.stopped_note(True, near_user=True))
        self.assertIn("Put the drink down", ui_text.stopped_note(True, near_user=False))
        # drink Done wording distinguishes timeout (declined) from Not now / Cancel sip / failed sip
        self.assertIn("No open mouth was seen in time",
                      ui_text.done("drink", {"sip_given": False, "sips": 0, "declined": True, "put_down": True}))
        self.assertNotIn("No open mouth",
                         ui_text.done("drink", {"sip_given": False, "sips": 0, "put_down": True}))
        self.assertIn("No sip was given",
                      ui_text.done("drink", {"sip_given": False, "sips": 0, "put_down": True}))
        self.assertNotIn("No open mouth",
                         ui_text.done("drink", {"sip_given": False, "sips": 0}))


if __name__ == "__main__":
    unittest.main()
