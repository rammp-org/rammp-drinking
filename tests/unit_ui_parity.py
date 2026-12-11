"""Unit tests for drinking UI parity: WristView live overlay, _SipPress carry/mouth panel, _pick_loop retries,
continuous drink flow (first_immediate + finish_put_down), _require_session, and location-aware ui_text.
(python3 tests/unit_ui_parity.py)"""

from __future__ import annotations

import ast
import json
import logging
import threading
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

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
        "_pick_retryable", "_pick_loop", "_align_before_pick", "_failed", "_notice_due",
        "_require_session", "_label", "_near_user",
        "_cancel_sip_back", "_panels", "_availability_main", "availability",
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
                      or (isinstance(m, ast.Assign) and getattr(m.targets[0], "id", "") in ("actions", "perception_classes"))]
            body.append(n)
    scope = {
        "Action": lambda action_id, label, **kw: types.SimpleNamespace(action_id=action_id, label=label),
        "config": config, "ui_text": ui_text, "time": __import__("time"), "threading": threading,
        "log": __import__("logging").getLogger("rammp"), "Cancelled": Cancelled, "EngineError": EngineError,
        "ActionAvailability": lambda action_id, available, reason: types.SimpleNamespace(
            action_id=action_id, available=available, reason=reason),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(ENGINE_PY), "exec"), scope)
    return scope


@contextmanager
def setting(key, value):
    """A config key for one test (tests/unit_sip_choice.py's): a key that was not there is removed again."""
    from rammp_drinking.config import cfg
    from rammp_feeding import config as feeding_config
    parent, _, leaf = key.rpartition(".")
    node = cfg
    for part in parent.split("."):
        node = node.get(part, None) if node is not None else None
    old = node.get(leaf, KeyError) if node is not None else KeyError
    feeding_config._set(cfg, key, value)
    try:
        yield
    finally:
        if old is KeyError:
            node = cfg
            for part in parent.split("."):
                node = node[part]
            del node[leaf]
        else:
            feeding_config._set(cfg, key, old)


def panels_on(test):
    """drinking.sip.panel.use on (off by default) for the length of a test."""
    def wrapped(self, *a, **kw):
        with setting("drinking.sip.panel.use", True):
            return test(self, *a, **kw)
    wrapped.__name__ = test.__name__
    return wrapped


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

    @panels_on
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

    @panels_on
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
        self.assertNotIn(ui_text.HELD, ui_text.stopped_note(False))   # (0.2.25: a Stop's five lines, no cup)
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


class SwingArm:
    """A fake arm for the swing to drink_deliver and the way back: travel runs a joint line of 40 points through run
    (as Arm.travel does), run moves through its points and raises the engine's CancelSip (or Stop's Cancelled) after
    `cancel_at` points in all, and retrace runs the way it is given reversed, as Arm.retrace does."""

    def __init__(self, start, cancel_at=None, cancel_with=None, retrace_ok=True):
        self.qv, self.cancel_at, self.cancel_with, self.retrace_ok = list(start), cancel_at, cancel_with, retrace_ok
        self.steps, self.travels, self.retraced, self.timed, self.runs = 0, [], [], [], []
        self.held, self.last_run = None, None

    def q(self):
        return list(self.qv)

    def tool(self, q=None):
        return np.zeros(3), np.eye(3)

    def run(self, path, label, durations=None, **kw):
        self.runs.append(label)
        for p in path:
            if self.cancel_at is not None and self.steps >= self.cancel_at:
                self.cancel_at = None
                raise self.cancel_with()
            self.qv = [float(v) for v in p]
            self.steps += 1
        return 0.0

    def travel(self, goal, label, carrying=False, level=False, **kw):
        self.travels.append((label, carrying, level))
        q0 = np.array(self.qv)
        path = [list(q0 + (np.asarray(goal, float) - q0) * k / 39) for k in range(40)]
        self.run(path, label, durations=[0.05] * 39, torque_limit=5.0)
        self.last_run = (path, [0.05] * 39, None, carrying)
        return path

    def time_path(self, pos, times, path, label, dps=None, carrying=False):
        self.timed.append((label, carrying, times))
        return [list(p) for p in path], [0.05] * (len(path) - 1)

    def retrace(self, way, label):
        self.retraced.append((label, way))
        if not self.retrace_ok:
            return False
        pts = [list(p) for p in way[0]][::-1]
        self.run(pts, label, durations=list(way[1])[::-1])
        return True


class CancelSipBackTests(unittest.TestCase):
    """Cancel sip near the user: engine.Drinking._cancel_sip_back (the handler give_sip's CancelSip runs) with
    actions.swing_to_deliver / back_along_swing, on a fake arm; give_sip's choice (_sips) asked after it."""

    def setUp(self):
        from rammp_drinking import actions
        from rammp_drinking.config import captured
        from rammp_feeding import scene
        self.actions, self.scene = actions, scene
        self.scope = _load_engine()
        self.node = self.scope["Drinking"].__new__(self.scope["Drinking"])
        self.node._holding = lambda: True
        self.CancelSip = self.scope["CancelSip"]
        self.hold, self.deliver = captured("drink_hold"), captured("drink_deliver")
        scene.measured_mouth(None)
        from rammp_feeding.config import state_dir
        self.last_mouth = state_dir() / "last_mouth.json"
        self.last_mouth.unlink(missing_ok=True)              # no recent mouth: none measured
        self.backs = []

    def tearDown(self):
        self.scene.measured_mouth(None)
        self.last_mouth.unlink(missing_ok=True)

    def modelled(self, arm):
        """The fake arm with the arm's real model, tool and a held cup (#38's user-box check reads them)."""
        from cup_robot import CupRobot, CupScene
        from rammp_drinking.handle import Handle
        from rammp_drinking.mug import Mug
        from rammp_feeding.arm import Arm
        sc = CupScene()
        robot = CupRobot(sc, self.hold)
        h = Handle(np.asarray(sc.handle_p, float), np.asarray(sc.handle_R, float))
        real = Arm(robot, kin=robot.kin, held=Mug(h, sc.table_z, kin=robot.kin))
        arm.kin, arm.tool, arm.held = real.kin, real.tool, real.held
        return arm

    def fresh_mouth(self, arm, ahead_m=0.30):
        """A last mouth measured just now, ahead_m in front of drink_deliver's tool (0: right at it)."""
        import time as _time
        from rammp_feeding.geometry import axis
        Te, Re = arm.tool(self.deliver)
        m = Te + ahead_m * axis(Re)
        self.last_mouth.write_text(json.dumps({"mouth": [float(v) for v in m], "t": _time.time()}))

    def sip(self, arm, after_swing=None):
        """give_sip as far as its swing (actions.swing_to_deliver), then what engine.do_sip does on CancelSip."""
        def sip():
            try:
                try:
                    arm.swing_ran = None
                    self.actions.user_boxes_from_last_mouth(arm)
                    self.actions.swing_to_deliver(arm)
                    if after_swing is not None:
                        after_swing()
                    return 0
                finally:
                    self.scene.measured_mouth(None)          # (actions.give_sip's own finally, before the handler)
            except self.CancelSip:
                self.node._cancel_sip_back(None, arm, say=lambda text: None)
                return 8
        return sip

    def fake_back(self, robot, arm, way=None, say=None):
        self.backs.append((way, self.scene.user_mouth() is not None))

    @panels_on
    def test_cancel_mid_swing_no_mouth_retraces_the_swing_run_so_far_to_drink_hold(self):
        arm = SwingArm(self.hold, cancel_at=15, cancel_with=self.CancelSip)
        ui, puts = FakePanelUI(answers=["put_down"]), []
        with mock.patch.object(self.actions, "back", side_effect=self.fake_back), \
                mock.patch.object(self.actions, "carry", wraps=self.actions.carry) as carry:
            out = self.node._sips(FakeCtx(), ui, self.sip(arm), lambda: puts.append(1) or {"put_down": True},
                                  first_immediate=True, finish_put_down=True)
        self.assertEqual(carry.call_count, 1)                # no new plan: only the swing itself
        self.assertEqual(self.backs, [])                     # not back(): the swing's own way back
        self.assertEqual(len(arm.retraced), 1)
        label, way = arm.retraced[0]
        self.assertTrue(way[3])                              # carrying: the cup's checks on the way back
        self.assertEqual([t[1] for t in arm.timed], [True])  # timed as a carried path
        self.assertEqual(len(way[0]), 15)                    # the 15 points run, no further
        self.assertLess(max(abs(a - b) for a, b in zip(arm.qv, self.hold)), 1e-6)   # back at drink_hold
        self.assertIsNone(self.scene.user_mouth())
        self.assertTrue(self.node._holding())
        self.assertIn("Sip cancelled", ui.asked[0][0])       # the choice: another sip, or put the cup down
        self.assertEqual([b["button_id"] for b in ui.asked[0][1]], ["sip", "put_down"])
        self.assertEqual(puts, [1])
        self.assertEqual(out["sips"], 0)

    def test_cancel_before_the_swing_moved_moves_nothing(self):
        for cancel_at in (0, None):                          # at the run's first point; during the plan, before any run
            arm = SwingArm(self.hold, cancel_at=cancel_at, cancel_with=self.CancelSip)
            if cancel_at is None:
                arm.travel = lambda *a, **kw: (_ for _ in ()).throw(self.CancelSip())
            with mock.patch.object(self.actions, "back", side_effect=self.fake_back):
                self.assertEqual(self.sip(arm)(), 8)
            self.assertEqual((arm.retraced, self.backs, arm.steps), ([], [], 0))
            self.assertEqual(arm.qv, list(self.hold))
            self.assertIsNone(self.scene.user_mouth())

    def test_cancel_after_the_swing_with_a_fresh_mouth_takes_the_normal_way_back_with_the_users_boxes(self):
        arm = self.modelled(SwingArm(self.hold))
        self.fresh_mouth(arm)

        def look():                                          # Cancel sip during the look
            raise self.CancelSip()
        with mock.patch.object(self.actions, "back", side_effect=self.fake_back), \
                mock.patch.object(config, "session", return_value={"to_deliver": "the swing's way"}):
            self.assertEqual(self.sip(arm, after_swing=look)(), 8)
        self.assertEqual(arm.retraced, [])                   # the swing ended: back_along_swing has nothing
        self.assertEqual(self.backs, [("the swing's way", True)])   # back(), the user's boxes in the world
        self.assertIsNone(self.scene.user_mouth())

    def test_way_back_refused_falls_back_to_back_with_a_warning(self):
        arm = SwingArm(self.hold, cancel_at=20, cancel_with=self.CancelSip, retrace_ok=False)
        with mock.patch.object(self.actions, "back", side_effect=self.fake_back), \
                mock.patch.object(self.actions, "at_user", return_value=True), \
                mock.patch.object(config, "session", return_value={}), \
                self.assertLogs("rammp", "WARNING") as logs:
            self.assertEqual(self.sip(arm)(), 8)
        self.assertEqual(self.backs, [(None, False)])
        self.assertTrue(any("not back along the swing" in m for m in logs.output))
        self.assertTrue(any("no recent mouth" in m for m in logs.output))
        self.assertIsNone(self.scene.user_mouth())

    def test_stop_during_the_way_back_stops_at_once_and_drops_the_users_boxes(self):
        arm = self.modelled(SwingArm(self.hold, cancel_at=20, cancel_with=self.CancelSip))
        self.fresh_mouth(arm)
        runs = arm.run

        def run(path, label, **kw):                          # Stop tapped on the way back
            if label == "back to drink_hold":
                raise Cancelled()
            return runs(path, label, **kw)
        arm.run = run
        with self.assertRaises(Cancelled):
            self.sip(arm)()
        self.assertIsNone(self.scene.user_mouth())

    def test_a_user_box_check_refusing_the_next_swing_does_not_stop_the_way_back(self):
        from rammp_feeding.arm import MoveError
        arm = SwingArm(self.hold, cancel_at=20, cancel_with=self.CancelSip)
        calls = []

        def refuses(a):                                      # (#38's check: the last mouth's boxes over drink_deliver)
            calls.append(1)
            if len(calls) > 1:
                raise MoveError("cannot swing to drink_deliver: the user's head overlaps drink_deliver by 5 mm")
            return False
        with mock.patch.object(self.actions, "user_boxes_from_last_mouth", side_effect=refuses), \
                mock.patch.object(self.actions, "back", side_effect=self.fake_back):
            self.assertEqual(self.sip(arm)(), 8)
        self.assertEqual((len(arm.retraced), self.backs), (1, []))
        self.assertLess(max(abs(a - b) for a, b in zip(arm.qv, self.hold)), 1e-6)

    def test_with_the_real_user_box_check_an_overlapping_fresh_mouth_does_not_stop_the_way_back(self):
        """An overlapping stale last_mouth.json is cleared (returns False) instead of deadlocking swing or take-back."""
        arm = self.modelled(SwingArm(self.hold))
        self.fresh_mouth(arm, ahead_m=0.0)
        self.assertFalse(self.actions.user_boxes_from_last_mouth(arm))
        self.assertIsNone(self.scene.user_mouth())
        self.last_mouth.unlink()

        def look():
            self.fresh_mouth(arm, ahead_m=0.0)
            raise self.CancelSip()
        with mock.patch.object(self.actions, "back", side_effect=self.fake_back), \
                mock.patch.object(config, "session", return_value={"to_deliver": "the swing's way"}), \
                self.assertLogs("rammp", "WARNING") as logs:
            self.assertEqual(self.sip(arm, after_swing=look)(), 8)
        self.assertEqual(self.backs, [("the swing's way", False)])
        self.assertTrue(any("overlaps drink_deliver" in m for m in logs.output))
        self.assertIsNone(self.scene.user_mouth())

    def test_with_the_real_user_box_check_mid_swing_the_swing_is_retraced(self):
        """The same overlap met by Cancel sip mid-swing: back along the swing run so far, no plan."""
        arm = self.modelled(SwingArm(self.hold, cancel_at=15, cancel_with=self.CancelSip))
        runs = arm.run

        def run(path, label, **kw):                          # the mouth saved (by feeding's look) as the swing runs
            if label == "to drink_deliver":
                self.fresh_mouth(arm, ahead_m=0.0)
            return runs(path, label, **kw)
        arm.run = run
        with mock.patch.object(self.actions, "back", side_effect=self.fake_back), self.assertLogs("rammp", "WARNING"):
            self.assertEqual(self.sip(arm)(), 8)
        self.assertEqual((len(arm.retraced), self.backs), (1, []))
        self.assertLess(max(abs(a - b) for a, b in zip(arm.qv, self.hold)), 1e-6)
        self.assertIsNone(self.scene.user_mouth())

    def test_a_failed_way_back_is_not_read_as_back_at_drink_hold(self):
        from rammp_feeding.arm import MoveError
        arm = SwingArm(self.hold, cancel_at=20, cancel_with=self.CancelSip)

        def blocked(*a, **kw):
            raise MoveError("back to drink_hold STOPPED: joint 2 torque stepped")
        arm.retrace = blocked
        with self.assertRaises(MoveError) as cm:
            self.sip(arm)()
        self.assertIn("cancel sip; then taking it back", str(cm.exception))
        self.assertFalse(self.node._back_at_hold(cm.exception, "back"))


class DefaultsOffTests(unittest.TestCase):
    """drinking.wrist_view.use and drinking.sip.panel.use off by default: the touchscreen flow as before #37."""

    def setUp(self):
        self.scope = _load_engine()
        self.node = self.scope["Drinking"].__new__(self.scope["Drinking"])
        self.node._holding = lambda: False

    def test_both_off_by_default(self):
        self.assertFalse(wrist_view.on())
        self.assertFalse(self.node._panels())
        self.assertFalse(config.D().sip.panel.use)
        self.assertFalse(config.D().wrist_view.use)

    def test_button_order_and_availability_as_before(self):
        self.assertEqual([a.action_id for a in self.node.actions],
                         ["pick_up_drink", "give_sip", "put_down_drink", "drink"])
        held = {"gripper": {"holding": "cup_1"}, "objects": {"cup_1": {"perception_class": "drink cup"}}}
        got = self.node.availability("cup_1", dict(held))    # bypass true (the orchestrator's default): all offered
        self.assertEqual([(a.action_id, a.available) for a in got],
                         [("pick_up_drink", True), ("give_sip", True), ("put_down_drink", True),
                          ("drink", True)])
        got = self.node.availability("cup_1", dict(held, world_state_checking_bypass=False))
        self.assertEqual([(a.action_id, a.available) for a in got],
                         [("pick_up_drink", False), ("give_sip", True),
                          ("put_down_drink", True), ("drink", False)])
        with setting("drinking.sip.panel.use", True):        # on: drink first, picks hidden while holding
            got = self.node.availability("cup_1", dict(held))
            self.assertEqual([(a.action_id, a.available) for a in got],
                             [("drink", False), ("pick_up_drink", False),
                              ("give_sip", True), ("put_down_drink", True)])

    def test_no_pick_retry_and_no_default_key(self):
        ui = FakePanelUI(answers=["retry"])
        with self.assertRaises(RuntimeError):                # raised as before: no Try again / Cancel
            self.node._pick_loop(FakeCtx(), ui, lambda: (_ for _ in ()).throw(RuntimeError("missed the handle")),
                                 stage=lambda: "grasp")
        self.assertEqual(ui.asked, [])
        self.node._holding = lambda: True
        ui = FakePanelUI(answers=["put_down"])
        self.node._sips(FakeCtx(), ui, lambda: 0, lambda: {"put_down": True})
        self.assertTrue(all("default" not in b for _, buttons, _ in ui.asked for b in buttons))


class UiGoalRetryTests(unittest.TestCase):
    """Regression: rclpy Humble ClientGoalHandle.__eq__(None) raises AttributeError on None.goal_id."""

    def test_update_again_uses_identity_not_eq_none(self):
        class StrictGoalHandle:
            def __init__(self, gid):
                self.goal_id = gid

            def __eq__(self, other):
                return self.goal_id == other.goal_id  # matches rclpy Humble ClientGoalHandle.__eq__

        class Base:
            def __init__(self):
                self.updated = 0
                self.super_calls = []

            def _ui_update_panel(self, ctx, **kw):
                self.updated += 1

            def _ui_on_update_response(self, run, token, gh, fut, *args, **kwargs):
                self.super_calls.append((args, kwargs))

        class Harness(ui_goal.UiGoalRetry, Base):
            pass

        h = Harness()
        old_gh, new_gh = StrictGoalHandle(1), StrictGoalHandle(2)
        run = types.SimpleNamespace(
            ui_lock=threading.Lock(),
            ui_closed=False,
            ui_goal_handle=new_gh,
            ui_desired_state={"panel_json": json.dumps({"message": "hi"})},
        )
        # Must NOT raise AttributeError when a newer goal replaced old_gh
        h._ui_update_again(run, old_gh)
        self.assertEqual(h.updated, 0)
        # Same goal or None -> resends panel
        run.ui_goal_handle = old_gh
        h._ui_update_again(run, old_gh)
        self.assertEqual(h.updated, 1)
        run.ui_goal_handle = None
        h._ui_update_again(run, old_gh)
        self.assertEqual(h.updated, 2)
        # Forwards extra tries arg from newer capability_engine cleanly
        fut = types.SimpleNamespace(result=lambda: types.SimpleNamespace(accepted=True, message="ok"))
        h._ui_on_update_response(run, b"\x00" * 16, old_gh, fut, 2)
        self.assertEqual(h.super_calls, [((2,), {})])


class MealModeDrinkingGuardTests(unittest.TestCase):
    """Inside meal_mode (params.meal=True), feeding holds the wheelchair joystick and owns the menu: drinking must
    skip wheelchair-driving alignment, empty-gripper pick retry overlays, and empty-gripper blocking error panels."""

    def setUp(self):
        self.scope = _load_engine()
        self.node = self.scope["Drinking"].__new__(self.scope["Drinking"])
        self.node._holding = lambda: False

    def test_align_before_pick_skipped_in_meal_mode(self):
        ui = FakePanelUI()
        with setting("drinking.sip.panel.use", True), \
                mock.patch("rammp_drinking.reachability.guide_alignment", side_effect=AssertionError("must not run")), \
                mock.patch("rammp_drinking.reachability.get_reach_map", side_effect=AssertionError("must not run")):
            self.node._align_before_pick(None, None, FakeCtx(), ui, in_meal=True)
        self.assertEqual(ui.asked, [])

    def test_pick_loop_skips_retry_overlay_in_meal_mode(self):
        ui = FakePanelUI(answers=["retry"])
        with setting("drinking.sip.panel.use", True):
            with self.assertRaises(RuntimeError):
                self.node._pick_loop(
                    FakeCtx(), ui,
                    lambda: (_ for _ in ()).throw(RuntimeError("SAM3 found no can")),
                    stage=lambda: "gaze", in_meal=True,
                )
        self.assertEqual(ui.asked, [])

    def test_failed_skips_error_notice_when_in_meal_and_empty_but_shows_when_held(self):
        err_empty = EngineError("cup_not_found", "SAM3 found no can", recoverable=True)
        errors = []
        ui = types.SimpleNamespace(user_stopped=False, error=lambda msg: errors.append(msg))
        self.node._failed(FakeCtx(), ui, "drink", "gaze", err_empty, in_meal=True)
        self.assertEqual(errors, [])
        self.assertIsNotNone(getattr(err_empty, "payload", None))

        self.node._holding = lambda: True
        err_held = EngineError("delivery_failed", "mouth unreachable", recoverable=True)
        self.node._failed(FakeCtx(), ui, "drink", "approach", err_held, in_meal=True)
        self.assertEqual(len(errors), 1)


if __name__ == "__main__":
    unittest.main()
