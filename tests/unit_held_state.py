"""What the gripper holds, for drinking's actions (engine.Drinking._held_gate on rammp_feeding.held_state), offline: a
fake orchestrator (get_world_state's world, the engine's writes applied to it) against fake fingers (actions.fingers). The
case recorded on Snorlax 2026-12-07 (the fork taken out of the gripper by hand: the fingers at 1.00 against the hold's
0.60, the orchestrator and feeding's utensil_state.json still saying the fork; pick_up_drink refused twice "the gripper
holds the fork (utensil_state.json)"), the orchestrator restarted under a cup this process picked (re-reported once),
and what must never be written: nothing at activate or registration, nothing from the fingers alone, never another
engine's held object cleared (this branch's first images put put_down_drink on the fridge task's screen, Snorlax
2026-12-07). The engine's methods are loaded through `ast` (engine.py imports the ROS packages at module level).
(python3 tests/unit_held_state.py)"""

from __future__ import annotations

import ast
import json
import types
import unittest
from pathlib import Path
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)

from rammp_drinking import actions, config, ui_text  # noqa: E402
from rammp_feeding import fork, held_state as H, selection  # noqa: E402

ENGINE_PY = Path(__file__).resolve().parents[1] / "rammp_drinking" / "engine.py"


class EngineError(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.error_code, self.recoverable = code, recoverable


class FakeUI:
    last = None

    def __init__(self, *a, **k):
        self.refused, self.notices = [], []
        FakeUI.last = self

    def refuse(self, text):
        self.refused.append(text)

    def done(self, text, mock=False):
        self.notices.append(text)


class Avail:
    def __init__(self, action_id, available, reason=""):
        self.action_id, self.available, self.reason = action_id, available, reason


def _load(methods=("_held_gate", "_refuse", "_label", "_notice_due", "_already_down", "availability",
                   "_mine_after", "_holding")):
    tree = ast.parse(ENGINE_PY.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Drinking")
    cls.bases = []
    cls.body = [n for n in cls.body if (isinstance(n, ast.FunctionDef) and n.name in methods)
                or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("actions", "perception_classes"))]
    scope = {"Action": lambda action_id, label, **kw: types.SimpleNamespace(action_id=action_id, label=label),
             "config": config, "ui_text": ui_text, "log": __import__("logging").getLogger("rammp"),
             "RunUI": FakeUI, "cancel_own_run": lambda e: None, "EngineError": EngineError,
             "ActionAvailability": Avail}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(ENGINE_PY), "exec"), scope)
    return scope["Drinking"]


class FakeOrchestrator:
    def __init__(self, holding=None, cls=None):
        self.world = {"gripper": {"holding": holding}, "objects": {}}
        if holding and cls:
            self.world["objects"][holding] = {"instance_id": holding, "perception_class": cls}
        self.calls = []

    def fetch(self, timeout_s=None):
        return json.dumps(self.world)

    def update_object(self, instance_id, **fields):
        self.calls.append(("object", instance_id, fields))
        self.world["objects"].setdefault(instance_id, {"instance_id": instance_id}).update(fields)
        return True

    def write_world_state(self, **updates):
        self.calls.append(("write", updates))
        for k, v in updates.items():
            self.world[k] = dict(self.world.get(k) or {}, **v)
        return True

    # (the action's ctx too: the refusal's heartbeat)
    def progress(self, *a, **k):
        pass

    def holds(self):
        return self.world["gripper"]["holding"]

    def held_class(self):
        return (self.world["objects"].get(self.holds()) or {}).get("perception_class")


class Gate(unittest.TestCase):
    def setUp(self):
        cls = _load()
        self.node = cls.__new__(cls)
        self.node.arm, self.node.mock, self.node._mine = None, False, None
        selection.forget()
        config.save_session({})
        self.addCleanup(config.save_session, {})
        fork.set_held(False)

    def gate(self, o, at, action_id, holding=None):
        self.node._held_orch = o
        holding = bool(config.session().get("holding")) if holding is None else holding
        with mock.patch.object(actions, "fingers", lambda arm: at):
            return self.node._held_gate(o, action_id, holding)

    def refused(self, o, at, action_id):
        with self.assertRaises(EngineError) as got:
            self.gate(o, at, action_id)
        return got.exception

    def test_recorded_the_fork_taken_out_by_hand_then_a_drink(self):
        """Snorlax 2026-12-07 20:46-20:55: the fingers at 1.00, the hold's 0.60, the orchestrator and utensil_state.json
        both still saying the fork; drinking was asked to pick the cup. Now the pick goes on: the orchestrator told the
        gripper holds nothing, the user told the fork is not in it (and goes back in its holder), the file not read."""
        fork.save_state(dict(holding=True, held_at=0.5965))   # (left as it was: holding true)
        o = FakeOrchestrator("fork_ab12", "fork")
        holding = self.gate(o, 1.0, "pick_up_drink")
        self.assertFalse(holding)
        self.assertIsNone(o.holds())
        self.assertEqual(o.calls, [("write", {"gripper": {"holding": None}})])
        self.assertIn("The fork is not in the gripper", self.node._told)
        self.assertIn("holder", self.node._told)

    def test_the_fork_in_the_fingers_refuses_a_pick(self):
        e = self.refused(FakeOrchestrator("fork_1", "fork"), 0.60, "pick_up_drink")
        self.assertEqual(e.error_code, "fork_held")
        self.assertIn("put it back first", str(e))
        self.assertIn("Done eating", FakeUI.last.refused[0])

    def test_the_fork_in_the_fingers_the_orchestrator_saying_nothing_is_never_re_reported_here(self):
        """The fork is feeding's: drinking never names it from the fingers. A pick refused, nothing written."""
        o = FakeOrchestrator()
        e = self.refused(o, 0.60, "drink")
        self.assertEqual((e.error_code, o.calls), ("gripper_unclear", []))

    def test_a_fresh_process_and_the_fingers_in_a_band_refuses_and_writes_nothing(self):
        """No belief (this process picked nothing; drink_state.json saying holding is a file, not a belief), the
        orchestrator saying nothing, the fingers at 0.50 or 0.60: the picks refused gripper_unclear ("something may be
        in the gripper"), give_sip and put_down_drink no_held_record, nothing written."""
        config.save_session(dict(holding=True, handle={"p": [0.5, 0.1, 0.1]}, held_at=0.53))
        for at in (0.50, 0.60):
            for action_id, code in (("pick_up_drink", "gripper_unclear"), ("drink", "gripper_unclear"),
                                    ("give_sip", "no_held_record"), ("put_down_drink", "no_held_record")):
                o = FakeOrchestrator()
                e = self.refused(o, at, action_id)
                self.assertEqual((e.error_code, o.calls), (code, []), (at, action_id))
                self.assertIn("something may be in the gripper", str(e))

    def test_own_pick_then_an_orchestrator_restart_then_the_next_action_re_reports_once(self):
        self.node.instance_id = "drink_cup_1"
        config.save_session(dict(holding=True, handle={"p": [0.5, 0.1, 0.1]}, held_at=0.53))
        self.node._mine_after("pick_up_drink")                  # (the pick ended holding the cup: this process's)
        self.assertEqual(self.node._mine, "drink_cup_1")
        o = FakeOrchestrator()                                  # (restarted: nothing held, no objects)
        self.assertTrue(self.gate(o, 0.53, "give_sip"))
        self.assertEqual((o.holds(), o.held_class(), [c[0] for c in o.calls]),
                         ("drink_cup_1", "drink cup", ["object", "write"]))
        self.assertTrue(self.gate(o, 0.53, "put_down_drink"))
        self.assertEqual(len(o.calls), 2)                       # (once)
        config.save_session(dict(holding=False, handle={"p": [0.5, 0.1, 0.1]}))
        self.node._mine_after("put_down_drink")                 # (put down: no belief left)
        self.assertIsNone(self.node._mine)

    def test_another_engines_object_with_the_fingers_closed_or_open_is_never_cleared(self):
        for at in (0.95, 0.02):
            for action_id in ("pick_up_drink", "give_sip", "put_down_drink"):
                o = FakeOrchestrator("hook_3", "fridge hook")
                try:
                    self.gate(o, at, action_id)
                except EngineError:
                    pass
                self.assertEqual((o.calls, o.holds()), ([], "hook_3"), (at, action_id))
        self.assertEqual(self.refused(FakeOrchestrator("hook_3", "fridge hook"), 0.02, "pick_up_drink").error_code,
                         "gripper_holds")

    def test_the_cup_in_the_fingers_with_no_session_is_refused(self):
        e = self.refused(FakeOrchestrator("cup_1", "drink cup"), 0.53, "put_down_drink")
        self.assertEqual(e.error_code, "cup_unplaced")

    def test_the_cup_held_the_session_follows(self):
        config.save_session(dict(holding=False, handle={"p": [0.5, 0.1, 0.1]}))
        self.assertTrue(self.gate(FakeOrchestrator("cup_1", "drink cup"), 0.53, "give_sip"))
        self.assertTrue(config.session()["holding"])

    def test_the_cup_taken_by_hand_clears_the_session_and_tells(self):
        config.save_session(dict(holding=True, handle={"p": [0.5, 0.1, 0.1]}))
        o = FakeOrchestrator("cup_1", "drink cup")
        e = self.refused(o, 0.9, "give_sip")
        self.assertEqual(e.error_code, "cup_not_held")
        self.assertIn("The cup is not in the gripper", FakeUI.last.refused[0])
        self.assertFalse(config.session()["holding"])
        self.assertEqual(config.session()["handle"], {"p": [0.5, 0.1, 0.1]})   # (kept, for recover)
        self.assertIsNone(o.holds())

    def test_put_down_with_the_cup_gone_is_done_and_says_so(self):
        config.save_session(dict(holding=True, handle={"p": [0.5, 0.1, 0.1]}))
        self.assertFalse(self.gate(FakeOrchestrator("cup_1", "drink cup"), 0.0, "put_down_drink"))
        out = self.node._already_down(FakeOrchestrator(), "put_down_drink")
        self.assertEqual(out, {"put_down": True, "already_down": True, "not_in_gripper": True})
        self.assertIn("The cup is not in the gripper", FakeUI.last.notices[0])

    def test_what_cannot_be_told_is_refused(self):
        for o, at in ((FakeOrchestrator(), 0.55), (FakeOrchestrator(), 0.70),
                      (FakeOrchestrator("cup_1", "drink cup"), 0.62)):
            e = self.refused(o, at, "pick_up_drink")
            self.assertEqual((e.error_code, o.calls), ("gripper_unclear", []))
            self.assertIn("Something may be in the gripper", FakeUI.last.refused[0])

    def test_another_engines_object_refuses_a_pick(self):
        self.assertEqual(self.refused(FakeOrchestrator("box_1:lid"), 0.7, "pick_up_drink").error_code,
                         "gripper_holds")

    def test_nothing_to_ask_and_nothing_read_is_the_session_as_before(self):
        self.node._held_orch = None
        with mock.patch.object(actions, "fingers", lambda arm: None):
            self.assertTrue(self.node._held_gate(FakeOrchestrator(), "give_sip", True))
            self.assertFalse(self.node._held_gate(FakeOrchestrator(), "pick_up_drink", False))

    def test_the_fork_flag_in_feedings_file_is_never_read(self):
        """utensil_state.json saying holding: true, the orchestrator and the fingers saying empty: the pick goes on."""
        fork.save_state(dict(holding=True))
        self.assertFalse(self.gate(FakeOrchestrator(), 0.9, "pick_up_drink"))
        self.assertEqual(self.node._told, "")

    def test_execute_runs_the_gate_before_its_refusals_and_feedings_file_is_gone(self):
        src = ENGINE_PY.read_text()
        execute = src[src.index("    def execute("):src.index("        self._said_holding = holding")]
        self.assertLess(execute.index("self._held_gate(ctx, action_id, holding)"),
                        execute.index("self._already_down(ctx, action_id)"))
        self.assertNotIn("fork.holding()", src)
        self.assertNotIn("utensil_state.json) -- put it back", src)


class ActivateAndRegistration(unittest.TestCase):
    """availability() read-only; no registration hook at all."""

    def setUp(self):
        cls = _load()
        self.node = cls.__new__(cls)
        self.node._mine = None
        self.o = FakeOrchestrator()
        self.at = [None]
        self.node._held_orch = self.o
        self.node._held_fingers = types.SimpleNamespace(read=lambda: self.at[0])

    def avail(self, world, at):
        self.at[0] = at
        return {a.action_id: a for a in self.node.availability(
            "drink_cup_1", dict(world, world_state_checking_bypass=False))}

    def test_the_fork_said_held_the_fingers_empty_offers_the_pick(self):
        got = self.avail({"gripper": {"holding": "fork_1"}, "objects": {"fork_1": {"perception_class": "fork"}}}, 1.0)
        self.assertTrue(got["pick_up_drink"].available)
        self.assertEqual(self.o.calls, [])

    def test_the_orchestrator_empty_no_belief_the_fingers_in_a_band_writes_nothing(self):
        for at in (0.50, 0.60):
            got = self.avail({"gripper": {"holding": None}, "objects": {}}, at)
            self.assertFalse(got["pick_up_drink"].available)
            self.assertIn("something may be in the gripper", got["pick_up_drink"].reason)
            self.assertFalse(got["give_sip"].available or got["put_down_drink"].available)
            self.assertEqual(self.o.calls, [], at)

    def test_a_cup_this_process_picked_is_offered_back_unwritten(self):
        self.node._mine = "drink_cup_1"
        got = self.avail({"gripper": {"holding": None}, "objects": {}}, 0.53)
        self.assertTrue(got["give_sip"].available and got["put_down_drink"].available)
        self.assertFalse(got["pick_up_drink"].available)
        self.assertEqual(self.o.calls, [])                     # (re-reported by the next action, not here)

    def test_another_engines_object_at_activate_writes_nothing(self):
        for at in (0.95, 0.02):
            got = self.avail({"gripper": {"holding": "hook_3"}, "objects": {"hook_3": {"perception_class": "x"}}}, at)
            self.assertFalse(got["pick_up_drink"].available)
            self.assertEqual(self.o.calls, [])

    def test_nothing_is_written_at_registration_or_by_the_heartbeat(self):
        tree = ast.parse(ENGINE_PY.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Drinking")
        names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
        self.assertFalse(names & {"_on_registered", "_held_registered"})
        self.assertFalse(hasattr(H, "at_registration"))
        for name in ("write_world_state", "update_object", "fetch_async"):
            self.assertFalse(hasattr(H.Orchestrator, name), name)


if __name__ == "__main__":
    unittest.main()
