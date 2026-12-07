"""rammp_drinking as a RAMMP capability engine (rammp-kitchen-capability-engines' CapabilityEngine): registered with the
orchestrator, it runs an action only when the orchestrator starts one -- nothing moves otherwise.

  pick_up_drink   the wrist camera finds the cup's handle from drink_gaze; the gripper picks the cup up by it and holds it
                  at drink_hold
  give_sip        the cup to the user's mouth (an open mouth, delivery.stop_m short of it), held there sip_s, and back;
                  with drinking.sip.choice.use, the engine's own buttons first (Give me a sip / Put the cup down) and
                  after each sip (Another sip / Put the cup down): Put the cup down is put_down_drink's, in this action
  put_down_drink  the cup set back where it was picked up, the gripper lets go, and the arm goes home (the gripper
                  holding no cup: Done, nothing moved)
  drink           full drink cycle in one action: pick_up_drink -> give_sip -> put_down_drink (always puts cup down)

The gripper is commanded here (open holds the handle from inside, closed lets go: the old system's grasp), through the
engine library's self.arm. What the gripper holds -- the cup, feeding's fork, nothing -- is the orchestrator's,
checked against the fingers (rammp_feeding.held_state) before every action, and read-only at activate; never
feeding's utensil_state.json, and drink_state.json's holding only follows it. Nothing is written outside an action,
nor from the fingers alone: a cup is re-reported only where this process picked it (self._mine). Each action builds its own
ros.Robot on this node (rammp_feeding's): its subscriptions, clients and publishers live only while it runs. Our
world goes into the shared planner while the action plans and the planner's own comes back as it ends. A cancel stops the move in flight and ends the action as cancelled; the next one
first backs away from the user or out of the handle (actions.recover).

    ros2 launch rammp_drinking drinking.launch.py                          # with the orchestrator
    ros2 launch rammp_drinking drinking.launch.py use_orchestrator:=false  # standalone
"""

from __future__ import annotations

import logging
import time

from rammp_drinking import config  # noqa: I001  (first: rammp_feeding loads with drinking's defaults)
from rammp_drinking import ui_text
from rammp_drinking.ui_goal import UiGoalRetry
from rammp_drinking.config import PARAMS, apply_parameters

from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_ui import RunUI, cancel_own_run
from rammp_orchestrator_interfaces.msg import ActionAvailability

log = logging.getLogger("rammp")
CODES = {"gaze": ("pickup_failed", False), "find": ("cup_not_found", True), "grasp": ("pickup_failed", False),
         "hold": ("pickup_failed", False), "swing": ("delivery_failed", False), "present": ("delivery_failed", False),
         "look": ("delivery_failed", False), "wait": ("delivery_failed", False), "approach": ("delivery_failed", False),
         "sip": ("delivery_failed", False), "back": ("delivery_failed", False), "place": ("putdown_failed", False),
         "home": ("move_failed", False)}


# the run record's folder per action: the CLI command's name (rammp kit eval drink reads drink_<command>)
RUN_NAMES = {"pick_up_drink": "pick", "give_sip": "sip", "put_down_drink": "put_down", "drink": "drink"}

# give_sip's own buttons (drinking.sip.choice): RunUI.ask adds Stop
SIP_BUTTON = {"button_id": "sip", "label": "Give me a sip"}
ANOTHER_BUTTON = {"button_id": "sip", "label": "Another sip"}
RETRY_BUTTON = {"button_id": "sip", "label": "Try the sip again"}
PUT_DOWN_BUTTON = {"button_id": "put_down", "label": "Put the cup down"}
RESEND_S = 1.0      # a question's first wait: then sent again, once (an update just after its goal's accept is refused)


class Drinking(UiGoalRetry, CapabilityEngine):
    display_name = "Drinking"
    perception_classes = ["drink cup", "cup", "mug"]           # "drink cup": perception's label for a cup or mug
    required_resources = ["arm", "gripper"]                  # the gripper holds the cup: commanded here, through self.arm
    actions = [
        Action("pick_up_drink", "Pick up the drink", sticky_followup=True),
        Action("give_sip", "Take a sip", sticky_followup=True),
        Action("put_down_drink", "Put the drink down"),
        Action("drink", "Give a drink (full cycle)"),
    ]

    def __init__(self, engine_id: str = "drinking"):
        super().__init__(engine_id)
        values = {name: self.declare_parameter(name, default).value for name, (default, _) in PARAMS.items()}
        apply_parameters(values)
        from rammp_feeding import record
        record.setup_logging()
        from rammp_feeding import reply_retry               # a goal's accept not lost to a client just started
        reply_retry.install_from(config.cfg)
        for level, line in config.state_report():
            log.log(level, "  %s", line)
        from std_msgs.msg import Empty
        self._reset = self.create_publisher(Empty, str(config.cfg.ros.planner_reset), 1)
        self._face = None                                    # MediaPipe, loaded by the first sip and kept
        self._mock_holding = False                           # (mock: no state written)
        self._said_holding = None                            # what this run last wrote to gripper.holding (_sync_held)
        self._held_orch = self._held_fingers = None          # get_world_state and /gripper_state (held_state)
        self._told = ""                                      # what the held-state check said on the screen this action
        self._mine = None                                    # the cup this process picked and holds: its world-state id
        if not getattr(self, "mock", False):
            from rammp_feeding import held_state
            if held_state.on():
                try:
                    self._held_orch = held_state.Orchestrator(self, self._group)
                    self._held_fingers = held_state.Fingers(self, self._group)
                except Exception as e:  # noqa: BLE001     (the activate's snapshot alone, as before)
                    log.warning("  held state: not set up on this node (%s: %s)", type(e).__name__, e)

    def _holding(self) -> bool:
        return self._mock_holding if self.mock else bool(config.session().get("holding"))

    # ------------------------------------------------------------------ the engine contract
    def availability(self, instance_id, world_state):
        """rammp-drinking#6: pick_up_drink/drink are offered only while the gripper is empty; give_sip/
        put_down_drink only while the gripper holds a drink (`gripper.holding`'s object looked up for its
        `perception_class`, among this engine's own `perception_classes` -- not some other object).
        `world_state_checking_bypass` (rammp-orchestrator#15), true by default, skips this gating and
        reports every action available unconditionally. The tapped instance and the world state are kept for the goal
        that follows (rammp_feeding.selection: drinking.gaze_from_selection's look at the tapped cup)."""
        from rammp_feeding import held_state, selection
        selection.keep(instance_id, world_state)
        unclear = ""
        fingers = getattr(self, "_held_fingers", None)
        if fingers is not None and held_state.on():          # (the snapshot checked against the fingers: read-only,
            mine = getattr(self, "_mine", None)              # nothing written from here)
            world_state, unclear = held_state.at_activate(world_state, fingers.read,
                                                          held_state.CUP if mine else None, mine)
        if world_state.get("world_state_checking_bypass", True):
            return [ActionAvailability(action_id=a.action_id, available=True, reason="") for a in self.actions]
        holding = (world_state.get("gripper") or {}).get("holding")
        held_class = ((world_state.get("objects") or {}).get(holding) or {}).get("perception_class")
        holding_drink = held_class in self.perception_classes
        empty_why = unclear or ("the gripper already holds the cup" if holding else "")
        holding_why = "" if holding_drink else ("the gripper holds nothing to drink from" if not holding else
                                                "the gripper holds something else, not a drink")
        return [ActionAvailability(action_id="pick_up_drink", available=not empty_why, reason=empty_why),
                ActionAvailability(action_id="give_sip", available=holding_drink, reason=holding_why),
                ActionAvailability(action_id="put_down_drink", available=holding_drink, reason=holding_why),
                ActionAvailability(action_id="drink", available=not empty_why, reason=empty_why)]

    def _held_gate(self, ctx, action_id: str, holding: bool) -> bool:
        """held_state's check before the action moves anything: the orchestrator (get_world_state, else the activate's
        snapshot) against the fingers (self.arm's /gripper_state), its writes through ctx. -> whether the cup is held;
        drink_state.json's holding made to follow (cleared where the fingers are empty: the user told on the screen,
        self._told). Refused (_refuse: EngineError, nothing moved): what is in the gripper cannot be told; the fork, or
        another engine's object, in it for a pick (one gripper: the pick would open it on the fork); the cup in the
        fingers with no session to put it down from. held_state off: `holding` (the session's) as before."""
        from rammp_drinking import actions
        from rammp_feeding import held_state as H
        self._told = ""
        if not H.on():
            return holding
        orch = getattr(self, "_held_orch", None)
        mine = getattr(self, "_mine", None)
        v = H.check(orch.fetch if orch is not None else None, lambda: actions.fingers(self.arm), ctx,
                    H.kept_snapshot(), mine=H.CUP if mine else None, mine_id=mine,
                    believed=H.CUP if holding else None, where="before " + action_id)
        a_pick = action_id in ("pick_up_drink", "drink")
        if v.kind != H.CUP and v.kind != H.UNKNOWN:
            self._mine = None
        if v.refuse and v.no_record and not a_pick:
            self._refuse(ctx, action_id, EngineError(
                "no_held_record", "REFUSED, nothing moved: there is no record of this engine holding the cup -- "
                + v.refuse, recoverable=True))
        if v.refuse:
            self._refuse(ctx, action_id, EngineError("gripper_unclear", "REFUSED, nothing moved: " + v.refuse,
                                                     recoverable=True))
        if v.kind == H.UNKNOWN:                          # (no orchestrator to ask, no fingers read: the session's)
            return holding
        s = config.session()
        cup = v.kind == H.CUP
        if cup and not s.get("holding"):
            if not s.get("handle"):
                self._refuse(ctx, action_id, EngineError(
                    "cup_unplaced", "REFUSED, nothing moved: the fingers are at the cup's stop (%s), but where it was "
                    "picked up is not known -- take it out of the gripper by hand" % v.at, recoverable=True))
            config.save_session(dict(s, holding=True))
        elif not cup and s.get("holding"):
            config.save_session(dict(s, holding=False))     # (the session's handle kept, for recover)
            log.info("  [%s] the session no longer holds the cup (held state: %s)", action_id, v.kind)
        self._told = v.tell
        if a_pick and v.kind == H.FORK:
            self._refuse(ctx, action_id, EngineError(
                "fork_held", "REFUSED, nothing moved: the gripper holds the fork (%s) -- put it back first"
                % v.instance_id, recoverable=True))
        if a_pick and v.kind == H.OTHER:
            self._refuse(ctx, action_id, EngineError(
                "gripper_holds", "REFUSED, nothing moved: the gripper holds %s -- empty it first" % v.instance_id,
                recoverable=True))
        if not a_pick and not cup and self._told and action_id == "give_sip":
            self._refuse(ctx, action_id, EngineError("cup_not_held", "REFUSED, nothing moved: " + self._told,
                                                     recoverable=True))
        return cup

    def execute(self, action_id, params, ctx):
        if self.mock:                                        # (no hardware: the actions' results, nothing moves)
            return self._mock(action_id, ctx)
        from rammp_drinking import actions
        from rammp_feeding import scene
        from rammp_feeding.arm import Arm, MoveError
        from rammp_feeding.ros import RobotError
        missing = list(config.feeding_config.UNREADABLE) or (
            (["not measured: " + ", ".join(config.unmeasured())] if config.unmeasured() else []) +
            (["not captured: " + ", ".join(config.uncaptured())] if config.uncaptured() else []))
        if missing:                                          # (before the gripper or the arm is commanded)
            self._refuse(ctx, action_id, EngineError("not_set_up", "; ".join(missing), recoverable=False))
        holding = self._holding()
        if action_id not in ("pick_up_drink", "give_sip", "put_down_drink", "drink"):
            self._refuse(ctx, action_id, EngineError("unknown_action", "unknown action: %s" % action_id,
                                                     recoverable=False))
        holding = self._held_gate(ctx, action_id, holding)   # (the orchestrator's, against the fingers: never a file)
        if action_id == "put_down_drink" and not holding:   # (the cup already down: give_sip's Put the cup down)
            return self._already_down(ctx, action_id)
        if action_id in ("pick_up_drink", "drink") and holding and self._choice()["use"]:
            # the held cup is not seen on the table, so the orchestrator drops its selection; the user can only reach
            # the drink actions through another cup track: a second pick is never tried, give_sip's choice instead
            log.info("  [%s] the gripper already holds the cup: give_sip's choice (a sip or the cup put down) "
                     "instead of a second pick", action_id)
            action_id = "give_sip"
        needs_empty = action_id in ("pick_up_drink", "drink")
        if needs_empty and holding or not needs_empty and not holding:
            self._refuse(ctx, action_id, EngineError(
                "already_holding" if holding else "not_holding",
                "the gripper already holds the cup" if holding else "the gripper holds no cup", recoverable=False))

        self._said_holding = holding                         # (the session at the start: what the world was told)

        def check():                                         # polled by every wait and every move in flight
            if ctx.cancelled():
                raise Cancelled()
        stage = ["starting"]
        label = self._label(action_id)
        ui = RunUI(ctx, label, cancel=lambda: cancel_own_run(self), logger=log)

        def step(name, pct, message):
            stage[0] = name
            self._sync_held(ctx)                             # the cup taken or let go since the last step: said now
            ctx.checkpoint()                                 # pause and cancel between steps
            ctx.progress(name, pct, message, pausable=False)
            ui.moving(message, pct, name)
            log.info("  [%s] %s", action_id, message)

        def grip(position: float, speed: float | None = None, force: float | None = None) -> float | None:
            return self._grip(position, speed, force)
        grip.position = lambda: actions.fingers(self.arm)    # (re-read: the hold judged where the fingers come to rest)
        robot = None
        from rammp_feeding import record
        record.end_session()
        record.session("drink_" + RUN_NAMES[action_id])      # (record.enabled: the run record, named as the CLI's)

        def do_work():
            nonlocal robot
            robot = self._robot(check)
            step("setup", 0.0, " ".join(w for w in (getattr(self, "_told", ""), "Getting the arm ready") if w))
            from rammp_drinking.mug import Gripper
            arm = Arm(robot, held=Gripper())
            actions.recover(robot, arm)
            if action_id == "pick_up_drink":
                picked = actions.pick_up(robot, arm, grip, step)
                self._write_holding(ctx, picked)
                return picked
            if action_id == "give_sip":
                def sip():
                    if self._face is None:
                        from rammp_feeding.face import Face
                        self._face = Face()
                    return actions.give_sip(robot, arm, self._face, step,
                                            open_timeout_s=float(config.cfg.node.open_mouth_timeout_s),
                                            fingers=grip.position)

                def put_down():
                    put = actions.put_down(robot, arm, grip, step)
                    self._write_put_down(ctx, put)
                    return put
                return self._sips(ctx, ui, sip, put_down, stage=lambda: stage[0])
            if action_id == "drink":
                picked = actions.pick_up(robot, arm, grip, step)
                self._write_holding(ctx, picked)
                if self._face is None:
                    from rammp_feeding.face import Face
                    self._face = Face()
                rc = actions.give_sip(robot, arm, self._face, step,
                                      open_timeout_s=float(config.cfg.node.open_mouth_timeout_s),
                                      fingers=grip.position)
                put = actions.put_down(robot, arm, grip, step)
                self._write_put_down(ctx, put)
                out = {"sip_given": rc == 0, "put_down": bool(put.get("put_down")),
                       "cup_xyz_m": picked.get("cup_xyz_m")}
                if put.get("home") is False:
                    out["home"] = False
                if rc != 0:
                    out["declined"] = True
                return out
            put = actions.put_down(robot, arm, grip, step)
            self._write_put_down(ctx, put)
            return put

        try:
            result = ui.motion(f"{label}: the arm is moving.", do_work,
                               stopped_note=lambda: "The cup is still in the gripper." if self._holding() else None)
        except Cancelled:
            raise
        except EngineError as error:
            self._failed(ctx, ui, action_id, stage[0], error)
            raise
        except (MoveError, RobotError, RuntimeError, OSError, ValueError) as e:
            code, recoverable = CODES.get(stage[0], ("move_failed", False))
            if isinstance(e, FileNotFoundError):
                code, recoverable = "not_set_up", False
            elif isinstance(e, RobotError):
                code, recoverable = "robot_unavailable", True
            elif "the cup cannot be lifted where it stands" in str(e) or "the cup let go where it stands" in str(e):
                code, recoverable = "cup_placement", True
            elif stage[0] in ("present", "look", "approach") and "mouth" in str(e):
                code, recoverable = "presentation_refused", True
            error = EngineError(code, str(e), recoverable=recoverable)
            self._failed(ctx, ui, action_id, stage[0], error)
            raise error
        except Exception as e:                               # (a bug: the engine library reports it as "exception")
            self._failed(ctx, ui, action_id, stage[0], e)
            raise
        finally:
            self._sync_held(ctx)                             # however it ended: the gripper as the session has it
            self._mine_after(action_id)
            record.end_session()
            if robot is not None:
                if getattr(robot, "world_pushed", False):     # the shared planner's own world back, for its other users
                    try:
                        scene.restore_world(robot)
                    except Exception as e:  # noqa: BLE001
                        log.error("  the planner's own world was not restored (%s): it still holds ours", e)
                robot.close()
        self._notice_due(ctx, "done")
        ui.done(ui_text.done(action_id, result, choice=self._choice()["use"]))
        return result

    # ------------------------------------------------------------------ give_sip's own buttons
    @staticmethod
    def _choice() -> dict:
        """drinking.sip.choice (use, poll_s, timeout_s): defaults in code too (an overlay over an older image's
        drinking.yaml)."""
        C = (config.D().get("sip", None) or {}).get("choice", None) or {}
        return dict(use=bool(C.get("use", True)), poll_s=float(C.get("poll_s", 30.0)),
                    timeout_s=float(C.get("timeout_s", 120.0)))

    def _sips(self, ctx, ui, sip, put_down, stage=lambda: "") -> dict:
        """give_sip's sips: `sip()` (actions.give_sip: 0 given, else declined, the cup taken back) as often as asked,
        `put_down()` (actions.put_down, the world written) when Put the cup down is tapped, or when nothing is tapped
        for drinking.sip.choice.timeout_s. A sip that failed with the cup taken back to drink_hold (`stage()` "back",
        the way back done, the cup still held: the mouth out of reach, the approach stopped) asks again (Try the sip
        again / Put the cup down) instead of ending the action with the cup in the gripper, where nothing on the
        screen may offer a put-down (the held cup out of the tracker's view: the orchestrator deselects it).
        drinking.sip.choice.use off, or no UI to ask on (standalone): one sip, as before, failures raised as before.
        Every sip and the put-down start from drink_hold, so a choice is only ever asked there."""
        C = self._choice()
        sips, last, failed = 0, None, None                   # last: None (no sip yet), "sip", "declined", "failed"
        while True:
            choice = self._ask_sip(ctx, ui, last, C, failed) if C["use"] else ("sip" if last is None else None)
            if choice == "put_down":
                put = put_down()
                out = {"sip_given": sips > 0, "sips": sips, "put_down": bool(put.get("put_down"))}
                if put.get("home") is False:                     # (the cup down, the way home refused)
                    out["home"] = False
                if last == "declined":
                    out["declined"] = True
                if failed:
                    out["sip_failed"] = failed
                return out
            if choice != "sip":
                break
            try:
                rc = sip()
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001  (only a failure with the cup back at drink_hold is kept)
                if not (C["use"] and ui.connected and self._back_at_hold(e, stage())):
                    raise
                log.warning("  [give_sip] the sip failed, the cup back at drink_hold: %s -- asking again", e)
                try:
                    from rammp_feeding import record
                    record.event("sip_failed", stage=stage(), message=str(e)[:500])
                except Exception:  # noqa: BLE001
                    pass
                last, failed = "failed", str(e)
                continue
            sips += rc == 0
            last = "sip" if rc == 0 else "declined"
        out = {"sip_given": sips > 0}
        if last == "declined":
            out["declined"] = True
        if C["use"]:
            out["sips"] = sips
        return out

    def _back_at_hold(self, error: Exception, stage: str) -> bool:
        """A sip's failure after which the cup is held at drink_hold again: actions.give_sip took it back (its last
        step "back", no "then taking it back" failure in the message), the cup was not lost (CupLost), the robot
        answers (not RobotError), and the session still holds it."""
        return (stage == "back" and "then taking it back" not in str(error)
                and type(error).__name__ not in ("CupLost", "RobotError", "EngineError") and self._holding())

    def _ask_sip(self, ctx, ui, last, C: dict, failed: str | None = None) -> str | None:
        """"sip" or "put_down", as tapped on the engine's own panel (rammp_feeding's start_meal way: re-asked every
        poll_s, each after a progress heartbeat, under the orchestrator's 120 s silence watchdog; the first wait
        RESEND_S, then the question sent again, once: an update just after its goal's accept is refused). Nothing
        tapped for timeout_s: "put_down" (the cup is not left in the gripper with nobody choosing). No UI
        (ui.connected False): "sip" before the first sip (as before the choice), else None. Stop: Cancelled."""
        buttons = [RETRY_BUTTON if last == "failed" else ANOTHER_BUTTON if last else SIP_BUTTON, PUT_DOWN_BUTTON]
        text = ui_text.sip_choice(last, failed)
        wait, start = RESEND_S, time.monotonic()
        while True:
            ctx.checkpoint()
            ctx.progress("choice", 0.05 if last is None else 0.95, "Waiting for a choice: a sip or the cup put down",
                         pausable=False)
            t0 = time.monotonic()
            left = C["timeout_s"] - (t0 - start)
            tapped = ui.ask(text, buttons, timeout_s=max(0.0, min(wait, left)))
            wait = C["poll_s"]
            if tapped not in ("sip", "put_down") and ui.connected is not False and \
                    time.monotonic() - start >= C["timeout_s"]:
                log.warning("  [give_sip] nothing tapped in %.0f s: putting the cup down", C["timeout_s"])
                tapped, button = "put_down", "timeout"
            else:
                button = tapped
            if tapped in ("sip", "put_down"):
                log.info("  [give_sip] %s %s (%s)", "pressed" if button == tapped else "chose", tapped,
                         "before a sip" if last is None else "after: " + last)
                try:
                    from rammp_feeding import record
                    record.event("sip_choice", button=button, after=last)
                except Exception:  # noqa: BLE001  (never in the way of the choice)
                    pass
                return tapped
            if ui.connected is False:                        # no UI session at all: nothing to wait on
                return "sip" if last is None else None
            if time.monotonic() - t0 < 0.5:                  # the question not sent (the bridge not ready): no busy loop
                time.sleep(1.0)

    def _already_down(self, ctx, action_id: str) -> dict:
        """put_down_drink with no cup in the gripper (the session's): nothing to do, nothing moved, Done -- after
        give_sip's own Put the cup down, the orchestrator's put_down_drink is a no-op, not a refusal."""
        log.info("  [%s] the gripper holds no cup: nothing to put down, nothing moved", action_id)
        self._notice_due(ctx, "done")
        told = getattr(self, "_told", "")                    # (the fingers empty where the cup was said held)
        RunUI(ctx, self._label(action_id), cancel=lambda: cancel_own_run(self), logger=log).done(
            told or ui_text.ALREADY_DOWN)
        return {"put_down": True, "already_down": True, **({"not_in_gripper": True} if told else {})}

    def _label(self, action_id: str) -> str:
        return next((a.label for a in self.actions if a.action_id == action_id), action_id)

    def _refuse(self, ctx, action_id: str, error: EngineError) -> None:
        """A refusal before anything moved: logged with its raw message, said on the UI in plain words
        (ui_text), raised."""
        log.error("  [%s] refused (%s): %s", action_id, error.error_code, error)
        self._notice_due(ctx, "refused")
        RunUI(ctx, self._label(action_id), cancel=lambda: cancel_own_run(self), logger=log).refuse(
            ui_text.failure(error.error_code, str(error), moved=False))
        raise error

    def _failed(self, ctx, ui, action_id: str, stage: str, error: Exception) -> None:
        """A run that failed: the raw error in the log and the run record (event action_failed), the plain words on
        the UI (ui_text: what happened, whether the cup is still in the gripper, what to do). After the person's own
        Stop, RunUI.motion has already said Stopped."""
        code = getattr(error, "error_code", "exception")
        log.error("  [%s] failed at %s (%s): %s", action_id, stage, code, error)
        try:
            from rammp_feeding import record
            record.event("action_failed", action=action_id, stage=stage, error_code=code, message=str(error)[:500])
        except Exception:  # noqa: BLE001  (never in the way of the result)
            pass
        if ui.user_stopped:
            return
        held = self._holding()
        self._notice_due(ctx, "failed")
        ui.error(ui_text.failure(code, str(error), held=held) if isinstance(error, EngineError)
                 else ui_text.unexpected(error, held=held))

    @staticmethod
    def _notice_due(ctx, phase: str) -> None:
        """One progress item before a final notice: the orchestrator restarts its 120 s silence watchdog at each
        one, so the notice's wait for Done (RunUI.NOTICE_TIMEOUT_S, 60 s) never runs into it."""
        try:
            ctx.progress(phase, 1.0, phase, pausable=False)
        except Exception:  # noqa: BLE001
            pass

    def _write_holding(self, ctx, picked: dict) -> None:
        """rammp-drinking#6: a successful pick_up_drink (standalone, or the pick phase of drink) writes the
        gripper to holding this instance (skipped without a tapped instance_id, e.g. a direct goal)."""
        instance_id = getattr(self, "instance_id", "")
        if picked.get("holding") and instance_id:
            ctx.write_world_state(gripper={"holding": instance_id})
            self._said_holding = True

    def _write_put_down(self, ctx, put: dict) -> None:
        """rammp-drinking#6: a successful put_down_drink (standalone, or the put-down phase of drink) writes
        the gripper back to empty."""
        if put.get("put_down"):
            ctx.write_world_state(gripper={"holding": None})
            self._said_holding = False

    def _mine_after(self, action_id: str) -> None:
        """This process's belief (self._mine), as a run ends: the cup picked here (a pick that got as far as the hold,
        whether it then succeeded, failed or was stopped) and still held -- the tapped cup's id, else a fresh one;
        the session not holding: none. The only ground held_state has to re-report the cup to an orchestrator that
        lost it. In memory only: a fresh process has none."""
        from rammp_feeding import held_state as H
        if not self._holding():
            self._mine = None
        elif action_id in ("pick_up_drink", "drink") and getattr(self, "_mine", None) is None:
            self._mine = getattr(self, "instance_id", "") or H._fresh_id(H.CUP)

    def _sync_held(self, ctx) -> None:
        """gripper.holding as the session has it (drink_state.json: what execute() itself refuses on), written
        where it changed during this run and was not yet said: a pick that failed or was stopped after the hold
        (still held), a put-down that failed after the fingers let go, or one refused because they read open
        (no longer held). Without it the orchestrator keeps surfacing a cup that is on the table as the held
        object, or none for the one in the fingers. Only this run's own change is written (an empty gripper
        is never written over something else's hold). After a cancel the request still goes out, but the
        engine library does not wait for its answer (it raises Cancelled): logged, never raised. Never
        changes how the action ends."""
        try:
            now = self._holding()
            if self._said_holding is None or now == self._said_holding:
                return
            self._said_holding = now
            instance_id = getattr(self, "instance_id", "")
            if now and not instance_id:                      # (a direct goal, no tapped cup to name)
                return
            ctx.write_world_state(gripper={"holding": instance_id if now else None})
            log.info("  world state: the gripper %s", "holds %s" % instance_id if now else "is empty")
        except Cancelled:
            log.warning("  world state: gripper.holding sent as the action was cancelled; its answer not awaited")
        except Exception as e:  # noqa: BLE001  (the action's outcome is decided elsewhere)
            log.warning("  world state: gripper.holding not written (%s: %s)", type(e).__name__, e)

    def _mock(self, action_id, ctx) -> dict:
        """No hardware: a RunUI panel (progress + Stop) stands in for the arm actually moving, so the UI's
        behaviour (Stop, the final notice) can be exercised without it. Stop cancels like the orchestrator's own
        cancel would (RunUI.motion's `cancel` callback)."""
        label = self._label(action_id)
        ui = RunUI(ctx, label, cancel=lambda: cancel_own_run(self), logger=log)

        def do_work():
            for pct in (0.5, 1.0):
                ctx.checkpoint()
                ui.moving(f"{label} (mock)", pct, action_id)
                time.sleep(0.5)
            self._mock_holding = action_id == "pick_up_drink" or (action_id == "give_sip" and self._mock_holding)
            if action_id in ("pick_up_drink", "drink"):
                self._write_holding(ctx, {"holding": True})
            if action_id in ("put_down_drink", "drink"):
                self._write_put_down(ctx, {"put_down": True})
            return {"pick_up_drink": {"holding": True}, "give_sip": {"sip_given": True},
                    "put_down_drink": {"put_down": True},
                    "drink": {"sip_given": True, "put_down": True}}[action_id]
        result = ui.motion(f"{label} (mock).", do_work)
        ctx.progress(action_id, 1.0, "Done (mock)", pausable=False)
        ui.done(ui_text.done(action_id, result), mock=True)
        return result

    # ------------------------------------------------------------------ the robot, per action
    def _grip(self, position: float, speed: float | None = None, force: float | None = None) -> float | None:
        """The fingers to position through the engine library (the action's token), and where they stopped."""
        from rammp_drinking import actions
        from rammp_feeding.arm import MoveError
        speed, force = config.grip_args(speed, force)
        if not self.arm.gripper(float(position), float(config.D().grasp.gripper_timeout_s), force=force, speed=speed):
            raise MoveError("the gripper: %s" % (self.arm.last_error or "refused"))
        return actions.fingers(self.arm)

    def _robot(self, check):
        from rammp_feeding.ros import Robot
        from rammp_drinking import planner_wait
        return planner_wait.install(Robot(node=self, group=self._group, roles=("camera",), check=check,
                                          static_tf=lambda msg: None, reset=self._reset, token=self._assigned_token))


def main():
    run(Drinking)


if __name__ == "__main__":
    main()
