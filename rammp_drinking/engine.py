"""rammp_drinking as a RAMMP capability engine (rammp-kitchen-capability-engines' CapabilityEngine): registered with the
orchestrator, it runs an action only when the orchestrator starts one -- nothing moves otherwise.

  pick_up_drink   the wrist camera finds the cup's handle from drink_gaze; the gripper picks the cup up by it and holds it
                  at drink_hold
  give_sip        the cup to the user's mouth (an open mouth, delivery.stop_m short of it), held there sip_s, and back;
                  with drinking.sip.choice.use, the engine's own buttons first (Take a sip / Put the drink down) and
                  after each sip (Another sip / Put the drink down): Put the drink down is put_down_drink's, in this action
  put_down_drink  the cup set back where it was picked up, the gripper lets go, and the arm goes home (the gripper
                  holding no cup: Done, nothing moved)
  drink           full drink cycle in one action: pick_up_drink -> give_sip -> put_down_drink (always puts cup down)

The gripper is commanded here (open holds the handle from inside, closed lets go: the old system's grasp), through the
engine library's self.arm. Each action builds its own ros.Robot on this node (rammp_feeding's): its subscriptions,
clients and publishers live only while it runs. Our world goes into the shared planner while the action plans and the
planner's own comes back as it ends. A cancel stops the move in flight and ends the action as cancelled; the next one
first backs away from the user or out of the handle (actions.recover).

    ros2 launch rammp_drinking drinking.launch.py                          # with the orchestrator
    ros2 launch rammp_drinking drinking.launch.py use_orchestrator:=false  # standalone
"""

from __future__ import annotations

import logging
import threading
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


def _pick_record():
    """The pick's folder in this run's record (each look's frames, depth and SAM3 masks: 2026-12-08's no-handle picks
    left none to look at), None with the record off. In the session's own folder: never record.stage, whose
    latest_bite() would take the last meal's bite (runs/latest) in a drink run."""
    from rammp_feeding import record
    d = record.here()
    if d is None:
        return None
    d = d / "pick"
    d.mkdir(parents=True, exist_ok=True)
    return d


# the run record's folder per action: the CLI command's name (rammp kit eval drink reads drink_<command>)
RUN_NAMES = {"pick_up_drink": "pick", "give_sip": "sip", "put_down_drink": "put_down", "drink": "drink"}

# give_sip's and drink's own buttons (drinking.sip.choice / drinking.sip.panel): RunUI.ask adds Stop
SIP_BUTTON = {"button_id": "sip", "label": "Take a sip", "default": True}
ANOTHER_BUTTON = {"button_id": "sip", "label": "Another sip", "default": True}
RETRY_BUTTON = {"button_id": "sip", "label": "Try again", "default": True}
PUT_DOWN_BUTTON = {"button_id": "put_down", "label": "Put the drink down"}
DONE_SIP_BUTTON = {"button_id": "done", "label": "Done sipping", "default": True}
NOT_NOW_BUTTON = {"button_id": "not_now", "label": "Not now"}
CANCEL_SIP_BUTTON = {"button_id": "cancel_sip", "label": "Cancel sip"}
TRY_PICK_BUTTON = {"button_id": "retry", "label": "Try again", "default": True}
CANCEL_PICK_BUTTON = {"button_id": "cancel", "label": "Cancel"}
ALIGN_LEFT_BUTTON = {"button_id": "left", "label": "← Left (3 mm)"}
ALIGN_RIGHT_BUTTON = {"button_id": "right", "label": "Right (3 mm) →"}
ALIGN_INSERT_BUTTON = {"button_id": "insert", "label": "Insert", "default": True}
NO_SESSION_TOKEN = "no session token in the goal: the screen would not show this drink; press Start again"
RESEND_S = 1.0      # a question's first wait: then sent again, once (an update just after its goal's accept is refused)
REPEAT_AT = 3       # consecutive identical pick-up failures before suggesting moving/turning the cup


class CancelSip(BaseException):
    """Cancel sip tapped on the carry/approach panel: raised once by check() so the arm halts cleanly and takes the
    cup back to drink_hold without ending the drinking session (mirrors rammp_feeding.engine.NoFood)."""


class _SipPress:
    """Single in-place delivery panel from swing through sip hold at the mouth (mirrors rammp_feeding._BitePress).

    While open, RunUI's Stop watcher is quieted and this thread is the sole reader of UI button events (50 ms poll):
      - during carry / mouth look / approach: Cancel sip + Stop
      - at the mouth (first call to __call__): Done sipping (default) + Not now + Stop
    Stop cancels the action; Cancel sip sets cancel_sip so check() raises CancelSip once; Done sipping / Not now end
    the mouth hold immediately and return the cup to drink_hold."""

    def __init__(self, ui, ctx):
        self.ui, self.ctx = ui, ctx
        self.shown, self.pressed, self.t_poll = False, None, 0.0
        self.cancel_sip, self.raised, self.message = threading.Event(), False, None
        self.quit = threading.Event()
        self.reader, self.lock = None, threading.Lock()
        self._owner = threading.get_ident()

    @staticmethod
    def buttons(mouth: bool) -> list:
        try:
            from capability_ui.panels import STOP
        except ImportError:
            STOP = {"button_id": "stop", "label": "Stop"}
        return ([DONE_SIP_BUTTON, NOT_NOW_BUTTON] if mouth else [CANCEL_SIP_BUTTON]) + [STOP]

    def open(self, message: str) -> None:
        self.ui.quiet()
        self.update(message)
        self.reader = threading.Thread(target=self.read_loop, name="sip-panel", daemon=True)
        self.reader.start()

    def update(self, message: str) -> bool:
        if message == "Taking the drink back":
            self.close()
            return False
        with self.lock:
            if not self.shown:
                self.message = message
                self.ui.send(message, self.buttons(False))
        return True

    def close(self) -> None:
        self.quit.set()
        if self.reader is not None:
            self.reader.join(timeout=1.0)
        self.reader = None

    @property
    def active(self) -> bool:
        return self.reader is not None and not self.quit.is_set()

    def read_loop(self) -> None:
        while not self.quit.is_set():
            try:
                self.poll_once()
            except Cancelled:
                return
            except Exception as e:  # noqa: BLE001
                log.info("  the sip's panel: %s: %s", type(e).__name__, e)
            self.quit.wait(0.05)

    def poll_once(self) -> None:
        from rammp_feeding import record
        event = self.ctx.poll_ui_event() or {}
        if event.get("type") != "button":
            return
        button = event.get("button_id")
        if button == "stop":
            stop = getattr(self.ui, "_stop", None)
            if stop is not None:
                stop()
            raise Cancelled()
        if button == CANCEL_SIP_BUTTON["button_id"] and not self.shown and not self.cancel_sip.is_set():
            self.cancel_sip.set()
            try:
                record.event("sip_button", button=button, at="carry")
            except Exception:  # noqa: BLE001
                pass
            log.info("  [drinking] pressed cancel_sip during carry")
        elif button in (DONE_SIP_BUTTON["button_id"], NOT_NOW_BUTTON["button_id"]) and self.shown and self.pressed is None:
            self.pressed = button
            try:
                record.event("sip_button", button=button, at="mouth")
            except Exception:  # noqa: BLE001
                pass
            log.info("  [drinking] pressed at the mouth: %s", button)

    def raise_if_cancelled(self) -> None:
        """CancelSip, once, on the main action thread only (never stolen by background threads)."""
        if threading.get_ident() != self._owner:
            return
        if self.cancel_sip.is_set() and not self.raised:
            self.raised = True
            raise CancelSip()

    def __call__(self):
        if self.pressed is not None:
            return self.pressed
        if not self.shown:
            with self.lock:
                self.shown = True
                if self.reader is None:
                    self.ui.quiet()
                self.ui.send(ui_text.AT_MOUTH, self.buttons(True))
        if self.ctx.cancelled():
            raise Cancelled()
        self.raise_if_cancelled()
        if self.reader is None:
            now = time.monotonic()
            if now - self.t_poll >= 0.05:
                self.t_poll = now
                self.poll_once()
        return self.pressed


class Drinking(UiGoalRetry, CapabilityEngine):
    display_name = "Drinking"
    perception_classes = ["drink cup", "cup", "mug", "can", "soda can", "drink can"]
    required_resources = ["arm", "gripper"]                  # the gripper holds the cup: commanded here, through self.arm
    actions = [
        Action("pick_up_drink", "Pick up the drink", sticky_followup=True),
        Action("give_sip", "Take a sip", sticky_followup=True),
        Action("put_down_drink", "Put the drink down"),
        Action("drink", "Have a drink"),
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
        self._carry = None                                   # active _SipPress panel during carry/mouth
        self._world_client = None                            # the orchestrator's world state now (gaze.locate)
        try:
            from rclpy.callback_groups import ReentrantCallbackGroup
            from rammp_orchestrator_interfaces.srv import GetWorldState
            from capability_engine.engine import ORCHESTRATOR
            self._world_client = self.create_client(GetWorldState, "%s/get_world_state" % ORCHESTRATOR,
                                                    callback_group=ReentrantCallbackGroup())
        except Exception as e:  # noqa: BLE001                  (older interfaces: the activate's snapshot only)
            log.info("  the orchestrator's get_world_state is not available here (%s): the tapped cup from the "
                     "activate's snapshot only", e)
        self._reach_pub = None
        if not getattr(self, "mock", False):
            try:
                from rammp_drinking import reachability
                self._reach_pub = reachability.LiveTopicOverlay(self)
            except Exception as e:  # noqa: BLE001
                log.debug("  reachability live topic publisher skipped: %s", e)
            try:
                from rammp_drinking import handle_model, vessel
                if vessel.kind() == "mug" and handle_model.available():   # (the handle's model: the mug's only)
                    threading.Thread(target=handle_model.warm, kwargs={"log_fn": lambda m: log.info("  %s", m)},
                                     name="handle_model_warm", daemon=True).start()
            except Exception as e:  # noqa: BLE001
                log.debug("  handle model warm skipped: %s", e)

    def _holding(self) -> bool:
        return self._mock_holding if self.mock else bool(config.session().get("holding"))

    # ------------------------------------------------------------------ the engine contract
    def availability(self, instance_id, world_state):
        """rammp-drinking#6: pick_up_drink/drink are offered only while the gripper is empty (unconditional even when
        world_state_checking_bypass is True, matching Feeding.availability so a second pick is never offered while the
        gripper holds a fork or cup); give_sip/put_down_drink need the gripper holding a drink when bypass is False.
        The tapped instance and the world state are kept for the goal that follows (gaze_from_selection)."""
        from rammp_feeding import selection
        selection.keep(instance_id, world_state)
        if not self._panels():                               # (drinking.sip.panel.use off: main's offer, as before #37)
            return self._availability_main(world_state)
        holding = (world_state.get("gripper") or {}).get("holding")
        held_class = ((world_state.get("objects") or {}).get(holding) or {}).get("perception_class")
        empty_why = "the gripper already holds %s" % holding if holding else ""
        holding_drink = (held_class in self.perception_classes) or self._holding()
        if world_state.get("world_state_checking_bypass", True):
            held_now = bool(holding) or self._holding()
            held_why = "" if held_now else "the gripper holds no drink"
            return [ActionAvailability(action_id="drink", available=not holding, reason=empty_why),
                    ActionAvailability(action_id="pick_up_drink", available=False, reason="use drink"),
                    ActionAvailability(action_id="give_sip", available=held_now, reason=held_why),
                    ActionAvailability(action_id="put_down_drink", available=held_now, reason=held_why)]
        holding_why = "" if holding_drink else ("the gripper holds nothing to drink from" if not holding else
                                                "the gripper holds something else, not a drink")
        return [ActionAvailability(action_id="drink", available=not holding, reason=empty_why),
                ActionAvailability(action_id="pick_up_drink", available=False, reason="use drink"),
                ActionAvailability(action_id="give_sip", available=holding_drink, reason=holding_why),
                ActionAvailability(action_id="put_down_drink", available=holding_drink, reason=holding_why)]

    def _availability_main(self, world_state):
        """The offer before rammp-drinking#37: every action when world_state_checking_bypass (true by default);
        otherwise pick_up_drink/drink only while the gripper is empty, give_sip/put_down_drink only while it holds a
        drink (`gripper.holding`'s object looked up for its `perception_class`, among this engine's own)."""
        if world_state.get("world_state_checking_bypass", True):
            return [ActionAvailability(action_id=a.action_id, available=True, reason="") for a in self.actions]
        holding = (world_state.get("gripper") or {}).get("holding")
        held_class = ((world_state.get("objects") or {}).get(holding) or {}).get("perception_class")
        holding_drink = held_class in self.perception_classes
        empty_why = "the gripper already holds the cup" if holding else ""
        holding_why = "" if holding_drink else ("the gripper holds nothing to drink from" if not holding else
                                                "the gripper holds something else, not a drink")
        return [ActionAvailability(action_id="pick_up_drink", available=not holding, reason=empty_why),
                ActionAvailability(action_id="give_sip", available=holding_drink, reason=holding_why),
                ActionAvailability(action_id="put_down_drink", available=holding_drink, reason=holding_why),
                ActionAvailability(action_id="drink", available=not holding, reason=empty_why)]

    @staticmethod
    def _panels() -> bool:
        """drinking.sip.panel.use (off by default): rammp-drinking#37's touchscreen flow -- the carry/mouth panel
        (_SipPress), the pick's Try again / Cancel, `drink` as several sips with the sip's choice between them, the
        buttons' "default" key, and availability() hiding drink/pick_up_drink while gripper.holding is set even with
        world_state_checking_bypass. Off: each of these as before #37."""
        return bool(((config.D().get("sip", None) or {}).get("panel", None) or {}).get("use", False))

    def execute(self, action_id, params, ctx):
        """Run the action and log its duration + outcome (mirrors rammp_feeding.Feeding.execute). The look at the cup
        reads the orchestrator's world state afresh at every look of this goal (gaze.bind)."""
        from rammp_drinking import gaze, vessel
        t0 = time.time()
        if action_id in ("pick_up_drink", "drink"):
            active_vessel = vessel.kind()                    # drinking.vessel: the can (a mug only where a site says)
        else:                                                # (give_sip, put_down_drink: what was picked up)
            active_vessel = config.session().get("vessel") or vessel.kind()
        gaze.bind(lambda: self._world_now(ctx), t0)
        try:
            with vessel.using(active_vessel):
                result = self._execute(action_id, params, ctx)
        except BaseException as e:
            self._returned(action_id, t0, "raised %s: %s" % (type(e).__name__, e))
            raise
        finally:
            gaze.unbind()
        self._returned(action_id, t0, "returned %s" % (result,))
        return result

    def _world_now(self, ctx, timeout_s: float = 2.0) -> dict | None:
        """The orchestrator's world state now (/rammp_orchestrator/get_world_state: the same snapshot an activate
        carries, its objects the tracker's latest), or None: standalone, no such service, no answer in timeout_s."""
        import json
        from capability_engine.arm import wait_until
        client = self._world_client
        if client is None or not getattr(self, "orchestrated", True):
            return None
        if not wait_until(client.service_is_ready, timeout_s, ctx):
            log.info("  the orchestrator's get_world_state did not answer: the tapped cup from the activate's snapshot")
            return None
        from rammp_orchestrator_interfaces.srv import GetWorldState
        future = client.call_async(GetWorldState.Request())
        if not wait_until(future.done, timeout_s, ctx) or future.result() is None:
            log.info("  the orchestrator's get_world_state timed out: the tapped cup from the activate's snapshot")
            return None
        return json.loads(future.result().snapshot_json or "{}")

    def _require_session(self, action_id: str) -> None:
        """Orchestrated with an all-zero session token: panels would be skipped, so fail fast before moving."""
        if getattr(self, "orchestrated", False) and bytes(getattr(self, "_assigned_token", bytes(16))) == bytes(16):
            log.error("  [%s] %s (source: orchestrator)", action_id, NO_SESSION_TOKEN)
            error = EngineError("no_session_token", NO_SESSION_TOKEN, recoverable=True)
            error.payload = {"source": "orchestrator", "stage": "starting", "detail": NO_SESSION_TOKEN}
            raise error                                      # (no panel: without the token none would show)

    @staticmethod
    def _returned(action_id: str, t0: float, outcome: str) -> None:
        from rammp_feeding import record
        s = round(time.time() - t0, 1)
        log.info("[%s] result to the engine library after %.1f s: %s", action_id, s, outcome)
        try:
            record.event("action_result", action=action_id, outcome=outcome[:500], seconds=s)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _near_user(arm, stage: str = "") -> bool | None:
        near_stages = ("swing", "present", "look", "wait", "approach", "sip", "back")
        if arm is None:
            return stage in near_stages if stage else None
        try:
            from rammp_drinking.actions import at_user
            import numpy as np
            # Read the cached joint sample directly without calling robot.joint_sample()/check() so this still works
            # after Stop sets ctx.cancelled().
            cached = getattr(getattr(arm, "robot", None), "_joint", None)
            if cached is None:
                return stage in near_stages if stage else None
            q = [float(v) for v in np.degrees(cached[1])]
            return at_user(arm, q=q)
        except Exception:  # noqa: BLE001
            return stage in near_stages if stage else None

    def _execute(self, action_id, params, ctx):
        if self.mock:                                        # (no hardware: the actions' results, nothing moves)
            return self._mock(action_id, ctx)
        self._require_session(action_id)
        from rammp_drinking import actions, wrist_view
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
        is_full_cycle = action_id == "drink"
        is_pick_only = action_id == "pick_up_drink"
        # Reconcile stale drink_state.json / utensil_state.json against the live gripper encoder so a canceled run or
        # manually removed fork/cup never falsely blocks a fresh drink pick.
        from rammp_feeding import fork
        live_pos = actions.fingers(getattr(self, "arm", None))
        if live_pos is not None:                             # (every action: a cup taken out by hand is not held)
            if holding and actions.no_cup(live_pos):
                log.info("  [%s] stale drink_state.json holding=True (live gripper=%.3f, empty): clearing to empty",
                         action_id, live_pos)
                config.save_session(dict(config.session(), holding=False))
                holding = False
            if (is_pick_only or is_full_cycle) and not holding and fork.holding() and live_pos < 0.15:
                log.info("  [%s] stale utensil_state.json holding=True (live gripper=%.3f, open/empty): clearing",
                         action_id, live_pos)
                fork.save_state(dict(fork.state(), holding=False, in_holder=False))
        if action_id == "put_down_drink" and not holding:   # (the cup already down: give_sip's Put the drink down)
            return self._already_down(ctx, action_id, quiet=self._in_meal(params))
        if (is_pick_only or is_full_cycle) and holding and self._choice()["use"]:
            # the held cup is not seen on the table, so the orchestrator drops its selection; the user can only reach
            # the drink actions through another cup track: a second pick is never tried, give_sip's choice instead
            log.info("  [%s] the gripper already holds the cup: give_sip's choice (a sip or the cup put down) "
                     "instead of a second pick", action_id)
            action_id = "give_sip"
            is_full_cycle = False
            is_pick_only = False
        needs_empty = is_pick_only or is_full_cycle
        if needs_empty and not holding and fork.holding():   # (one gripper: the pick would open it on the fork)
            self._refuse(ctx, action_id, EngineError(
                "fork_held", "REFUSED, nothing moved: the gripper holds the fork (utensil_state.json) -- put it back "
                "first", recoverable=True))
        if needs_empty and holding or not needs_empty and not holding:
            self._refuse(ctx, action_id, EngineError(
                "already_holding" if holding else "not_holding",
                "the gripper already holds the cup" if holding else "the gripper holds no cup", recoverable=False))

        self._said_holding = holding                         # (the session at the start: what the world was told)

        def check():                                         # polled by every wait and every move in flight
            if ctx.cancelled():
                raise Cancelled()
            carry = getattr(self, "_carry", None)
            if carry is not None:
                carry.raise_if_cancelled()
        stage = ["starting"]
        high_pct = [0.0]
        label = self._label(action_id)
        ui = RunUI(ctx, label, cancel=lambda: cancel_own_run(self), logger=log)

        def step(name, pct, message):
            stage[0] = name
            pct = max(high_pct[0], min(1.0, float(pct)))
            high_pct[0] = pct
            self._sync_held(ctx)                             # the cup taken or let go since the last step: said now
            ctx.checkpoint()                                 # pause and cancel between steps
            ctx.progress(name, pct, message, pausable=False)
            carry = getattr(self, "_carry", None)
            if carry is not None and carry.active:
                if not carry.update(message):
                    ui.moving(message, pct, name)
            else:
                ui.moving(message, pct, name)
            log.info("  [%s] %s", action_id, message)

        def grip(position: float, speed: float | None = None, force: float | None = None) -> float | None:
            return self._grip(position, speed, force)
        grip.position = lambda: actions.fingers(self.arm)    # (re-read: the hold judged where the fingers come to rest)
        grip.state = lambda: actions.finger_state(self.arm)  # (position + current trace for can.squeeze contact check)
        robot = arm = None
        from rammp_feeding import record
        record.end_session()
        record.session("drink_" + RUN_NAMES[action_id])      # (record.enabled: the run record, named as the CLI's)
        direct = [self._meal_direct(action_id, params) if needs_empty else None]   # (the meal's can: used once)
        in_meal = self._in_meal(params)

        def do_pick() -> dict | None:
            from rammp_drinking import vessel
            align_on = bool(((vessel.G().get("align_check", None) or {}).get("use", False))) and getattr(ui, "connected", False)
            view = wrist_view.WristView(ui, robot, arm) if (wrist_view.on() or align_on) and getattr(ui, "connected", False) else None
            if view is not None:
                view.look()

            def pick_step(name, pct, message):
                if view is not None and name == "hold":
                    view.close()
                scaled = 0.40 * float(pct) if is_full_cycle else float(pct)
                step(name, scaled, message)

            def ask_align(offset_mm: float, gap_m: float, timeout_s: float):
                if view is not None:
                    view.align_mode(True, gap_m=gap_m)
                if abs(offset_mm) < 0.5:
                    off_txt = "centered"
                else:
                    off_txt = "%s %.0f mm" % ("left" if offset_mm > 0 else "right", abs(offset_mm))
                msg = "Check gripper line with handle (%s). Nudge 3 mm or press Insert." % off_txt
                scaled = 0.40 * 0.50 if is_full_cycle else 0.50
                ctx.progress("grasp", scaled, msg, pausable=False)
                ans = ui.ask(msg, [ALIGN_LEFT_BUTTON, ALIGN_RIGHT_BUTTON, ALIGN_INSERT_BUTTON],
                             title="Check Handle Alignment", timeout_s=timeout_s)
                if ans not in ("left", "right") and view is not None:
                    view.align_mode(False)
                return ans

            d, direct[0] = direct[0], None                   # (a retry after a miss: today's search, not the meal's)
            try:
                return actions.pick_up(robot, arm, grip, pick_step, out=_pick_record(),
                                       on_handle=(view.aim if view is not None else None),
                                       align_check=(ask_align if align_on else None), direct=d)
            finally:
                if view is not None:
                    view.close()

        def do_sip() -> int:
            if self._face is None:
                from rammp_feeding.face import Face
                self._face = Face()
            press = _SipPress(ui, ctx) if self._panels() and getattr(ui, "connected", False) else None
            if press is not None:
                self._carry = press
                press.open("Bringing the drink over")
            def sip_step(name, pct, message):
                scaled = 0.40 + 0.40 * float(pct) if is_full_cycle else float(pct)
                step(name, scaled, message)

            try:
                return actions.give_sip(robot, arm, self._face, sip_step,
                                        open_timeout_s=float(config.cfg.node.open_mouth_timeout_s),
                                        fingers=grip.position, pressed=press)
            except CancelSip:
                if press is not None:
                    press.close()
                self._carry = None
                back_pct = 0.85 if not is_full_cycle else 0.74
                step("back", back_pct, "Taking the drink back")
                self._cancel_sip_back(robot, arm, say=lambda text: step("back", back_pct, text))
                return 8
            finally:
                if press is not None:
                    press.close()
                self._carry = None

        def do_put_down() -> dict:
            def put_step(name, pct, message):
                scaled = 0.80 + 0.18 * float(pct) if is_full_cycle else float(pct)
                step(name, scaled, message)
            put = actions.put_down(robot, arm, grip, put_step, end_home=not in_meal)
            self._write_put_down(ctx, put)
            return put

        def do_work():
            nonlocal robot, arm
            robot = self._robot(check)
            step("setup", 0.0, "Getting the arm ready")
            from rammp_drinking.mug import Gripper
            arm = Arm(robot, held=Gripper())
            # Warm full-cycle reachability cache asynchronously on first run (~1 s once, <1 ms after)
            try:
                from rammp_drinking import reachability
                threading.Thread(target=reachability.get_reach_map, args=(arm,),
                                 name="drink_reach_warm", daemon=True).start()
            except Exception:  # noqa: BLE001
                pass
            actions.recover(robot, arm, say=lambda text: step("setup", 0.05, text))
            if direct[0] is None:
                actions.start_from_home(robot, arm, say=lambda text: step("setup", 0.06, text))
            else:                                            # (the meal's look: empty, closed, clear of the table)
                log.info("  [%s] from the meal's look straight to the can: not home first", action_id)
            if is_pick_only:
                self._align_before_pick(robot, arm, ctx, ui, in_meal=in_meal)
                picked = self._pick_loop(ctx, ui, do_pick, stage=lambda: stage[0], high_pct=high_pct, arm=arm,
                                         in_meal=in_meal)
                self._write_holding(ctx, picked)
                return picked
            if action_id == "give_sip":
                return self._sips(ctx, ui, do_sip, do_put_down, stage=lambda: stage[0], high_pct=high_pct)
            if is_full_cycle and not self._panels():   # (as before #37: one pick, one sip, the put-down)
                picked = do_pick()
                self._write_holding(ctx, picked)
                rc = do_sip()
                put = do_put_down()
                out = {"sip_given": rc == 0, "put_down": bool(put.get("put_down")),
                       "cup_xyz_m": picked.get("cup_xyz_m")}
                if put.get("home") is False:
                    out["home"] = False
                if rc != 0:
                    out["declined"] = True
                return out
            if is_full_cycle:
                self._align_before_pick(robot, arm, ctx, ui, in_meal=in_meal)
                picked = self._pick_loop(ctx, ui, do_pick, stage=lambda: stage[0], high_pct=high_pct, arm=arm,
                                         in_meal=in_meal)
                self._write_holding(ctx, picked)
                out = self._sips(ctx, ui, do_sip, do_put_down, stage=lambda: stage[0],
                                 first_immediate=True, finish_put_down=True, high_pct=high_pct)
                out["cup_xyz_m"] = picked.get("cup_xyz_m")
                return out
            return do_put_down()

        try:
            result = ui.motion(f"{label}: the arm is moving.", do_work,
                               stopped_note=lambda: ui_text.stopped_note(self._holding(),
                                                                         self._near_user(arm, stage[0]),
                                                                         stage=stage[0]))
        except Cancelled:
            raise
        except EngineError as error:
            self._failed(ctx, ui, action_id, stage[0], error, arm=arm, cause=error.__cause__, in_meal=in_meal)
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
            self._failed(ctx, ui, action_id, stage[0], error, arm=arm, cause=e, in_meal=in_meal)
            raise error
        except Exception as e:                               # (a bug: the engine library reports it as "exception")
            self._failed(ctx, ui, action_id, stage[0], e, arm=arm, in_meal=in_meal)
            raise
        finally:
            self._carry = None
            self._sync_held(ctx)                             # however it ended: the gripper as the session has it
            record.end_session()
            if robot is not None:
                if getattr(robot, "world_pushed", False):     # the shared planner's own world back, for its other users
                    try:
                        scene.restore_world(robot)
                    except Exception as e:  # noqa: BLE001
                        log.error("  the planner's own world was not restored (%s): it still holds ours", e)
                robot.close()
        self._notice_due(ctx, "done")
        if self._in_meal(params):                            # (feeding's meal_mode: its menu comes next, with no Done
            log.info("  [%s] inside a meal (params.meal): no Done notice, the caller's panel is next", action_id)
        else:                                                # to tap between a drink and the next bite)
            ui.done(ui_text.done(action_id, result, choice=self._choice()["use"]))
        return result

    @staticmethod
    def _cancel_sip_back(robot, arm, say) -> None:
        """Cancel sip (the swing, the look or the approach): the cup back at drink_hold, still held, and the sip's
        choice asked again (rc 8). Cut short mid-swing: back along the part of the swing already run (actions.
        back_along_swing: no mouth, no new plan). Otherwise, or where that way back is refused: actions.back (its
        guarded back-off to drink_deliver, then the swing's own way, else a plan to drink_hold), with the user's boxes
        in the planner's world when a mouth is known (the last measured, at most drinking.user_boxes.max_age_s old);
        near the user with none, a warning, and back() all the same: a cup left at the face is worse. The user's boxes
        are dropped however it ends (a Stop, a failed take-back): never carried into the next action. A failure is
        raised as "cancel sip; then taking it back" (_back_at_hold: not back at drink_hold)."""
        from rammp_drinking import actions
        from rammp_feeding import scene
        from rammp_feeding.arm import MoveError
        try:
            try:
                has_boxes = actions.user_boxes_from_last_mouth(arm) or scene.user_mouth() is not None
            except MoveError as e:                           # (a check of the boxes against drink_deliver refusing
                log.warning("  [give_sip] Cancel sip: %s -- taken back all the same", e)   # the next swing: not
                has_boxes = scene.user_mouth() is not None   # this way back)
            swung = actions.back_along_swing(arm)
            if swung:
                return
            if swung is False:
                log.warning("  [give_sip] Cancel sip mid-swing: not back along the swing (see above) -- back() instead")
            want_boxes = bool(config.D().get("user_boxes", {}).get("use", True))
            if want_boxes and not has_boxes and actions.at_user(arm):
                log.warning("  [give_sip] Cancel sip near the user with no recent mouth: taken back by back() (its "
                            "guarded back-off, then the swing's way or a plan) without the user's boxes")
            actions.back(robot, arm, config.session().get("to_deliver"), say=say)
        except MoveError as e2:
            raise MoveError("cancel sip; then taking it back: %s" % e2) from e2
        finally:
            scene.measured_mouth(None)

    def _live_cup_xy(self, robot, ctx, max_age_s: float = 15.0) -> tuple[float, float] | None:
        from rammp_feeding import selection
        base = str(config.cfg.arm.base_frame)
        snap = None
        w = self._world_now(ctx, timeout_s=1.0)
        if w is not None:
            k = selection.kept()
            snap = {"instance_id": k.get("instance_id", ""), "world": w, "t": time.time()}
        got = selection.locate(robot, base, self.perception_classes, max_age_s=max_age_s, snapshot=snap)
        if "xy" in got:
            return (float(got["xy"][0]), float(got["xy"][1]))
        any_got = selection.locate_any(robot, base, self.perception_classes, max_age_s=max_age_s, snapshot=snap)
        if any_got is not None and "xy" in any_got:
            return (float(any_got["xy"][0]), float(any_got["xy"][1]))
        return None

    def _align_before_pick(self, robot, arm, ctx, ui, in_meal: bool = False) -> None:
        """URDF-derived pre-start cup alignment check (empty gripper, before moving).
        Green and amber proceed immediately with zero extra clicks; only genuinely RED opens live ReachView
        with Start / Start anyway escape hatch. Skipped inside meal_mode (params.meal): feeding's meal_mode holds
        the wheelchair joystick (stick.Hold), so the user cannot drive to align during a meal leg."""
        if in_meal:
            log.info("  drink align: skipped inside meal_mode (chair held)")
            return
        if not (self._panels() and getattr(ui, "connected", False)) or self._holding():
            return
        try:
            from rammp_drinking import reachability
            rmap = reachability.get_reach_map(arm)
            if rmap is None:
                return
            cup_xy = self._live_cup_xy(robot, ctx)
            if cup_xy is None:
                return
            st, margin, _ = rmap.check_point(cup_xy)
            log.info("  drink align: tracked cup at (%.3f, %.3f) -> %s (margin %.1f deg)", *cup_xy, st, margin)
            if st in ("green", "amber"):
                return
        except Exception as e:  # noqa: BLE001
            log.debug("  drink align: pre-pick check skipped (%s: %s)", type(e).__name__, e)
            return
        reachability.guide_alignment(self, arm, ui, ctx, read_xy=lambda: self._live_cup_xy(robot, ctx),
                                     initial_xy=cup_xy, budget_s=float(config.cfg.get("reach.line_up_s", 120.0) or 120.0))
        ui.moving("Looking for the cup", 0.05, "gaze")

    # ------------------------------------------------------------------ pick-up retry & sip choice
    @staticmethod
    def _pick_retryable(error: Exception, stage: str) -> bool:
        """A pick-up failure that left the gripper empty and clear of the cup (handle not found, missed, seat/insert
        guard backed out): safe to offer Try again / Cancel instead of terminating the action. Never matches e-stops,
        driver aborts, or planner/robot errors (even during gaze/find)."""
        if type(error).__name__ in ("CupLost", "RobotError", "EngineError", "FileNotFoundError"):
            return False
        msg = str(error)
        return any(k in msg for k in (
            "missed the handle", "handle's face is",
            "no opening like the handle", "SAM3 found no", "no handle",
            "out of the arm's reach", "depth points",
        ))

    def _pick_loop(self, ctx, ui, pick_fn, stage=lambda: "", high_pct: list | None = None, arm=None,
                   in_meal: bool = False) -> dict:
        """Run pick_fn(); on a clean empty-gripper failure with a connected UI, show the live scene-camera
        reachability overlay and offer Try again / Cancel. Inside meal_mode (in_meal=True), skips the retry/alignment
        overlay and lets the failure return immediately to meal_mode's menu (matching rammp_feeding._meal_leg_ends).
        If the user cancels or the prompt times out, raises EngineError(..., recoverable=True)."""
        C = self._choice()
        tries = 0
        while True:
            try:
                return pick_fn()
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001
                if in_meal and not self._holding():
                    log.info("  [pick] inside a meal: empty-gripper failure at %s (%s) -- returning to meal menu",
                             stage(), e)
                    raise
                if not (self._panels() and C["use"] and getattr(ui, "connected", False) and not self._holding()
                        and self._pick_retryable(e, stage())):
                    raise
                tries += 1
                code, _ = CODES.get(stage(), ("pickup_failed", False))
                source = ui_text.source_of(code, e, stage())
                log.warning("  [pick] clean miss (%d) at %s (source: %s): %s -- asking user to retry or cancel",
                            tries, stage(), source, e)
                try:
                    from rammp_feeding import record
                    record.event("pick_retry_prompt", tries=tries, stage=stage(), source=source, message=str(e)[:2000])
                except Exception:  # noqa: BLE001
                    pass
                text = ui_text.pick_retry(code, str(e), tries=tries, repeat_at=REPEAT_AT, stage=stage(), error=e,
                                          source=source)
                reach_view = None
                if arm is not None and hasattr(self, "create_subscription"):
                    try:
                        from rammp_drinking import gaze, reachability
                        reach_view = reachability.ReachView(ui, self, arm, tapped_xy=gaze.last_cup_xy())
                        reach_view.start()
                    except Exception as rv_err:  # noqa: BLE001
                        log.debug("  reach overlay skipped: %s", rv_err)
                        reach_view = None
                try:
                    tapped = self._ask_choice(ctx, ui, text, [TRY_PICK_BUTTON, CANCEL_PICK_BUTTON], C,
                                              phase="pick_retry", high_pct=high_pct)
                finally:
                    if reach_view is not None:
                        reach_view.close()
                if tapped != "retry":
                    raise EngineError(code, str(e), recoverable=True) from e

    def _ask_choice(self, ctx, ui, text: str, buttons: list, C: dict, phase: str = "choice",
                    high_pct: list | None = None) -> str | None:
        """Poll RunUI.ask() with orchestrator heartbeats and timeout."""
        valid = {b["button_id"] for b in buttons}
        wait, start = RESEND_S, time.monotonic()
        pct = high_pct[0] if high_pct is not None else 0.5
        while True:
            ctx.checkpoint()
            ctx.progress(phase, pct, "Waiting for user choice", pausable=False)
            t0 = time.monotonic()
            left = C["timeout_s"] - (t0 - start)
            tapped = ui.ask(text, buttons, timeout_s=max(0.0, min(wait, left)))
            wait = C["poll_s"]
            if tapped in valid:
                return tapped
            if ui.connected is False or time.monotonic() - start >= C["timeout_s"]:
                return None
            if time.monotonic() - t0 < 0.5:
                time.sleep(1.0)

    @staticmethod
    def _choice() -> dict:
        """drinking.sip.choice (use, poll_s, timeout_s): defaults in code too (an overlay over an older image's
        drinking.yaml)."""
        C = (config.D().get("sip", None) or {}).get("choice", None) or {}
        return dict(use=bool(C.get("use", True)), poll_s=float(C.get("poll_s", 30.0)),
                    timeout_s=float(C.get("timeout_s", 120.0)))

    def _sips(self, ctx, ui, sip, put_down, stage=lambda: "", first_immediate: bool = False,
              finish_put_down: bool = False, high_pct: list | None = None) -> dict:
        """Run sip() as often as requested, then put_down() when Put the drink down is tapped or timeout_s elapses.
        first_immediate=True (used by `drink`): goes straight into the first sip without a redundant pre-sip prompt.
        finish_put_down=True (used by `drink`): always ends with put_down() even when choice is off or no UI."""
        C = self._choice()
        sips, last, failed = 0, None, None                   # last: None, "sip", "declined", "cancelled", "failed"
        failed_at = (None, None)                             # (the failed sip's source and stage: its question says them)
        while True:
            if last is None and first_immediate:
                choice = "sip"
            elif C["use"]:
                choice = self._ask_sip(ctx, ui, last, C, failed, high_pct=high_pct, failed_at=failed_at)
            else:
                choice = "sip" if last is None else ("put_down" if finish_put_down else None)
            if choice is None and finish_put_down:
                choice = "put_down"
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
                failed_at = (ui_text.source_of("delivery_failed", e, stage()), stage())
                log.warning("  [give_sip] the sip failed at %s (source: %s), the cup back at drink_hold: %s -- asking "
                            "again", failed_at[1], failed_at[0], e)
                try:
                    from rammp_feeding import record
                    record.event("sip_failed", stage=stage(), source=failed_at[0], message=str(e)[:2000])
                except Exception:  # noqa: BLE001
                    pass
                last, failed = "failed", str(e)
                continue
            if rc == 0:
                sips += 1
                last = "sip"
            elif rc == 8:
                last = "cancelled"
            else:
                last = "declined"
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

    def _ask_sip(self, ctx, ui, last, C: dict, failed: str | None = None, high_pct: list | None = None,
                 failed_at: tuple = (None, None)) -> str | None:
        """"sip" or "put_down", as tapped on the engine's own panel (rammp_feeding's start_meal way: re-asked every
        poll_s, each after a progress heartbeat, under the orchestrator's 120 s silence watchdog; the first wait
        RESEND_S, then the question sent again, once: an update just after its goal's accept is refused). Nothing
        tapped for timeout_s: "put_down" (the cup is not left in the gripper with nobody choosing). No UI
        (ui.connected False): "sip" before the first sip (as before the choice), else None. Stop: Cancelled."""
        buttons = [RETRY_BUTTON if last == "failed" else ANOTHER_BUTTON if last else SIP_BUTTON, PUT_DOWN_BUTTON]
        if not self._panels():                               # (the "default" key: with #37's panels only)
            buttons = [{k: v for k, v in b.items() if k != "default"} for b in buttons]
        text = ui_text.sip_choice(last, failed, source=failed_at[0], stage=failed_at[1])
        wait, start = RESEND_S, time.monotonic()
        pct = high_pct[0] if high_pct is not None else (0.05 if last is None else 0.95)
        while True:
            ctx.checkpoint()
            ctx.progress("choice", pct, "Waiting for a choice: a sip or the cup put down",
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

    @staticmethod
    def _meal_direct(action_id: str, params) -> dict | None:
        """The meal's can for the pick's direct path (meal_direct.validate), or None: today's pick, home first. Said
        in the log and the run record either way for a meal goal."""
        from rammp_drinking import meal_direct
        if not Drinking._in_meal(params):
            return None
        d, why = meal_direct.validate(params)
        if d is None:
            log.info("  [%s] inside a meal, the direct way to the can not taken (%s): home first and today's search",
                     action_id, why)
        else:
            log.info("  [%s] inside a meal: the can at (%.3f, %.3f) from the meal's look (%s, %.0f s old)", action_id,
                     *d["xy"], d.get("instance_id") or d.get("label") or "no id", d["age_s"])
        try:
            from rammp_feeding import record
            record.event("meal_direct", used=d is not None, stage="params", why=why or None,
                         xy=None if d is None else d["xy"], age_s=None if d is None else d["age_s"])
        except Exception:  # noqa: BLE001
            pass
        return d

    @staticmethod
    def _in_meal(params) -> bool:
        """The goal's params say {"meal": true}: rammp-feeding's meal_mode sent this action between its own panels
        (same session token). The closing Done notice is skipped, so the meal's menu follows at once (failures and
        Stop show their notices as ever); the put-down ends where the pick's way back ends, not at home; and a pick
        whose params carry the meal's can (params.drink) may go straight to it (_meal_direct, meal_direct.py)."""
        return isinstance(params, dict) and bool(params.get("meal"))

    def _already_down(self, ctx, action_id: str, quiet: bool = False) -> dict:
        """put_down_drink with no cup in the gripper (the session's): nothing to do, nothing moved, Done -- after
        give_sip's own Put the drink down, the orchestrator's put_down_drink is a no-op, not a refusal."""
        log.info("  [%s] the gripper holds no cup: nothing to put down, nothing moved", action_id)
        self._notice_due(ctx, "done")
        if not quiet:
            RunUI(ctx, self._label(action_id), cancel=lambda: cancel_own_run(self), logger=log).done(ui_text.ALREADY_DOWN)
        return {"put_down": True, "already_down": True}

    def _label(self, action_id: str) -> str:
        return next((a.label for a in self.actions if a.action_id == action_id), action_id)

    def _refuse(self, ctx, action_id: str, error: EngineError) -> None:
        """A refusal before anything moved: logged with its raw message, said on the UI in plain words
        (ui_text), raised."""
        source = ui_text.source_of(error.error_code, error, "starting")
        log.error("  [%s] refused (%s, source: %s): %s", action_id, error.error_code, source, error)
        if getattr(error, "payload", None) is None:          # (the result's machine fields)
            error.payload = {"source": source, "stage": "starting", "detail": str(error)}
        try:
            from rammp_feeding import record
            record.event("action_failed", action=action_id, stage="starting", source=source,
                         error_code=error.error_code, message=str(error)[:2000])
        except Exception:  # noqa: BLE001
            pass
        self._notice_due(ctx, "refused")
        RunUI(ctx, self._label(action_id), cancel=lambda: cancel_own_run(self), logger=log).refuse(
            ui_text.failure(error.error_code, str(error), moved=False, stage="starting", error=error, source=source))
        raise error

    def _failed(self, ctx, ui, action_id: str, stage: str, error: Exception, arm=None, cause=None,
                in_meal: bool = False) -> None:
        """A run that failed: the raw error in the log and the run record (event action_failed), the plain words on
        the UI (ui_text: what happened, whether the cup is still in the gripper, what to do). After the person's own
        Stop, RunUI.motion has already said Stopped. Inside meal_mode with an empty gripper (in_meal and not held),
        skips the blocking error notice so meal_mode's menu displays the failure immediately."""
        code = getattr(error, "error_code", "exception")
        source = ui_text.source_of(code, cause if cause is not None else error, stage)
        log.error("  [%s] failed at %s (%s, source: %s): %s", action_id, stage, code, source, error)
        if isinstance(error, EngineError) and getattr(error, "payload", None) is None:   # (the result's machine fields)
            error.payload = {"source": source, "stage": stage, "detail": str(error)}
        try:
            from rammp_feeding import record
            record.event("action_failed", action=action_id, stage=stage, source=source, error_code=code,
                         message=str(error)[:2000])
        except Exception:  # noqa: BLE001  (never in the way of the result)
            pass
        if ui.user_stopped:
            return
        held = self._holding()
        if in_meal and not held:
            log.info("  [%s] inside a meal with empty gripper: skipping error notice (meal_mode menu is next)", action_id)
            return
        near = self._near_user(arm, stage) if held else None
        self._notice_due(ctx, "failed")
        ui.error(ui_text.failure(code, str(error), held=held, near_user=near, stage=stage,
                                 error=cause if cause is not None else error, source=source)
                 if isinstance(error, EngineError)
                 else ui_text.unexpected(error, held=held, near_user=near, stage=stage))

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
            if ctx.write_world_state(gripper={"holding": instance_id}) is False:
                log.warning("  world state: write_world_state(holding=%s) was rejected", instance_id)
            self._said_holding = True

    def _write_put_down(self, ctx, put: dict) -> None:
        """rammp-drinking#6: a successful put_down_drink (standalone, or the put-down phase of drink) writes
        the gripper back to empty."""
        if put.get("put_down"):
            if ctx.write_world_state(gripper={"holding": None}) is False:
                log.warning("  world state: write_world_state(holding=None) was rejected")
            self._said_holding = False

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
            if ctx.write_world_state(gripper={"holding": instance_id if now else None}) is False:
                log.warning("  world state: write_world_state(holding=%s) was rejected", instance_id if now else None)
            else:
                log.info("  world state: the gripper %s", "holds %s" % instance_id if now else "is empty")
        except Cancelled:
            log.warning("  world state: gripper.holding sent as the action was cancelled; its answer not awaited")
        except Exception as e:  # noqa: BLE001  (the action's outcome is decided elsewhere)
            log.warning("  world state: gripper.holding not written (%s: %s)", type(e).__name__, e)

    def _mock(self, action_id, ctx) -> dict:
        """No hardware: exercises the real RunUI panels (progress + Stop + interactive choice loop for drink/give_sip)
        so the touchscreen UI can be tested end-to-end without the arm."""
        label = self._label(action_id)
        ui = RunUI(ctx, label, cancel=lambda: cancel_own_run(self), logger=log)
        high_pct = [0.0]

        def _fake_move(text: str, lo: float = 0.4, hi: float = 0.9):
            for pct in (lo, hi):
                ctx.checkpoint()
                p = max(high_pct[0], min(1.0, float(pct)))
                high_pct[0] = p
                ctx.progress(action_id, p, f"{text} (mock)", pausable=False)
                ui.moving(f"{text} (mock)", p, action_id)
                time.sleep(0.3)

        def do_work():
            if action_id == "pick_up_drink":
                _fake_move("Picking up the cup", 0.4, 0.9)
                self._mock_holding = True
                self._write_holding(ctx, {"holding": True})
                return {"holding": True}
            if action_id == "put_down_drink":
                _fake_move("Putting the cup down", 0.4, 0.9)
                self._mock_holding = False
                self._write_put_down(ctx, {"put_down": True})
                return {"put_down": True}
            if action_id == "give_sip":
                def mock_sip():
                    _fake_move("Bringing the drink over", 0.4, 0.7)
                    return 0

                def mock_put():
                    _fake_move("Putting the cup down", 0.85, 0.95)
                    self._mock_holding = False
                    self._write_put_down(ctx, {"put_down": True})
                    return {"put_down": True}
                return self._sips(ctx, ui, mock_sip, mock_put, high_pct=high_pct)
            # drink: full continuous mock flow
            _fake_move("Picking up the cup", 0.15, 0.35)
            self._mock_holding = True
            self._write_holding(ctx, {"holding": True})

            def mock_sip():
                _fake_move("Bringing the drink over", 0.50, 0.75)
                return 0

            def mock_put():
                _fake_move("Putting the cup down", 0.85, 0.95)
                self._mock_holding = False
                self._write_put_down(ctx, {"put_down": True})
                return {"put_down": True}
            return self._sips(ctx, ui, mock_sip, mock_put, first_immediate=True, finish_put_down=True,
                              high_pct=high_pct)

        result = ui.motion(f"{label} (mock).", do_work)
        ctx.progress(action_id, 1.0, "Done (mock)", pausable=False)
        ui.done(ui_text.done(action_id, result, choice=self._choice()["use"]), mock=True)
        return result

    # ------------------------------------------------------------------ the robot, per action
    def _grip(self, position: float, speed: float | None = None, force: float | None = None) -> float | None:
        """The fingers to position through the engine library (the action's token), and where they stopped."""
        from rammp_drinking import actions
        from rammp_feeding.arm import MoveError
        speed, force = config.grip_args(speed, force)
        if not self.arm.gripper(float(position), float(config.D().grasp.gripper_timeout_s), force=force, speed=speed):
            raise ui_text.at("gripper", MoveError)("the gripper: %s" % (self.arm.last_error or "refused"))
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
