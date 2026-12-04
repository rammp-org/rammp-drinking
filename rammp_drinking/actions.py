"""Drinking's actions, on rammp_feeding's guarded arm (rammp_feeding.arm.Arm, holding a Gripper or a Mug) and its
delivery. `grip(position, speed, force)` commands the gripper (0 open .. 1 closed) and returns where the fingers stopped
(None: not served); `step(name, fraction, message)` reports each stage.

  pick_up   the fingers closed; a planned path to drink_gaze; the handle and its opening found (handle.find, kept in the
            session); the arm shape in front of the handle nearest the arm's own, a planned path grasp.rise_m above it,
            straight down in front of it, into the opening and up under its top; the fingers opened slowly: stopped by
            the handle, the hold -- opened fully, it missed (out_of_handle, an error); straight up with the cup (with
            drinking.lift_check: its weight felt on the way up, else stopped there, an error); a
            planned path round the base the short way to drink_hold (every path carrying the cup is the planner's
            HOLD_LEVEL). The session (drink_state.json) keeps the handle, the joints where the cup was lifted and the
            paths run, for put_down
  give_sip  a planned path to drink_deliver round the base the short way, carrying the cup; rammp_feeding's
            presentation (a face, an open mouth, the mouth measured once as it opens, one straight move to
            delivery.stop_m short of it); the cup held there drinking.sip_s; back straight to drink_deliver and the
            swing retraced to drink_hold (Arm.retrace; a planned path where it cannot). 7: no open mouth (back).
            rammp_feeding's force switches apply through drinking.delivery (its approach, its back-off; the driver's
            sensitive contact thresholds round the sip; a compliant hold at the mouth: delivery.hold, not advised with
            a cup -- config/drinking.yaml)
  put_down  the lift's path retraced to where the cup was lifted; straight down to where it stood (drinking.set_down:
            stopped when the table takes the cup, a miss reported); the fingers closed (it lets go); out_of_handle; the
            pick's paths retraced, then home
  recover   after an action stopped mid-way: at the user, straight back to drink_deliver; the empty fingers at the
            session's handle, straight back out in front of it and up
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np

from rammp_drinking.config import D, captured, cfg, save_session, session
from rammp_drinking.handle import Handle, find, grasp_poses
from rammp_drinking.mug import Gripper, Mug, table_z
from rammp_feeding import force, record
from rammp_feeding.arm import Arm, MoveError
from rammp_feeding.geometry import axis, max_step

log = logging.getLogger("rammp")
Step = Callable[[str, float, str], None]
PICK_STEPS = ("gaze", "find", "above", "pre", "in", "top", "hold", "lift", "carry")
SIP_STEPS = ("swing", "look", "wait", "approach", "sip", "back")
PUT_STEPS = ("place", "lower", "release", "out", "home")


def _slice(steps: tuple[str, ...], start_at: str, stop_after: str) -> tuple[str, ...]:
    i = steps.index(start_at) if start_at else 0
    j = steps.index(stop_after) + 1 if stop_after else len(steps)
    if j <= i:
        raise ValueError("stop_after (%s) comes before start_at (%s)" % (stop_after, start_at))
    return steps[i:j]


def _no_step(name: str, fraction: float, message: str) -> None:
    log.info("  [%s] %s", name, message)


def _held(s: dict) -> tuple[Handle | None, float | None]:
    return (Handle.from_json(s["handle"]) if s.get("handle") else None), s.get("table_z")


def fingers(a) -> float | None:
    """Where the fingers stopped (0 open .. 1 closed; the library's gripper() returns once they stop), from the arm
    node's /gripper_state through the engine library's ArmInterface a; None when it serves none."""
    try:
        s = a.gripper_state()
        return float(s.position) if s is not None and s.present else None
    except Exception:  # noqa: BLE001
        return None


def out_of_handle(arm: Arm, h: Handle, down: bool = True) -> None:
    """The empty fingers out of the handle h: down to its bottom (down), straight back out in front of it, up
    grasp.rise_m (clear of the planner's margin round the table)."""
    G, P = D().grasp, grasp_poses(h)
    if down:
        arm.straight(*P["inside_bottom"], float(G.approach_mps), "down in the handle", inside=("cup",), torque_stop=False)
    arm.straight(*P["pre"], float(G.approach_mps), "back out of the handle", inside=("cup",), torque_stop=False)
    arm.straight(P["pre"][0] + np.array([0.0, 0.0, float(G.rise_m)]), P["pre"][1], float(G.lift_mps), "up from the cup",
                 inside=("cup",))


def pick_up(robot, arm: Arm, grip: Callable[[float], None], step: Step = _no_step, out: Path | None = None,
            start_at: str = "", stop_after: str = "") -> dict:
    G = D().grasp
    run = _slice(PICK_STEPS, start_at, stop_after)
    s = dict(session())
    if "gaze" in run and s.get("holding"):
        raise MoveError("the gripper already holds the cup -- put it down first")
    if not s.get("holding"):
        arm.hold(Gripper())
    if "gaze" in run:
        step("gaze", 0.05, "Looking for the cup")
        grip(float(G.gripper_closed))
        arm.travel(captured("drink_gaze"), "to drink_gaze", pose=True)   # (its pose: the planner picks the arm's shape)
        s["to_gaze"] = arm.last_run
        save_session(s)
    if "find" in run:
        step("find", 0.2, "Finding the cup's handle")
        h = find(robot, arm, out)
        tz = table_z(h)
        s.update(holding=False, handle=h.to_json(), table_z=tz)
        save_session(s)   # (recover: out of this handle after a stop; also enables step-by-step resume)
    else:
        h, tz = _held(s)
        if h is None:
            raise MoveError("no found handle in session -- run `rammp-drink pick --stop-after find` first")
    P = grasp_poses(h)
    if not s.get("holding"):
        arm.hold(Gripper(tz, h))
    if "above" in run:
        step("grasp", 0.35, "Moving above handle pre-grasp")
        above = (P["pre"][0] + np.array([0.0, 0.0, float(G.rise_m)]), P["pre"][1])
        sols = [q for q in (arm.ik(*above, sd) for sd in [arm.q(), *G.ik_seeds_deg]) if q is not None]
        roomy = [q for q in sols if arm.margin(q) >= float(G.min_limit_margin_deg)]
        q_pre = (min(roomy, key=lambda q: max_step(arm.q(), q)) if roomy
                 else max(sols, key=arm.margin, default=None))
        if q_pre is None or arm.margin(q_pre) < float(G.min_limit_margin_deg):
            raise MoveError("in front of the handle is out of the arm's reach%s -- the cup further in front of the arm"
                            % ("" if q_pre is None else " (a joint %.1f deg from its limit, at least %.0f)"
                               % (arm.margin(q_pre), float(G.min_limit_margin_deg))))
        arm.travel(q_pre, "above in front of the handle")
        s["to_pre"] = arm.last_run
        save_session(s)
    if "pre" in run:
        arm.straight(*P["pre"], float(G.lift_mps), "down in front of the handle", inside=("cup",))
    if "in" in run:
        arm.straight(*P["inside_bottom"], float(G.approach_mps), "into the handle", inside=("cup",), torque_stop=False)
    if "top" in run:
        arm.straight(*P["inside_top"], float(G.approach_mps), "up against the handle", inside=("cup",), torque_stop=False)
    if "hold" in run:
        at = grip(float(G.gripper_open), float(G.open_speed), float(G.open_force))   # open inside the handle: the hold
        if at is None:
            log.info("    the arm node serves no gripper position: the hold is not checked")
        elif at < float(G.gripper_open) + float(G.lock_margin):
            grip(float(G.gripper_closed))                    # nothing stopped them: not in the handle -- back out, empty
            out_of_handle(arm, h)
            raise MoveError("missed the handle: the fingers opened fully (%.2f) -- closed again and backed out" % at)
        else:
            log.info("    the fingers stopped at %.2f (open %.2f): the handle between them", at, float(G.gripper_open))
        s.update(holding=True, handle=h.to_json(), table_z=tz, t=time.time())
        save_session(s)                                      # (held from here: a later stop puts it down from here on)
    if "lift" in run:
        arm.hold(Mug(h, tz))
        L = D().get("lift_check", None)
        before = force.zero(robot, "the lift's check") if L is not None and bool(L.get("use", False)) else None
        arm.straight(*P["lifted"], float(G.lift_mps), "lift the cup", inside=("table",), carrying=True, torque_stop=False)
        s["lifted_joints"] = [float(v) for v in arm.q()]
        save_session(s)
        if before is not None:
            time.sleep(float(L.settle_s))
            rose = float(before[2] - force.zero(robot, "the lift's check")[2])   # (the cup's weight: the tool pulled down)
            if rose < float(L.min_n):
                raise MoveError("the cup did not rise with the fingers: %.1f N more down on the tool after the lift (at "
                                "least %.1f) -- the fingers stopped on something else? Still held as far as we know: "
                                "rammp-drink put-down" % (rose, float(L.min_n)))
            log.info("    the cup rose with the fingers: %.1f N more down on the tool", rose)
    if "carry" in run:
        arm.hold(Mug(h, tz))
        step("hold", 0.8, "Holding the cup")
        arm.travel(captured("drink_hold"), "to drink_hold", carrying=True, level=True, short_way=True)
        s["to_hold"] = arm.last_run
        save_session(s)
        record.event("picked_up", handle=h.to_json(), table_z=tz)
    return dict(holding=bool(s.get("holding")), step_end=run[-1], cup_xyz_m=[round(float(v), 3) for v in h.p])


def back(robot, arm: Arm, way=None) -> None:
    """From in front of drink_deliver (at the user) straight back to it, then to drink_hold: back along the way it came
    (way: the swing's timed path), else a planned path."""
    from rammp_feeding.deliver import back_off
    T0, _ = arm.tool()
    Te, Re = arm.tool(captured("drink_deliver"))
    if float((T0 - Te) @ axis(Re)) > float(cfg.motion.arrived_m):
        back_off(arm, Te, Re, float(cfg.delivery.retract.back_off_mps), "back to drink_deliver")
    if not arm.retrace(way, "back to drink_hold"):
        arm.travel(captured("drink_hold"), "to drink_hold", carrying=True, level=True, short_way=True)


def give_sip(robot, arm: Arm, face, step: Step = _no_step, out: Path | None = None, wait_open: bool | None = None,
             open_timeout_s: float | None = None, pre_approach_wait_s: float | None = None,
             start_at: str = "", stop_after: str = "") -> int:
    """0: the sip given; 7: the user did not open their mouth (the cup taken back).
    Steps (SIP_STEPS): swing -> look -> wait -> approach -> sip -> back.
    Drinking defaults to wait_open=True, pre_approach_wait_s=0.0, stop_m=0.10, sip_s=5.0."""
    from rammp_feeding.deliver import _load_mouth, approach, observe_mouth, wait_before_approach
    run = _slice(SIP_STEPS, start_at, stop_after)
    s = dict(session())
    if not s.get("holding"):
        raise MoveError("no cup in the gripper -- pick it up first")
    arm.hold(Mug(*_held(s)))
    dl = D().delivery
    use_wait_open = bool(dl.get("wait_open", True)) if wait_open is None else bool(wait_open)
    wait_s = float(dl.get("pre_approach_wait_s", 0.0)) if pre_approach_wait_s is None else float(pre_approach_wait_s)
    way = s.get("to_deliver")
    mouth = None

    if "swing" in run:
        step("swing", 0.1, "Bringing the drink over")
        arm.travel(captured("drink_deliver"), "to drink_deliver", carrying=True, level=True, short_way=True)
        way = arm.last_run
        s["to_deliver"] = way
        save_session(s)
    if "look" in run:
        step("look", 0.25, "Waiting for an open mouth" if use_wait_open else "Locating face & mouth")
        try:
            rc, mouth = observe_mouth(robot, arm, face, out, use_wait_open, open_timeout_s)
        except MoveError as e:
            if "back" in run:
                step("back", 0.85, "Taking the drink back")
                try:
                    back(robot, arm, way)
                except MoveError as e2:
                    raise MoveError("%s; then taking it back: %s" % (e, e2)) from e
            raise
        if rc == 7:
            log.info("    no open mouth -- not approaching; taking the drink back")
            if "back" in run:
                step("back", 0.85, "Taking the drink back")
                back(robot, arm, way)
            return 7
    if "wait" in run:
        step("wait", 0.4, "Waiting %.1f s before moving near mouth" % wait_s)
        wait_before_approach(robot, wait_s)
    if "approach" in run:
        step("approach", 0.5, "Moving drink near the mouth")
        if mouth is None:
            mouth = _load_mouth(out)
        if mouth is None:
            raise MoveError("no measured mouth yet -- run `rammp-drink sip --start-at look --stop-after look` first")
        try:
            approach(arm, mouth)
        except MoveError as e:
            if "back" in run:
                step("back", 0.85, "Taking the drink back")
                try:
                    back(robot, arm, way)
                except MoveError as e2:
                    raise MoveError("%s; then taking it back: %s" % (e, e2)) from e
            raise
    if "sip" in run:
        step("sip", 0.6, "Holding the drink for a sip")
        try:
            _sip(robot, arm)
        except MoveError as e:
            if "back" in run:
                step("back", 0.85, "Taking the drink back")
                try:
                    back(robot, arm, way)
                except MoveError as e2:
                    raise MoveError("%s; then taking it back: %s" % (e, e2)) from e
            raise
    if "back" in run:
        step("back", 0.85, "Taking the drink back")
        back(robot, arm, way)
        record.event("sip", seconds=float(D().sip_s), wait_s=wait_s)
    return 0


def _sip(robot, arm: Arm) -> None:
    """The cup held at the mouth drinking.sip_s (no sip detector: a fixed time), with rammp_feeding's force switches:
    the driver's sensitive contact thresholds round it (delivery.sensitive_contact), and with delivery.hold the arm
    compliant (pushed past its limit: position control where it is, MoveError -- the caller takes the cup back)."""
    hold = None
    try:
        with force.contact_profile(robot, "the sip"):
            if force.on("delivery.hold.use"):
                hold = force.Hold.start(arm, "hold at the mouth")
            t_end = time.time() + float(D().sip_s)
            while time.time() < t_end:                       # (a cancel ends it: the check every wait polls)
                robot.check()
                why = hold.check() if hold is not None else None
                if why:
                    hold.end()
                    raise MoveError("the sip STOPPED: %s -- the hold ended there" % why)
                time.sleep(0.05)
    finally:
        if hold is not None:
            hold.save()


def _set_down(arm: Arm, T, R, mps: float) -> float:
    """Straight down to where the cup stood (T, R). With drinking.set_down: stopped when the force back up the way
    down passes along_n (the table taking the cup) within landed_within_m of T -- landed, the metres short returned; a
    force across the way down, or the cup stopped higher, is a miss: stopped there, still held, MoveError."""
    label = "set the cup down"
    S = D().get("set_down", None)
    if S is None or not bool(S.get("use", False)):
        arm.straight(T, R, mps, label, inside=("table",), carrying=True, torque_stop=False)
        return 0.0
    g = force.ForceGuard(arm.robot, label, axis=np.asarray(T, float) - arm.tool()[0], along_n=float(S.along_n),
                         across_n=float(S.across_n)).start()
    try:
        arm.straight(T, R, mps, label, inside=("table",), carrying=True, torque_stop=False, check=g)
        return 0.0
    except MoveError as e:
        if g.hit is None:
            raise
        short = float((arm.tool()[0] - np.asarray(T, float)) @ -g.axis)
        if g.hit["kind"] == "along" and short <= float(S.landed_within_m):
            log.info("    the cup landed %.0f mm above where it stood (%.1f N up)", 1000 * short, g.hit["along_n"])
            return max(0.0, short)
        raise MoveError("%s STOPPED: %.1f N %s the way down, %.0f mm above where it stood -- something under or beside "
                        "the cup? still held, nothing pushed" % (
                            label, g.hit["along_n"] if g.hit["kind"] == "along" else g.hit["across_n"],
                            "back up" if g.hit["kind"] == "along" else "across", 1000 * short)) from e
    finally:
        g.save()


def put_down(robot, arm: Arm, grip: Callable[[float], None], step: Step = _no_step,
             start_at: str = "", stop_after: str = "") -> dict:
    G = D().grasp
    run = _slice(PUT_STEPS, start_at, stop_after)
    s = dict(session())
    if "place" in run and not s.get("holding"):
        raise MoveError("no cup in the gripper")
    h, tz = _held(s)
    if h is None:
        raise MoveError("where the cup was picked up is not known -- put it down by hand (rammp-drink gripper close)")
    P = grasp_poses(h)
    if s.get("holding"):
        arm.hold(Mug(h, tz))
    else:
        arm.hold(Gripper(tz, h))
    if "place" in run:
        step("place", 0.1, "Taking the cup back to where it stood")
        q_lift = s.get("lifted_joints") or arm.ik(*P["lifted"], arm.q())
        if q_lift is None:
            raise MoveError("over where the cup stood is out of the arm's reach")
        if not arm.retrace(s.get("to_hold"), "over where the cup stood"):
            arm.travel(q_lift, "over where the cup stood", carrying=True, level=True)
    if "lower" in run:
        short = _set_down(arm, *P["inside_top"], float(G.lift_mps))
        if short > 0.0:                                      # landed higher: the handle (and the table) is that much
            h = Handle(h.p + short * h.R[:, 0], h.R, h.points, h.score, h.size_m)   # higher (up the handle) -- the
            tz = float(tz) + short if tz is not None else tz                          # fingers come out of it there
            s.update(handle=h.to_json(), table_z=tz)
            save_session(s)
    if "release" in run:
        grip(float(G.gripper_closed))                        # the fingers close: it lets go
        s.update(holding=False, handle=h.to_json(), table_z=tz)
        save_session(s)
        arm.hold(Gripper(tz, h))
    if "out" in run:
        out_of_handle(arm, h)
    if "home" in run:
        step("home", 0.7, "Going home")
        if arm.retrace(s.get("to_pre"), "back to drink_gaze"):
            arm.retrace(s.get("to_gaze"), "back to where the pick started")
        arm.travel(captured("home"), "home")                 # (there already: a settle at most)
        save_session({})
        record.event("put_down", handle=h.to_json())
    return dict(put_down=("home" in run or "release" in run), step_end=run[-1])


def home(robot, arm: Arm) -> None:
    arm.travel(captured("home"), "home")


def recover(robot, arm: Arm) -> None:
    """Clear of the user and of the cup's handle before a planned move, after an action stopped mid-way (the planner
    refuses a start inside its world): at the user, back to drink_deliver; the empty fingers at the handle the session
    keeps (the cup still standing), straight back out in front of it and up."""
    s = session()
    if s.get("holding"):
        T0, _ = arm.tool()
        try:
            Te, Re = arm.tool(captured("drink_deliver"))
        except FileNotFoundError:
            return
        if float((T0 - Te) @ axis(Re)) > float(cfg.motion.arrived_m) and np.linalg.norm(T0 - Te) < 0.5:
            from rammp_feeding.deliver import back_off
            back_off(arm, Te, Re, float(cfg.delivery.retract.back_off_mps), "back to drink_deliver")
        return
    last, _ = _held(s)
    if last is not None:
        T0, _ = arm.tool()
        x = last.R.T @ (T0 - last.p)                     # the tool in the handle's frame
        if abs(x[1]) < 0.06 and -0.05 < x[0] < 0.30 and 0.0 < x[2] < 0.12:   # (in front of the handle, closer than pre)
            out_of_handle(arm, last, down=False)
