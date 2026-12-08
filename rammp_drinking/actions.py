"""Drinking's actions, on rammp_feeding's guarded arm (rammp_feeding.arm.Arm, holding a Gripper or a Mug) and its
delivery. `grip(position, speed, force)` commands the gripper (0 open .. 1 closed) and returns where the fingers stopped
(None: not served); `step(name, fraction, message)` reports each stage.

  pick_up   the fingers closed; a planned path to drink_gaze; the handle and its opening found (handle.find, kept in the
            session); the arm shape in front of the handle nearest the arm's own (grasp.arm_shape: roomy from the
            limits all the way in and up), a planned path grasp.rise_m above it, straight down in front of it
            (grasp.centre_check: lined up across the window by the wrist camera), into the opening (under
            grasp.insert_guard_n) and up under its top; the fingers opened slowly: stopped by the handle, the hold --
            opened fully, it missed unless the force on the tool shows the handle bearing on them (grasp.open_hold:
            then the lift's still weight check decides, lift_check on or off; not felt, let go and backed out, a
            miss), else out_of_handle, an error; grasp.seat: the stop outside the seated band, too deep,
            too shallow or on a flank, the same); straight up with the cup (with
            drinking.lift_check: its weight felt on the way up, else stopped there, an error); a
            planned path round the base the short way to drink_hold (every path carrying the cup is the planner's
            HOLD_LEVEL). The session (drink_state.json) keeps the handle, the joints where the cup was lifted and the
            paths run, for put_down. With drinking.touch_bar: up to the top bar by touch (the session's handle moved to
            it), and the lift's start by touch (the hang, kept)
  give_sip  a planned path to drink_deliver round the base the short way, carrying the cup; rammp_feeding's
            presentation (a face, an open mouth, the mouth measured once as it opens, one straight move to
            delivery.stop_m short of it); the cup held there drinking.sip_s; back straight to drink_deliver and the
            swing retraced to drink_hold (Arm.retrace; a planned path where it cannot). 7: no open mouth (back).
            rammp_feeding's force switches apply through drinking.delivery (its approach, its back-off; the driver's
            sensitive contact thresholds round the sip; a compliant hold at the mouth: delivery.hold, not advised with
            a cup -- config/drinking.yaml)
  put_down  the lift's path retraced to where the cup was lifted; straight down to where it stood (drinking.set_down:
            stopped when the table takes the cup, a miss reported; set_down.touch: a slow last segment by touch round
            where the hang puts the landing, the fingers then lowered off the bar; set_down.yaw_back_deg / offset_m:
            where it is set down turned and moved); the fingers closed (it lets go); out_of_handle; the pick's paths
            retraced, then home
  recover   after an action stopped mid-way: at the user, straight back to drink_deliver; the empty fingers at the
            session's handle, straight back out in front of it and up
"""

from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np

from rammp_drinking.ui_text import at as raised_by  # (a failure's source: the failure panel's Source line)
from rammp_drinking import vessel
from rammp_drinking.config import D, captured, cfg, save_session, session
from rammp_drinking.handle import Handle, grasp_poses
from rammp_drinking.mug import Gripper, Mug, cup_axis, table_z
from rammp_feeding import force, record
from rammp_feeding.arm import Arm, MoveError, PlanError
from rammp_feeding.geometry import axis, max_step

log = logging.getLogger("rammp")
Step = Callable[[str, float, str], None]
PICK_STEPS = ("gaze", "find", "above", "pre", "in", "top", "hold", "lift", "carry")
SIP_STEPS = ("swing", "look", "wait", "approach", "sip", "back")
PUT_STEPS = ("place", "lower", "release", "out", "home")


def find(robot, arm: Arm, out: Path | None = None) -> Handle:
    """The vessel's grip frame from the wrist camera where the arm is (vessel.find: the cup's handle, or the can)."""
    return vessel.find(robot, arm, out)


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


def finger_state(a):
    """/gripper_state as the engine library's ArmInterface a serves it (position, effort, current, present); None when
    it serves none."""
    try:
        s = a.gripper_state()
        return s if s is not None and s.present else None
    except Exception:  # noqa: BLE001
        return None


def out_of_handle(arm: Arm, h: Handle, down: bool = True, at_pre: Callable[[], None] | None = None) -> None:
    """The empty fingers out of the handle h: down to its bottom (down), straight back out in front of it (at_pre
    called there), up grasp.rise_m (clear of the planner's margin round the table)."""
    G, P = vessel.G(), grasp_poses(h)
    if down:
        arm.straight(*P["inside_bottom"], float(G.approach_mps), "down in the handle", inside=("cup",), torque_stop=False)
    from rammp_drinking.pick_checks import fast
    arm.straight(*P["pre"], fast(G, "approach_fast_mps") or float(G.approach_mps), "back out of the handle",
                 inside=("cup",), torque_stop=False)               # (the fingers closed: approach_fast_mps)
    if at_pre is not None:
        at_pre()
    arm.straight(P["pre"][0] + np.array([0.0, 0.0, float(G.rise_m)]), P["pre"][1], float(G.lift_mps), "up from the cup",
                 inside=("cup",))


GAZE_FALLBACK_SAID = "No tracked position for the cup you tapped: looking at the cup's usual place"
NOT_WHERE_TAPPED_SAID = "The cup was not found where it was tapped: looking at its usual place"
OWN_BOXES = ("fork_standing", "fork_stand")   # (our own boxes a start may lie in: rise_off_own)


def _own_hits(message: str) -> list[tuple[str, float]]:
    """The planner's start-state refusal naming our own boxes ("[start collides with drinking_fork_standing (56 mm)]",
    the update_scene prefix stripped as rammp_feeding's start_collision strips it): [(name, mm)]; [] when it names any
    other box (the chair, the user: never ours to step out of) or none."""
    from rammp_feeding.arm import start_collision
    U = cfg.planner.get("update_scene", None) or {}
    prefix = str(U.get("prefix", "") or "")
    hits = []
    for name, mm in start_collision(message):
        if prefix and name.startswith(prefix):
            name = name[len(prefix):]
        if name not in OWN_BOXES:
            return []
        hits.append((name, float(mm)))
    return hits


def rise_off_own(arm: Arm, e: Exception, cap_m: float = 0.15) -> bool:
    """A plan refused for its start inside drinking's own stand boxes (the fork standing in its holder, the holder):
    the empty gripper straight up by the deepest hit + 30 mm (at most cap_m), our checks on, and True (plan once more);
    any other refusal, False. 2026-12-08 03:09: a drink started with the arm 56 mm inside drinking_fork_standing (an
    e-stop and driver faults in the minute before; feeding leaves the gripper over the holder after a put-back) and
    every move from there was refused -- rammp_feeding's start_escape takes only the chair's and the user's layers."""
    hits = _own_hits(str(e))
    if not hits:
        return False
    mm = max(m for _, m in hits)
    rise = min(cap_m, (mm + 30.0) / 1000.0)
    T, R = arm.tool()
    log.info("    the start inside our own %s (%.0f mm): %.0f mm straight up, then planned again",
             ", ".join(n for n, _ in hits), mm, 1000 * rise)
    try:
        arm.straight(T + np.array([0.0, 0.0, rise]), R, float(vessel.G().lift_mps), "up, clear of the fork's stand",
                     inside=("stand", *OWN_BOXES))
    except MoveError as e2:
        if "not moving" not in str(e2):                  # (refused before it moved: the planner's refusal stands)
            raise
        log.info("    no straight way up from here (%s): the planner's refusal stands", e2)
        return False
    record.event("rise_off_own", risen_m=round(rise, 3), hits=hits, why=str(e)[:300])
    return True


def _travel(arm: Arm, goal, label: str, **kw) -> None:
    """arm.travel, once more after a start inside our own stand boxes is stepped out of (rise_off_own)."""
    try:
        arm.travel(goal, label, **kw)
    except PlanError as e:
        if not rise_off_own(arm, e):
            raise
        arm.travel(goal, label, **kw)


def _captured_fallback() -> bool:
    """drinking.gaze_from_selection.captured_fallback (off): the captured drink_gaze after a tapped cup the tracker
    placed (no view of it, the planner's refusal, no handle from every look round it). Off: never -- the arm does not
    leave the tapped cup for a fixed pose (the owner, 2026-12-08: "it looks where I tap for a second then runs way to
    the left ... to where I remember a hardcoded pose going"); drink_gaze only with no tracked position at all, said
    on the screen before the arm moves."""
    return bool(cfg.get("drinking.gaze_from_selection.captured_fallback", False))


def _to_gaze(robot, arm: Arm, step: Step | None = None) -> dict:
    """The arm to the look at the cup: computed from the tapped cup where drinking.gaze_from_selection is on and the
    tracker places it (gaze.plan). The captured drink_gaze only where there is no tracked position at all (or the switch
    off), said on the screen BEFORE the arm moves; for a cup the tracker placed, no view of it or the planner's refusal
    is an error here (drink_gaze only with gaze_from_selection.captured_fallback). A tracked object that cannot be the
    cup (too short, the fork's holder) or a cup out of the arm's reach for a pick: refused before anything moves.
    -> the session's record of which (source, and the tapped cup's instance and x/y when computed)."""
    from rammp_drinking import gaze
    tracker = False
    if gaze.on():
        if step is not None:                             # (said before the reach check: it may take a few seconds)
            step("gaze", 0.04, "Checking the arm can reach the %s" % vessel.word())
        g = gaze.plan(robot, arm)
        if "not_cup" in g:
            raise raised_by("orchestrator", MoveError)("REFUSED, nothing moved: %s" % g["not_cup"])
        if "refuse" in g:
            raise raised_by("engine_check", MoveError)("REFUSED, nothing moved: %s" % g["refuse"])
        if "q" in g:
            try:
                _travel(arm, g["q"], "to look at the tapped cup", pose=True)
                return dict(source="selection", instance_id=g["cup"]["instance_id"], cup_xy=g["cup"]["xy"],
                            aim=g["aim"], tracked=g["cup"].get("source", "tap"))
            except PlanError as e:                       # (refused before anything moved; a stop mid-way is raised)
                if not _captured_fallback():
                    raise
                log.info("  the look at the tapped cup refused (%s): the captured drink_gaze instead "
                         "(gaze_from_selection.captured_fallback)", e)
                record.event("gaze_source", source="captured", why="the planner: %s" % e)
                why = "the planner: %s" % e
        else:
            why = g["none"]
            tracker = "cup" not in g and not why.startswith(("no selection kept", "no object tapped"))
            #                                              (no place from the tracker for a tap: not the IK)
            if "cup" in g and not _captured_fallback():  # (placed by the tracker, no view of it the arm reaches)
                raise raised_by("engine_check", MoveError)(
                    "REFUSED, nothing moved: no view of the tapped cup the arm can reach (%s) -- the cup may be out "
                    "of the arm's reach for a pick; %s" % (why, gaze._move_words(
                        g["cup"]["xy"], gaze.captured_aim(arm)[:2], None)))
    else:
        why = "drinking.gaze_from_selection.use false"
        tapped = gaze.tapped()
        log.info("  the look at the cup: the captured drink_gaze -- %s%s", why,
                 "" if not tapped else " (the tapped %s not looked up)" % tapped)
        record.event("gaze_source", source="captured", why=why, tapped=tapped)
    if step is not None:
        step("gaze", 0.06, GAZE_FALLBACK_SAID)
    _travel(arm, captured("drink_gaze"), "to drink_gaze", pose=True)   # (its pose: the planner picks the arm's shape)
    return dict(source="captured", why=why, **({"tracker_none": True} if tracker else {}))


def _look_dir(out: Path | None, n: int, name: str) -> Path | None:
    """Each look's frames, depth and SAM3 masks in their own folder of the pick's record (a retry's too)."""
    if out is None:
        return None
    d = Path(out) / ("%s_look%d_%s" % (time.strftime("%H%M%S"), n, name))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_handle(robot, arm: Arm, s: dict, step: Step, out: Path | None) -> Handle:
    """The handle from the look the arm is at; from a computed look and not found: more looks round the tracked cup
    (gaze.retry_looks: re-centred on the cup's body, higher, either side; each a planned move, said on the screen).
    None of them: an error naming how many views, the arm left by the cup (drinking.gaze_from_selection.
    captured_fallback: the captured drink_gaze then, said as the cup not found where it was tapped). Every look's
    frames recorded (out). From drink_gaze with no tracked place for a tapped cup: the error names the tracker."""
    from rammp_drinking import gaze
    g = s.get("gaze") or {}
    misses = []
    try:
        return find(robot, arm, _look_dir(out, 1, "computed" if g.get("source") == "selection" else "drink_gaze"))
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "Cancelled" or g.get("source") != "selection":
            if g.get("tracker_none") and type(e).__name__ != "Cancelled":
                raise raised_by("orchestrator", RuntimeError)(
                    "no handle at the cup's usual place, and the tracker gave no place for the tapped cup (%s): %s"
                    % (g["why"], e)) from e
            raise
        misses.append("the computed look: %s" % e)
        log.info("  no handle from the look at the tapped cup (%s): looking again round the tracked cup", e)
        record.event("gaze_retry", look="computed", why=str(e))
    t_end = time.time() + float(gaze._retry()["max_s"])
    n = 1
    for look in gaze.retry_looks(robot, arm, g, t_end):
        step("find", 0.2, look["said"])
        try:
            _travel(arm, look["q"], look["label"], pose=True)
        except PlanError as e:                           # (refused before anything moved)
            misses.append("%s: the planner refused (%s)" % (look["name"], e))
            log.info("    the look %s refused by the planner (%s)", look["name"], e)
            continue
        n += 1
        try:
            h = find(robot, arm, _look_dir(out, n, look["name"]))
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "Cancelled":
                raise
            misses.append("%s: %s" % (look["name"], e))
            log.info("    no handle from the look %s (%s)", look["name"], e)
            record.event("gaze_retry", look=look["name"], why=str(e), aim=look["aim"])
            continue
        s["gaze"] = dict(g, look=look["name"], looks=n, aim=look["aim"])
        s["to_gaze"] = arm.last_run
        save_session(s)
        log.info("  the handle found from the look %s (view %d)", look["name"], n)
        record.event("gaze_retry", look=look["name"], found=True, aim=look["aim"])
        return h
    where = "(%s at (%.3f, %.3f))" % (g.get("instance_id"), *(g.get("cup_xy") or (float("nan"), float("nan"))))
    if not _captured_fallback():
        record.event("gaze_source", source="none", why="no handle from %d view(s) round the tapped cup: %s"
                     % (n, "; ".join(misses)))
        raise raised_by("camera", RuntimeError)(
            "no handle seen from %d views round the tapped cup %s; the arm stays by the cup "
            "(drinking.gaze_from_selection.captured_fallback off): %s" % (n, where, "; ".join(misses)))
    log.info("  no handle from %d view(s) round the tapped cup: the captured drink_gaze instead "
             "(gaze_from_selection.captured_fallback)", n)
    record.event("gaze_source", source="captured", why="no handle from %d view(s) round the tapped cup: %s"
                 % (n, "; ".join(misses)))
    step("find", 0.2, NOT_WHERE_TAPPED_SAID)
    _travel(arm, captured("drink_gaze"), "to drink_gaze", pose=True)
    s["gaze"] = dict(g, source="captured", fell_back="no handle from %d view(s) round the tapped cup: %s" % (
        n, "; ".join(misses)), looks=n)
    s["to_gaze"] = arm.last_run
    save_session(s)
    try:
        return find(robot, arm, _look_dir(out, n + 1, "drink_gaze"))
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "Cancelled":
            raise
        raise raised_by("camera", RuntimeError)(
            "no handle seen from %d views round the tapped cup %s nor from its usual place: %s; drink_gaze: %s"
            % (n, where, "; ".join(misses), e)) from e


def pick_up(robot, arm: Arm, grip: Callable[[float], None], step: Step = _no_step, out: Path | None = None,
            start_at: str = "", stop_after: str = "", on_handle: Callable | None = None) -> dict:
    G = vessel.G()
    can = vessel.is_can()                                    # (the can: the open fingers close round it -- can.py)
    run = _slice(PICK_STEPS, start_at, stop_after)
    s = dict(session())
    if "gaze" in run and s.get("holding"):
        raise raised_by("held_record", MoveError)("the gripper already holds the cup -- put it down first")
    if not s.get("holding"):
        arm.hold(Gripper())
    if "gaze" in run:
        step("gaze", 0.05, "Looking for the cup")
        grip(float(G.gripper_closed))
        s["gaze"] = _to_gaze(robot, arm, step)
        s["to_gaze"] = arm.last_run
        save_session(s)
    if "find" in run:
        step("find", 0.2, "Finding the can" if can else "Finding the cup's handle")
        h = _find_handle(robot, arm, s, step, out)
        from rammp_drinking import gaze
        gaze.found(h, s.get("gaze") or {})
        if on_handle is not None:
            on_handle(h)
        tz = table_z(h)
        s.update(holding=False, handle=h.to_json(), table_z=tz)
        save_session(s)   # (recover: out of this handle after a stop; also enables step-by-step resume)
    else:
        h, tz = _held(s)
        if h is None:
            raise MoveError("no found handle in session -- run `rammp-drink pick --stop-after find` first")
        if on_handle is not None:
            on_handle(h)
    P = grasp_poses(h)
    if "lift" in run and not s.get("holding") and ("in" in run or "find" in run):
        lift_clear(arm, h, tz)                               # (the lift checked here, before the fingers go in)
    if not s.get("holding"):
        arm.hold(Gripper(tz, h))
    if "above" in run:
        step("grasp", 0.30, "Moving in front of the handle")
        if _grasp_on("arm_shape"):
            q_pre = _arm_shape(arm, P, h)
        else:
            above = (P["pre"][0] + np.array([0.0, 0.0, float(G.rise_m)]), P["pre"][1])
            sols = [q for q in (arm.ik(*above, sd) for sd in [arm.q(), *G.ik_seeds_deg]) if q is not None]
            roomy = [q for q in sols if arm.margin(q) >= float(G.min_limit_margin_deg)]
            q_pre = (min(roomy, key=lambda q: max_step(arm.q(), q)) if roomy
                     else max(sols, key=arm.margin, default=None))
            if q_pre is None or arm.margin(q_pre) < float(G.min_limit_margin_deg):
                raise raised_by("engine_check", MoveError)("in front of the handle is out of the arm's reach%s -- %s" % (
                    "" if q_pre is None else " (a joint %.1f deg from its limit, at least %.0f)"
                    % (arm.margin(q_pre), float(G.min_limit_margin_deg)), turn_or_move(h)))
        try:
            arm.travel(q_pre, "above in front of the handle")
        except PlanError as e:                               # (the look's pose over a cup the planner now has in its
            if not rise_off_cup(arm, e):                     # world, a tall one close under it: up, then once more)
                raise
            arm.travel(q_pre, "above in front of the handle")
        s["to_pre"] = arm.last_run
        save_session(s)
    if "pre" in run:
        step("grasp", 0.42, "Lining up with the handle")
        arm.straight(*P["pre"], float(G.lift_mps), "down in front of the handle", inside=("cup",))
        if can and _can_centre_on() or not can and _grasp_on("centre_check"):
            h2 = _can().centre(robot, arm, h, s, out, step=step) if can else _centre(robot, arm, h, s, out)
            if h2 is not h:
                h, P = h2, grasp_poses(h2)
                if on_handle is not None:
                    on_handle(h)
                s.update(handle=h.to_json())
                save_session(s)
        if _on("release_check"):                             # the empty fingers' force here: the put-down's reference
            s["empty_pre_f"] = [float(v) for v in force.zero(robot, "the empty fingers in front of the handle")[:3]]
            save_session(s)
    if "in" in run:
        step("grasp", 0.52, "Reaching round the can" if can else "Reaching into the handle")
        if can:                                              # (the fingers open only here: closed for every planned move)
            g = vessel.C().grip
            grip(float(g.open), float(g.speed), float(g.force))
        _insert(robot, arm, h, P, grip=grip if can else None)
    if "top" in run and not can:                             # (the can: inside_top is inside_bottom)
        if _on("touch_bar"):
            h = _touch_bar(arm, h, s)
            tz = table_z(h)
            P = grasp_poses(h)
            s.update(handle=h.to_json(), table_z=tz)
            save_session(s)
        else:
            arm.straight(*P["inside_top"], float(G.approach_mps), "up against the handle", inside=("cup",),
                         torque_stop=False)
    if "hold" in run and can:
        step("grasp", 0.62, "Gripping the can")
        at, at_limit = _can().squeeze(robot, arm, h, grip)
        s.update(holding=True, handle=h.to_json(), table_z=tz, t=time.time(), held_at=at, held_open=False,
                 held_at_limit=bool(at_limit))           # (held_at: where the fingers stopped -- held_check's reference)
        save_session(s)                                      # (held from here: a later stop puts it down from here on)
    if "hold" in run and not can:
        step("grasp", 0.62, "Gripping the handle")
        felt = _on("touch_bar") or _on("lift_check") or _grasp_on("seat")
        h0, tries, depths, jiggles, last, shift = h, 0, 1, 0, None, 0.0
        RT = None
        while True:
            at, push, before, opened = _open_in_handle(robot, arm, h, grip, felt)
            if opened or not _grasp_on("seat"):              # (opened fully on the handle: the lift's check decides)
                break
            tries += 1
            kind = _seat(arm, h, grip, at, push, tries)
            if kind is None:
                break
            from rammp_drinking import pick_checks
            RT = pick_checks.setting(G, "seat")["retry"]
            if RT["use"] and kind in pick_checks.DEPTH_KINDS and jiggles < int(RT["jiggle_tries"]):
                jiggles += 1                                 # (on the frame: closed and opened again in place -- the
                step("grasp", 0.66, "Adjusting grip on the handle")
                log.info("    closed and opened again in place (%d of %d)", jiggles, int(RT["jiggle_tries"]))
                grip(float(G.gripper_closed))                # flanks draw the cup onto the fingers)
                continue
            d = _reseat_step(kind, last, depths, shift)
            if d is None:
                _seat_fail(arm, h, grip, kind, at, push, tries)
            step("grasp", 0.66, "Adjusting grip on the handle")
            grip(float(G.gripper_closed))
            h = _reseat(robot, arm, h, d)
            shift, last, depths, jiggles = shift + d, kind, depths + 1, 0
            tz = table_z(h)
            P = grasp_poses(h)
            if on_handle is not None:
                on_handle(h)
        if h is not h0:
            s["found_handle"] = s.get("found_handle") or h0.to_json()
            s["seat_shift_m"] = shift
            log.info("    seated %.0f mm %s than the configured depth (%d openings): the session's handle moved with it, "
                     "for the lift and the put-down", 1000 * abs(shift), "deeper" if shift > 0 else "shallower", tries)
        s.update(holding=True, handle=h.to_json(), table_z=tz, t=time.time(), held_at=at,   # (held_at: the hold value
                 held_open=bool(opened))                     # drinking.grasp.held_check compares with; held_open: the
                                                             # fingers fully open on the handle, grasp.open_hold)
        if push is not None:
            s["push_n"] = push
        if before is not None:                               # (the closed fingers' reading, nothing on them: the still
            s["closed_f"] = [float(v) for v in before[:3]]   # lift_check's reference)
        save_session(s)                                      # (held from here: a later stop puts it down from here on)
    if "lift" in run:
        step("grasp", 0.74, "Lifting the cup")
        arm.hold(Mug(h, tz, kin=arm.kin))
        if s.get("held_open"):                               # (opened fully on the handle: its weight must be felt,
            _lift_open_hold(robot, arm, h, tz, grip, s, P)   # lift_check on or off)
        elif _on("lift_check") and not _on("touch_bar") and bool(D().lift_check.get("still", True)):
            _lift_still(robot, arm, P["lifted"][0] - arm.tool()[0], s)
        elif _on("touch_bar") or _on("lift_check"):
            s["hang_m"] = _hang(arm, P["lifted"][0] - arm.tool()[0])
            save_session(s)
        try:
            arm.straight(*P["lifted"], float(G.lift_mps), "lift the cup", inside=("table",), carrying=True,
                         torque_stop=False)
        except MoveError as e:
            if "not moving" not in str(e):                   # (refused before it moved: the cup still stands)
                raise
            let_go_in_place(arm, h, tz, grip, s, e)
        s["lifted_joints"] = [float(v) for v in arm.q()]
        save_session(s)
        check_held(getattr(grip, "position", None), "at the end of the lift", s)
        if can and s.get("held_at_limit"):                   # (at the target the position cannot show a slip)
            _can().limit_recheck(robot, arm, h, "at the end of the lift")
    if "carry" in run:
        arm.hold(Mug(h, tz, kin=arm.kin))
        step("hold", 0.85, "Bringing the cup to ready position")
        if "lift" not in run:                                # (resumed at the carry: the lift's check here)
            check_held(getattr(grip, "position", None), "before the carry", s)
        carry(arm, captured("drink_hold"), "to drink_hold", short_way=True)
        s["to_hold"] = arm.last_run
        save_session(s)
        record.event("picked_up", handle=h.to_json(), table_z=tz)
    return dict(holding=bool(s.get("holding")), step_end=run[-1], cup_xyz_m=[round(float(v), 3) for v in h.p])


def _away_from_stand(h: Handle, short_m: float) -> str:
    """Which way, and about how far, to move the cup off the fork's holder: from the holder's opening to the cup's axis,
    in the words a person at the table uses (the arm's frame: +x away from the chair, +y to the arm's left)."""
    from rammp_feeding import fork
    try:
        st = fork.state()
        c = np.asarray((st.get("hole") or st.get("stand"))["centre"], float)
    except (OSError, ValueError, KeyError, TypeError):
        return "Move the cup further from the fork's holder."
    a = cup_axis(h)[0]
    d = np.asarray(a[:2] - c[:2], float)
    n = float(np.linalg.norm(d)) or 1.0
    d = d / n
    words = [w for w, v in (("away from the chair" if d[0] > 0 else "toward the chair", abs(d[0])),
                            ("to the left" if d[1] > 0 else "to the right", abs(d[1]))) if v >= 0.38]
    cm = max(2, int(math.ceil(100 * short_m)) + 2)
    return "Move the cup about %d cm %s, away from the fork's holder (now %.0f cm from it)." % (
        cm, " and ".join(words), 100 * n)


def up_to_lifted(arm: Arm, P: dict) -> bool:
    """The put-down's start under the lift's top, right over where the cup stood (a pick or a sip's put-down stopped
    mid-lift or mid-set-down: the cup or the gripper beside the table): straight up to the lift's top first, the cup
    carried, as the lift goes (inside the table's box, guarded), so the planned way over the stand starts clear of the
    table. Within drinking.put_down_up_first_m (0.03) across of it, below it; else nothing (False). The 2026-12-07
    Stop campaign: from there every plan "over where the cup stood" was refused, "start collides with table (7 mm)"
    to "(41 mm)", the cup left held."""
    T, _ = arm.tool()
    Tl, Rl = P["lifted"]
    near = float(D().get("put_down_up_first_m", 0.03) or 0.0)
    if math.hypot(*(np.asarray(T[:2]) - np.asarray(Tl[:2]))) > near or T[2] >= Tl[2] - float(cfg.motion.arrived_m):
        return False
    log.info("    the cup %.0f mm under the lift's top, over where it stood: straight up first", 1000 * (Tl[2] - T[2]))
    record.event("put_down_up_first", below_m=round(float(Tl[2] - T[2]), 4))
    arm.straight(Tl, Rl, float(vessel.G().lift_mps), "up to over where the cup stood", inside=("table",), carrying=True,
                 torque_stop=False)
    return True


def by_hold(arm: Arm, s: dict, q_lift, why: Exception) -> bool:
    """The put-down's way over where the cup stood refused from here (PlanError, nothing moved): to drink_hold first,
    as a sip goes back, then back the way the pick came (the session's to_hold), else planned from there. False
    (nothing moved): no way the pick came is kept. The 2026-12-07 Stop campaign: stopped mid "back to
    drink_deliver", the straight plan over where the cup stood took the cup 18-49 mm into the fork's stand and was
    refused, the cup left held."""
    if not s.get("to_hold"):
        return False
    log.info("    over where the cup stood refused from here (%s): by drink_hold, the way the pick came", why)
    record.event("put_down_by_hold", why=str(why)[:300])
    carry(arm, captured("drink_hold"), "to drink_hold", short_way=True)
    if not arm.retrace(s.get("to_hold"), "over where the cup stood"):
        carry(arm, q_lift, "over where the cup stood")
    return True


def lift_clear(arm: Arm, h: Handle, tz: float) -> None:
    """The lift (inside_top to lifted, the cup carried) checked as arm.straight will check it -- our carried-cup
    check against the world, the fork's stand included -- from the found handle, before the fingers go in: refused
    here (MoveError, nothing near the cup moved) with which way to move the cup, not after the cup is held
    (2026-12-07 campaign layout d0010: the cup 18 cm from the holder, the lift refused in the handle, the cup left
    "held" with no planned way out)."""
    P = grasp_poses(h)
    q_top = arm.ik(*P["inside_top"], arm.q())
    if q_top is None:
        return                                               # (the reach is judged at the way in, as before)
    was = arm.held
    arm.hold(Mug(h, tz, kin=arm.kin))
    try:
        path, err, _ = arm.line(q_top, *P["lifted"], 0.005)
        if path is None or len(path) < 2:
            return
        arm.check_world(path, "lift the cup", inside=("table",), carrying=True)
    except MoveError as e:
        m = re.search(r"within (-?[0-9.]+) mm of ([a-z_]+) \(at least (-?[0-9.]+)", str(e))
        short = (float(m.group(3)) - float(m.group(1))) / 1000.0 if m else 0.03
        what = m.group(2) if m else ""
        tell = _away_from_stand(h, short) if what.startswith("fork_") else "Move the cup further from %s." % (
            what or "what it stands beside")
        record.event("lift_precheck", outcome="refused", why=str(e)[:300], tell=tell)
        raise raised_by("engine_check", MoveError)("the cup cannot be lifted where it stands (%s) -- nothing near the cup moved. %s" % (e, tell))
    finally:
        arm.hold(was)


def let_go_in_place(arm: Arm, h: Handle, tz: float, grip, s: dict, e: Exception) -> None:
    """A lift refused before it moved: the cup still stands where it was, so it is let go there -- the fingers closed
    back to gripper_closed, the session no longer holding it, the empty fingers backed out of the handle and up (the
    put-down's way out) -- and the refusal raised with which way to move the cup. Never leaves "held" set with the
    cup on the table and no planned way out (2026-12-07 campaign layout d0010)."""
    G = vessel.G()
    log.warning("    the lift was refused before it moved (%s): letting go of the cup where it stands", e)
    grip(vessel.release_position())                          # (the mug's handle: closed; the can: open)
    s.update(holding=False, t=time.time())
    s.pop("lifted_joints", None)
    save_session(s)
    record.event("lift_refused_let_go", why=str(e)[:300])
    arm.hold(Gripper(tz, h))
    out_of_handle(arm, h, down=not vessel.is_can())
    if vessel.is_can():
        grip(float(G.gripper_closed))                        # (closed again for the planned moves)
    raise raised_by("engine_check", MoveError)("%s -- the cup let go where it stands and the fingers backed out of its handle. %s"
                    % (e, _away_from_stand(h, 0.03)))


def carry(arm: Arm, goal, label: str, **kw) -> list:
    """arm.travel carrying the cup, level. With drinking.stand.grow_carried (default off) the planner's world has the
    fork's stand grown by the cup's reach (Mug.push_world); off, the stand as it stands, our own check of the carried
    cup (Mug.boxes) on every path either way. When grown, a plan refused there steps down through:
      1. full growth, start & goal arm link spheres cleared (handles Snorlax 2026-12-07 15:34 wrist-in-grown-column
         IK_FAIL while keeping full cup clearance everywhere else),
      2. half growth (x0.5), start & goal arm cleared,
      3. ungrown stand (0.0) -- our own Mug.boxes check still runs on every path."""
    H = arm.held
    try:
        return arm.travel(goal, label, carrying=True, level=True, **kw)
    except PlanError as e:
        if not isinstance(H, Mug) or not H.grow or not bool((D().get("stand", None) or {}).get("use", True)):
            raise
        last_err = e
        try:
            for scale, clear_arm in ((1.0, True), (0.5, True), (0.0, False)):
                if scale > 0.0:
                    log.info("    %-28s planned again with stand growth x%.1f%s (refused before: %s)",
                             label, scale, " (start/goal arm cleared)" if clear_arm else "", last_err)
                    record.event("carry_scaled", label=label, scale=scale, clear_arm=clear_arm,
                                 why=str(last_err)[:300])
                    H.grow = True
                    H.grow_scale = scale
                    H.clear_arm = clear_arm
                else:
                    log.info("    %-28s planned again, the fork's stand not grown by the cup's reach (refused with it: %s)",
                             label, last_err)
                    record.event("carry_ungrown", label=label, why=str(last_err)[:300])
                    H.grow = False
                    H.grow_scale = 0.0
                    H.clear_arm = False
                try:
                    return arm.travel(goal, label, carrying=True, level=True, **kw)
                except PlanError as e2:
                    last_err = e2
            raise last_err
        finally:
            H.grow = True
            H.grow_scale = 1.0
            H.clear_arm = False


def at_user(arm: Arm, q=None) -> bool:
    """Whether the tool sits near or in front of drink_deliver (on the user's side of a sip delivery).
    Accepts an optional joints vector q so callers after Stop/Cancel can query without triggering check()."""
    try:
        Te, Re = arm.tool(captured("drink_deliver"))
    except FileNotFoundError:
        return False
    T0, _ = arm.tool(q) if q is not None else arm.tool()
    return float(np.linalg.norm(T0 - Te)) < 0.50 and float((T0 - Te) @ axis(Re)) > -0.10


def back(robot, arm: Arm, way=None, say: Callable[[str], None] | None = None) -> None:
    """From in front of drink_deliver (at the user) straight back to it, then to drink_hold: back along the way it came
    (way: the swing's timed path), else a planned path."""
    from rammp_feeding.deliver import back_off
    T0, _ = arm.tool()
    Te, Re = arm.tool(captured("drink_deliver"))
    if float((T0 - Te) @ axis(Re)) > float(cfg.motion.arrived_m):
        back_off(arm, Te, Re, float(cfg.delivery.retract.back_off_mps), "back to drink_deliver", say=say)
    if not arm.retrace(way, "back to drink_hold"):
        carry(arm, captured("drink_hold"), "to drink_hold", short_way=True)


def swing_to_deliver(arm: Arm) -> list:
    """The swing from drink_hold to drink_deliver (carry), every joint path it sends to the arm kept as it is sent
    (arm.swing_ran: [(points, tilt_cap)], in order) while the swing is under way: a Cancel sip mid-swing goes back along
    the part already run (back_along_swing), with no mouth and no new plan. Ended at drink_deliver: arm.swing_ran is
    None (the way back is the whole swing, session to_deliver)."""
    ran: list = []
    arm.swing_ran = ran
    own = vars(arm).get("run")
    run = arm.run

    def recorded(path, label, *a, **kw):
        ran.append(([[float(v) for v in p] for p in path], kw.get("tilt_cap")))
        return run(path, label, *a, **kw)
    arm.run = recorded
    try:
        out = carry(arm, captured("drink_deliver"), "to drink_deliver", short_way=True)
    finally:
        if own is None:
            del arm.run
        else:
            arm.run = own
    arm.swing_ran = None
    return out


def back_along_swing(arm: Arm, label: str = "back to drink_hold") -> bool | None:
    """After a Cancel sip mid-swing (arm.swing_ran, swing_to_deliver's record): back to where the swing began
    (drink_hold) along the part of it already run, reversed -- every joint back the way it turned, no mouth and no plan
    needed -- timed again from rest as a carried path is (arm.time_path, carrying=True), and run by arm.retrace: the
    whole way checked first against the carried cup, our boxes (the user's when set) and the floor, then run under the
    free-space torque guard and the cup's tilt limit, as the normal take-back's retrace is. The record is used once.
    None: no swing cut short in this sip (none began, or it ended at drink_deliver). True: back at drink_hold, or nothing
    had moved yet. False: nothing moved -- the arm too far from the path run, or the check refused the way back."""
    ran = getattr(arm, "swing_ran", None)
    if ran is None:
        return None
    arm.swing_ran = None
    path: list = []
    if ran:
        q = arm.q()
        last, tilt_cap = ran[-1]
        k = min(range(len(last)), key=lambda i: max_step(q, last[i])) if last else -1
        for p in [p for r, _ in ran[:-1] for p in r] + last[:k + 1]:
            if not path or max_step(path[-1], p) > 1e-6:
                path.append(p)
    if len(path) < 2:
        log.info("    %-28s nothing of the swing ran: the cup still at drink_hold", label)
        record.event("cancel_sip_back", how="nothing_moved")
        return True
    rev = path[::-1]
    pts, durs = arm.time_path(rev, None, rev, label, carrying=True)
    way = ([[float(v) for v in p] for p in pts][::-1], [float(d) for d in durs][::-1], tilt_cap, True)
    ok = bool(arm.retrace(way, label))
    record.event("cancel_sip_back", how="swing_retraced" if ok else "refused", points=len(path))
    return ok


def give_sip(robot, arm: Arm, face, step: Step = _no_step, out: Path | None = None, wait_open: bool | None = None,
             open_timeout_s: float | None = None, pre_approach_wait_s: float | None = None,
             start_at: str = "", stop_after: str = "", fingers: Callable[[], float | None] | None = None,
             pressed: Callable[[], str | None] | None = None) -> int:
    """0: the sip given; 7: the user did not open their mouth; 8: user tapped Not now at mouth (the cup taken back).
    Steps (SIP_STEPS): swing -> look -> wait -> approach -> sip -> back.
    Drinking defaults to wait_open=True, pre_approach_wait_s=0.0, stop_m=0.10, sip_s=5.0.
    fingers: the gripper's position reader, for drinking.grasp.held_check before the swing and before the approach
    (None: not checked, logged).
    pressed: polled during the sip hold at the mouth -> "done" / "not_now" / None."""
    from rammp_feeding import scene
    try:
        return _give_sip(robot, arm, face, step, out, wait_open, open_timeout_s, pre_approach_wait_s, start_at,
                         stop_after, fingers, pressed)
    finally:
        scene.measured_mouth(None)                           # (the user's boxes: for this trip to and from the user only)


def _give_sip(robot, arm, face, step, out, wait_open, open_timeout_s, pre_approach_wait_s, start_at, stop_after,
              fingers, pressed=None) -> int:
    from rammp_drinking import mouth_check
    from rammp_feeding.deliver import _load_mouth, approach, wait_before_approach
    run = _slice(SIP_STEPS, start_at, stop_after)
    s = dict(session())
    if not s.get("holding"):
        raise raised_by("held_record", MoveError)("no cup in the gripper -- pick it up first")
    arm.hold(Mug(*_held(s), kin=arm.kin))
    dl = D().delivery
    use_wait_open = bool(dl.get("wait_open", True)) if wait_open is None else bool(wait_open)
    wait_s = float(dl.get("pre_approach_wait_s", 0.0)) if pre_approach_wait_s is None else float(pre_approach_wait_s)
    way = s.get("to_deliver")
    mouth = None
    arm.swing_ran = None                                 # (no swing of this sip yet: back_along_swing has nothing)
    say_back = lambda text: step("back", 0.85, text)

    if "swing" in run:
        step("swing", 0.1, "Bringing the drink over")
        check_held(fingers, "before the swing to the user", s, then="stopped at drink_hold, nothing taken to the user")
        # Clear any previous sip's to_deliver before swinging so a CancelSip mid-swing plans fresh instead of
        # retracing a prior sip's path.
        way = None
        if s.get("to_deliver") is not None:
            s["to_deliver"] = None
            save_session(s)
        user_boxes_from_last_mouth(arm)
        swing_to_deliver(arm)
        way = arm.last_run
        s["to_deliver"] = way
        save_session(s)
    if "look" in run:
        step("look", 0.25, "Waiting for an open mouth" if use_wait_open else "Locating face & mouth")
        try:
            rc, mouth = mouth_check.observe(robot, arm, face, out, use_wait_open, open_timeout_s)
        except MoveError as e:
            if "back" in run:
                step("back", 0.85, "Taking the drink back")
                try:
                    back(robot, arm, way, say=say_back)
                except MoveError as e2:
                    raise MoveError("%s; then taking it back: %s" % (e, e2)) from e
            raise
        if rc == 7:
            log.info("    no open mouth -- not approaching; taking the drink back")
            if "back" in run:
                step("back", 0.85, "Taking the drink back")
                try:
                    back(robot, arm, way, say=say_back)
                except MoveError as e2:
                    raise MoveError("no open mouth; then taking it back: %s" % e2) from e2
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
            check_held(fingers, "before the approach", s, then="not taken to the mouth")
            approach(arm, mouth)
        except MoveError as e:
            if "back" in run:
                step("back", 0.85, "Taking the drink back")
                try:
                    back(robot, arm, way, say=say_back)
                except MoveError as e2:
                    raise MoveError("%s; then taking it back: %s" % (e, e2)) from e
            raise
    sip_end = "timeout"
    if "sip" in run:
        step("sip", 0.6, "Holding the drink for a sip")
        try:
            sip_end = _sip(robot, arm, pressed=pressed)
        except MoveError as e:
            if "back" in run:
                step("back", 0.85, "Taking the drink back")
                try:
                    back(robot, arm, way, say=say_back)
                except MoveError as e2:
                    raise MoveError("%s; then taking it back: %s" % (e, e2)) from e
            raise
    if "back" in run:
        step("back", 0.85, "Taking the drink back")
        try:
            back(robot, arm, way, say=say_back)
        except MoveError as e2:
            raise MoveError("sip ended; then taking it back: %s" % e2) from e2
        record.event("sip", seconds=float(D().sip_s), wait_s=wait_s, ended=sip_end)
    return 8 if sip_end == "not_now" else 0


def user_boxes_from_last_mouth(arm: Arm) -> bool:
    """The user in the planner's world for the swing to drink_deliver (mug.world lists rammp_feeding's
    scene.user_obstacles round scene.user_mouth()): before this sip measures the mouth, the last one measured
    (state_dir/last_mouth.json, feeding's or drinking's), when drinking.user_boxes.use and it is at most max_age_s old,
    oriented along drink_deliver's tip to it. Dropped again as give_sip ends (feeding's rule: never carried into the
    put-down or home, where the arm's own links may come near the boxes)."""
    import json
    from rammp_feeding import scene
    from rammp_feeding.config import state_dir
    U = D().get("user_boxes", {})
    if scene.user_mouth() is not None or not bool(U.get("use", True)):
        return False
    p = state_dir() / "last_mouth.json"
    try:
        d = json.loads(p.read_text())
        m, t = np.asarray(d["mouth"], float), float(d.get("t", 0.0))
    except (OSError, ValueError, KeyError, TypeError):
        log.info("    no last measured mouth (%s): the swing plans without the user's boxes", p)
        return False
    age = time.time() - t
    if m.shape != (3,) or not np.all(np.isfinite(m)) or age > float(U.get("max_age_s", 14400.0)):
        log.info("    the last measured mouth is %.0f s old (at most %.0f): the swing plans without the user's boxes",
                 age, float(U.get("max_age_s", 14400.0)))
        return False
    q_del = captured("drink_deliver")
    Te, Re = arm.tool(q_del)
    ax = m - (Te + Re @ np.asarray(vessel.M().tip_in_tool_m, float))
    axis_xy = [float(ax[0]), float(ax[1]), 0.0]
    scene.measured_mouth(m, axis_xy)
    log.info("    the user's boxes for the swing: the last mouth (%.3f %.3f %.3f), %.0f s old", *m, age)
    obs = scene.user_obstacles(m, axis_xy)
    if obs:
        from rammp_drinking.mug import _arm_spheres_at, _boxes
        from rammp_feeding.geometry import sphere_box_clearance
        c, r_mat, half, names = _boxes(obs)
        pad = float(cfg.get("planner.world_padding_m", 0.02) or 0.0)
        arm_sp = _arm_spheres_at(arm.kin, q_del, world_pad=0.0)
        pts = [s[0] for s in arm_sp]
        rads = [s[1] for s in arm_sp]
        if isinstance(arm.held, Mug):
            for s in arm.held.spheres(arm, True):
                pts.append(Te + Re @ np.asarray(s[:3], float))
                rads.append(float(s[3]))
        if pts:
            gaps = sphere_box_clearance(np.asarray(pts, float)[None], np.asarray(rads, float), c, r_mat, half + pad)
            worst = float(gaps.min())
            if worst < 0.0:
                bi = int(np.unravel_index(int(np.argmin(gaps)), gaps.shape)[-1])
                raise raised_by("face", MoveError)("cannot swing to drink_deliver: the user's %s (from last_mouth.json, %.0f s old) "
                                "overlaps drink_deliver by %.0f mm -- look for the mouth again, or re-capture drink_deliver"
                                % (names[bi], age, -1000.0 * worst))
    return True


def _sip(robot, arm: Arm, pressed: Callable[[], str | None] | None = None) -> str:
    """The cup held at the mouth up to drinking.sip_s (or ended early by `pressed()` returning "done" / "not_now"),
    with rammp_feeding's force switches: the driver's sensitive contact thresholds round it (delivery.sensitive_contact),
    and with delivery.hold the arm compliant (pushed past its limit: position control where it is, MoveError -- the
    caller takes the cup back)."""
    hold = guard = None
    ended = "timeout"
    try:
        with force.contact_profile(robot, "the sip"):
            if force.on("delivery.hold.use"):
                hold = force.Hold.start(arm, "hold at the mouth")
            elif sip_guarded():
                guard = sip_guard(arm)
            t_end = time.time() + float(D().sip_s)
            while time.time() < t_end:                       # (a cancel ends it: the check every wait polls)
                robot.check()
                if pressed is not None:
                    btn = pressed()
                    if btn in ("done", "not_now"):
                        ended = btn
                        log.info("    sip ended early by user button: %s", btn)
                        if hold is not None:
                            hold.end()
                        break
                why = hold.check() if hold is not None else None
                if why:
                    hold.end()
                    raise raised_by("force_guard", MoveError)("the sip STOPPED: %s -- the hold ended there" % why)
                why = guard(arm.q()) if guard is not None else None
                if why:
                    raise raised_by("force_guard", MoveError)("the sip STOPPED: %s -- taking the cup back" % why)
                time.sleep(0.05)
    finally:
        if hold is not None:
            hold.save()
        if guard is not None:
            guard.save()
    return ended


def sip_guarded() -> bool:
    """drinking.sip_guard.use (on by default) with rammp_feeding's delivery.guard_approach: the approach's contact stop
    kept running while the cup is held still at the mouth."""
    return bool(D().get("sip_guard", {}).get("use", True)) and force.on("delivery.guard_approach")


def sip_guard(arm: Arm) -> "force.ForceGuard":
    """The approach's guard (rammp_feeding.deliver.approach_guard: back along the tool's z -- the straw's own way, the
    way it went in -- at delivery.approach_along_n, across at approach_across_n; else the magnitude at approach_n),
    zeroed with the cup held still at the mouth and judged against that zero, not a moving baseline: the arm does not
    move, so the observer's pose drift is nil, and a slow push (someone leaning onto the straw) is a level, not a
    change within force.moving's half second."""
    from rammp_feeding.deliver import approach_guard
    g = approach_guard(arm)
    g.baseline_s, g.blank_s = None, 0.0
    g.label = "the sip"
    return g


def _let_go(robot, s: dict) -> None:
    """drinking.release_check: back out in front of the handle after the set-down, the force on the tool against the
    empty fingers' at the same place before the pick (s["empty_pre_f"]: no pose drift between them): more than max_n
    apart, the cup still on the fingers -- stopped there, MoveError."""
    C = D().release_check
    ref = s.get("empty_pre_f")
    if ref is None:
        log.info("    the release not checked: no empty-finger reading from this pick (release_check was off then)")
        return
    d = float(np.linalg.norm(force.zero(robot, "the fingers out of the handle")[:3] - np.asarray(ref, float)))
    record.event("release_check", diff_n=d, max_n=float(C.max_n), ok=d <= float(C.max_n))
    if d > float(C.max_n):
        raise raised_by("force_guard", MoveError)("the cup still on the fingers? %.1f N on the tool in front of the handle against the empty "
                        "fingers there before the pick (at most %.1f) -- stopped there; look at the cup" % (d, float(C.max_n)))
    log.info("    the cup left the fingers: %.1f N from the empty fingers' reading here", d)


def _can():
    from rammp_drinking import can
    return can


def _can_centre_on() -> bool:
    """drinking.can.centre_check.use: the can measured again from in front of it (can.centre)."""
    return bool((vessel.C().get("centre_check", None) or {}).get("use", True))


def _on(name: str) -> bool:
    S = D().get(name, None)
    return S is not None and bool(S.get("use", False))


def _grasp_on(name: str) -> bool:
    """drinking.grasp.<name>.use (arm_shape, centre_check, seat; absent: pick_checks.DEFAULTS, on)."""
    from rammp_drinking import pick_checks
    return bool(pick_checks.setting(vessel.G(), name)["use"])


def start_in_cup_mm(message: str) -> float | None:
    """How deep the planner found the start inside the standing cup (its start-state refusal, "[start collides with
    cup (8 mm)]"), None for any other refusal. The cup's name as the planner has it either way: "cup" from our world
    file, "drinking_cup" over update_scene (planner.update_scene.prefix, stripped as rammp_feeding's start_collision
    strips it), wherever it stands in the list."""
    from rammp_feeding.arm import start_collision
    U = cfg.planner.get("update_scene", None) or {}
    prefix = str(U.get("prefix", "") or "")
    for name, mm in start_collision(message):
        if prefix and name.startswith(prefix):
            name = name[len(prefix):]
        if name == "cup":
            return float(mm)
    return None


def rise_off_cup(arm: Arm, e: Exception, cap_m: float = 0.10) -> bool:
    """A plan refused for its start inside the standing cup as the planner pads it ("start collides with cup (N mm)"):
    the empty gripper straight up by N mm + 30 mm (at most cap_m), our checks on, and True (plan once more); any other
    refusal, False. The cup enters the planner's world only once its handle is found, after the arm is at the look
    over it (2026-12-07 campaign, d0048 with the cup and its straw modelled as measured: the gripper at drink_gaze 8 mm
    inside the cup's padded box, every move from there refused, the arm left with no planned way out)."""
    mm = start_in_cup_mm(str(e))
    if mm is None:
        return False
    rise = min(cap_m, (mm + 30.0) / 1000.0)
    T, R = arm.tool()
    log.info("    the start inside the cup's padded box (%.0f mm): %.0f mm straight up, then planned again", mm,
             1000 * rise)
    arm.straight(T + np.array([0.0, 0.0, rise]), R, float(vessel.G().lift_mps), "up, clear of the cup", inside=("cup",))
    record.event("rise_off_cup", risen_m=round(rise, 3), why=str(e)[:300])
    return True


def handle_turn_deg(h: Handle) -> float:
    """How far the handle's face is turned about the vertical from facing straight back along -x (toward the chair's
    side of the table): + anticlockwise seen from above (the layouts' handle_yaw_deg)."""
    z = np.asarray(h.R, float)[:, 2]
    return float(math.degrees(math.atan2(-z[1], -z[0])))


def turn_or_move(h: Handle) -> str:
    """What to tell the user when no arm shape reaches in front of the handle. The 2026-12-07 trajectory campaign (63
    layouts, the handle at x 0.45-0.62, y 0.26-0.50, turned -25..+25 deg): every refusal had the handle turned
    +10.7 deg or more (anticlockwise) at y under 0.42, and each of four turned back to face straight back (0 deg) was
    picked, put down and the arm home. So a handle turned outside vessel.G().turn_ok_deg is told to turn back to face
    straight back; otherwise, nearer the front of the arm, as before."""
    lo, hi = (float(v) for v in (vessel.G().get("turn_ok_deg", None) or (-25.0, 5.0)))
    a = handle_turn_deg(h)
    if a > hi:
        return "Turn the cup about %d degrees clockwise (seen from above) so its handle faces straight back toward " \
               "the chair." % (5 * max(1, int(round(a / 5))))
    if a < lo:
        return "Turn the cup about %d degrees anticlockwise (seen from above) so its handle faces straight back " \
               "toward the chair." % (5 * max(1, int(round(-a / 5))))
    return "Move the cup nearer the front of the arm."


def _arm_shape(arm: Arm, P, h: Handle | None = None) -> list[float]:
    """drinking.grasp.arm_shape: the shape above the handle whose whole way down, in and up keeps min_margin_deg from
    every joint limit (pick_checks.arm_shape), the nearest the arm's own; none, the roomiest chain at least
    grasp.min_limit_margin_deg (logged); none of that either, out of reach (MoveError)."""
    from rammp_drinking import pick_checks
    G = vessel.G()
    A = pick_checks.setting(G, "arm_shape")
    t0 = time.time()
    q, info = pick_checks.arm_shape(arm, P, float(G.rise_m), arm.q(), G.ik_seeds_deg, float(A["min_margin_deg"]),
                                    float(G.min_limit_margin_deg), n_random=int(A["seeds"]),
                                    spread_deg=float(A["spread_deg"]))
    record.event("arm_shape", seconds=round(time.time() - t0, 2), **info)
    if q is None:
        raise raised_by("engine_check", MoveError)("in front of the handle is out of the arm's reach: no arm shape keeps %.0f deg from every joint "
                        "limit from above the handle down, in and up (%d shapes; the best %s) -- %s" % (
                            float(G.min_limit_margin_deg), info["solutions"],
                            "none" if info["margin"] is None else "%.1f deg" % info["margin"],
                            "Move the cup nearer the front of the arm." if h is None else turn_or_move(h)))
    log.info("    the arm's shape above the handle: %.1f deg from every joint limit all the way in and up%s, %.0f deg "
             "from the arm's own (%d of %d shapes tried, %.1f s)", info["margin"],
             "" if info["roomy"] else " (less than arm_shape.min_margin_deg %.0f: the roomiest)" % float(A["min_margin_deg"]),
             info["step_deg"], info["tried"], info["solutions"], time.time() - t0)
    return q


def _centre(robot, arm: Arm, h: Handle, s: dict, out: Path | None = None) -> Handle:
    """drinking.grasp.centre_check at pre: the wrist camera's frame, the fingers across the handle's window
    (pick_checks.centre_error) less camera_offset_m (the projection's own error toward the handle's -y); more than tol_m
    off, the handle moved that much across (the fingers with it: +y the handle's right to left) and back to pre, at most
    max_corrections times, the error shrinking each time. The posts not seen, a growing error, or still off: up out of
    the way (above pre), MoveError. -> the handle as corrected (h itself when none was needed; the found one kept in
    the session as found_handle)."""
    from rammp_drinking import pick_checks
    from rammp_feeding import scene
    G = vessel.G()
    C = pick_checks.setting(G, "centre_check")
    off, tol, most = float(C["camera_offset_m"]), float(C["tol_m"]), int(C["max_corrections"])
    hmin, hmax = C["hsv_min"], C["hsv_max"]
    cam = robot.cameras["camera"]
    prev, h0 = None, h

    def give_up(why: str):
        P = grasp_poses(h)
        arm.straight(P["pre"][0] + np.array([0.0, 0.0, float(G.rise_m)]), P["pre"][1], float(G.lift_mps),
                     "up from the cup", inside=("cup",))
        raise raised_by("engine_check", MoveError)("the fingers not lined up with the handle's window: %s -- not gone in; the arm moved up "
                        "out of the way" % why)
    for k in range(most + 1):
        q = arm.q()
        _, rgb = cam.frame(after=time.time())
        record.save_image(out, "pre_%d.jpg" % k, rgb, quality=90)
        o, Rc = scene.camera_pose(arm, q)
        T, R = arm.tool(q)
        err, info = pick_checks.centre_error(rgb, o, Rc, arm.cam.colour, h, T, R, hmin, hmax)
        real = None if err is None else err - off
        record.event("centre_check", k=k, measured_m=err, error_m=real, **info)
        if real is None:
            give_up("the camera could not see the handle's two posts (%s)" % info.get("why"))
        log.info("    the fingers %.1f mm toward the handle's -y of its window's middle (measured %.1f, less %.1f)",
                 1000 * real, 1000 * err, 1000 * off)
        if prev is not None and abs(real) >= abs(prev):
            give_up("%.1f mm off, then %.1f mm after the correction: not getting closer" % (1000 * prev, 1000 * real))
        if abs(real) <= tol:
            break
        if k == most:
            give_up("still %.1f mm off after %d correction(s) (at most %.1f)" % (1000 * real, most, 1000 * tol))
        h = Handle(h.p + real * h.R[:, 1], h.R, h.points, h.score, h.size_m)   # the fingers +real along the handle's y
        arm.straight(*grasp_poses(h)["pre"], float(G.approach_mps), "across in front of the handle", inside=("cup",))
        prev = real
    if h is not h0:
        s["found_handle"] = s.get("found_handle") or h0.to_json()
        log.info("    lined up: the handle taken %.1f mm across from where it was found",
                 1000 * float((h.p - h0.p) @ h0.R[:, 1]))
    return h


def _insert(robot, arm: Arm, h: Handle, P, grip=None) -> None:
    """In front of the handle -> into it (inside_bottom), at approach_mps. drinking.grasp.insert_guard_n: under the
    arm driver's force estimate (force.ForceGuard), at most that back along the way in or across it (Snorlax at 0.010
    m/s: the estimate swings +-1 N, peaks 1.8 N in free air; 1.5 N false-trips; an empty cup tips near 1 N on a post,
    one with a can near 2.9 N) -- a hit stops there, backs straight out in front of the handle and up, MoveError.
    null: no guard (as before)."""
    from rammp_drinking import pick_checks
    G = vessel.G()
    lim = pick_checks.insert_guard_n(G)
    T, R = P["inside_bottom"]
    F = _fast_until(h, P)
    if F is not None:                                        # the free air at approach_fast_mps, unguarded by force
        arm.straight(F, R, pick_checks.fast(G, "approach_fast_mps"), "toward the handle", inside=("cup",))
    if lim is None:
        arm.straight(T, R, float(G.approach_mps), "into the handle", inside=("cup",), torque_stop=False)
        return
    g = force.ForceGuard(robot, "into the handle", axis=np.asarray(T, float) - arm.tool()[0], along_n=float(lim),
                         across_n=float(lim)).start()
    try:
        arm.straight(T, R, float(G.approach_mps), "into the handle", inside=("cup",), torque_stop=False, check=g)
    except MoveError as e:
        if g.hit is None:
            raise
        felt = g.hit["along_n"] if g.hit["kind"] == "along" else g.hit["across_n"]
        went = float(np.linalg.norm(arm.tool()[0] - P["pre"][0]))
        out_of_handle(arm, h, down=False)
        if grip is not None:                                 # (the can's open fingers: closed again for planned moves)
            grip(float(G.gripper_closed))
        raise raised_by("force_guard", MoveError)("the fingers met the handle on the way in: %.1f N %s %.0f mm in (at most %.1f, drinking.grasp."
                        "insert_guard_n) -- backed straight out and up; the cup may have moved" % (
                            felt, "back along the way in" if g.hit["kind"] == "along" else "across the way in",
                            1000 * went, float(lim))) from e
    finally:
        g.save()


def _open_in_handle(robot, arm: Arm, h: Handle, grip, felt: bool):
    """The fingers opened slowly in the handle (the hold): -> (where they stopped, their push up on the tool or None,
    the closed fingers' still reading before or None, opened fully with the handle bearing on them). Still creeping
    open (hold_settle): closed, backed out, MoveError (missed). Opened fully: the force on the tool read
    (grasp.open_hold) -- the handle bearing on them, held (the lift's weight check decides); else closed, backed out,
    MoveError (missed)."""
    G = vessel.G()
    before = force.zero(robot, "before the fingers open") if felt else None   # (the fingers not yet pushing)
    at = grip(float(G.gripper_open), float(G.open_speed), float(G.open_force))   # open inside the handle: the hold
    HS, now = G.get("hold_settle", None), getattr(grip, "position", None)
    if at is not None and now is not None and HS is not None and float(HS.window_s) > 0:
        from rammp_feeding.fork import settled_fingers
        first = at
        at, still = settled_fingers(now, float(HS.window_s), float(HS.band), float(HS.timeout_s))
        at = first if at is None else at                     # (no re-read served: the one reading, as before)
        if not still:                                        # creeping open: the cup slipping off them, not held
            grip(float(G.gripper_closed))
            out_of_handle(arm, h)
            raise raised_by("gripper", MoveError)("missed the handle: the fingers still moving %.1f s after they first stopped (%.2f, now "
                            "%.2f) -- the cup slipping off them; closed again and backed out"
                            % (float(HS.timeout_s), first, at))
    if at is None:
        log.info("    the arm node serves no gripper position: the hold is not checked")
    elif at < float(G.gripper_open) + float(G.lock_margin):
        from rammp_drinking import pick_checks
        df = None if before is None else \
            np.asarray(force.zero(robot, "the fingers open fully")[:3], float) - np.asarray(before[:3], float)
        held, n, words = pick_checks.open_hold(at, df, pick_checks.setting(G, "open_hold"))
        record.event("open_hold", ok=held, at=at, force_n=n, df_n=None if df is None else [float(v) for v in df])
        if not held:
            grip(float(G.gripper_closed))                    # nothing stopped them: not in the handle -- back out, empty
            out_of_handle(arm, h)
            raise raised_by("gripper", MoveError)("missed the handle: the fingers opened fully (%.2f), %s -- closed again and backed out"
                            % (at, words))
        log.info("    the fingers opened fully (%.2f) with %s: held if the lift feels the cup", at, words)
        return at, float(df[2]), before, True
    else:
        log.info("    the fingers stopped at %.2f (open %.2f): the handle between them", at, float(G.gripper_open))
    push = None
    if before is not None:                                   # the opened fingers' push on the handle, at the same pose
        push = float(force.zero(robot, "the fingers open in the handle")[2] - before[2])   # (no pose drift)
        log.info("    the opened fingers push %+.1f N (up) on the tool", push)
    return at, push, before, False


def _fast_until(h: Handle, P):
    """drinking.grasp.approach_fast_mps / slow_within_m / fingertip_m: where the fast part of the way in ends -- the
    closed fingertips (fingertip_m past the tool frame) slow_within_m short of the handle's front face, on the line from
    pre to inside_bottom; None where that is not between them (or approach_fast_mps is null: all slow, as before)."""
    from rammp_drinking.pick_checks import fast
    G = vessel.G()
    if fast(G, "approach_fast_mps") is None:
        return None
    pre, ib = np.asarray(P["pre"][0], float), np.asarray(P["inside_bottom"][0], float)
    z = h.R[:, 2]
    zp, zi = float((pre - h.p) @ z), float((ib - h.p) @ z)    # the tool's height off the face, out of it
    zf = fast(G, "fingertip_m") + fast(G, "slow_within_m") + vessel.face_m()   # (the can: its near side, r out)
    if not zi < zf < zp - 0.005:
        return None
    return pre + (ib - pre) * (zp - zf) / (zp - zi)


def _seat(arm: Arm, h: Handle, grip, at, push, n: int = 1) -> str | None:
    """drinking.grasp.seat: the fingers' stop judged (pick_checks.seat_verdict). -> None when seated, else its kind
    (the caller re-seats or fails: _reseat_step, _seat_fail)."""
    from rammp_drinking import pick_checks
    ok, kind, words = pick_checks.seat_verdict(at, push, pick_checks.setting(vessel.G(), "seat"))
    record.event("seat", ok=ok, verdict=kind, at=at, push_n=push, opening=n)
    log.info("    %s: %s (opening %d)", "seated" if ok else "not seated", words, n)
    return None if ok else kind


def _reseat_step(kind: str, last: str | None, tries: int, shift: float) -> float | None:
    """drinking.grasp.seat.retry: how far deeper (+) or shallower (-) to open again after a seat of this kind (its
    jiggles in place done), or None (no retry: off, not a depth kind, max_tries depths tried -- tries: the depths so
    far -- or past max_shift_m from the configured depth). Flank and
    too shallow: deeper step_m (fine_step_m after a flank that follows a too-shallow); too deep: shallower step_m."""
    from rammp_drinking import pick_checks
    R = pick_checks.setting(vessel.G(), "seat")["retry"]
    if not R["use"] or tries >= int(R["max_tries"]) or kind not in pick_checks.DEPTH_KINDS:
        return None
    step = float(R["fine_step_m"] if kind == "flank" and last == "too_shallow" else R["step_m"])
    d = -step if kind == "too_deep" else step
    if abs(shift + d) > float(R["max_shift_m"]) + 1e-9:
        return None
    return d


def _reseat(robot, arm: Arm, h: Handle, d: float) -> Handle:
    """The closed fingers d deeper into the handle (- shallower) under the insert's guard: the handle as the session
    keeps it moved -d along its own z (out of its face), so the lift and the put-down use the depth that seats. The
    guard tripping (pushing the cup): out of the handle and up, MoveError."""
    from rammp_drinking import pick_checks
    G = vessel.G()
    h2 = Handle(h.p - d * h.R[:, 2], h.R, h.points, h.score, h.size_m)
    T, R = grasp_poses(h2)["inside_top"]
    lim = pick_checks.insert_guard_n(G)
    log.info("    opening again %.0f mm %s", 1000 * abs(d), "deeper" if d > 0 else "shallower")
    g = None if lim is None else force.ForceGuard(robot, "re-seat in the handle", axis=np.asarray(T, float) -
                                                  arm.tool()[0], along_n=lim, across_n=lim).start()
    try:
        arm.straight(T, R, float(G.approach_mps), "re-seat in the handle", inside=("cup",), torque_stop=False, check=g)
    except MoveError as e:
        if g is None or g.hit is None:
            raise
        out_of_handle(arm, h2, down=False)
        raise raised_by("force_guard", MoveError)("the fingers met the handle on the way in, re-seating %.0f mm %s: %.1f N (at most %.1f) -- "
                        "backed straight out and up; the cup may have moved" % (
                            1000 * abs(d), "deeper" if d > 0 else "shallower", max(g.hit["along_n"] or 0,
                                                                                    g.hit["across_n"] or 0), lim)) from e
    finally:
        if g is not None:
            g.save()
    return h2


def _seat_fail(arm: Arm, h: Handle, grip, kind: str, at, push, tries: int) -> None:
    """Not seated, no retry left: closed again, backed out of the handle and up, MoveError naming the kind (never lifted
    on a bad seat)."""
    from rammp_drinking import pick_checks
    G = vessel.G()
    words = pick_checks.seat_verdict(at, push, pick_checks.setting(G, "seat"))[2]
    grip(float(G.gripper_closed))
    out_of_handle(arm, h)
    after = "" if tries <= 1 else " after %d openings" % tries
    if kind == "missed":
        raise raised_by("gripper", MoveError)("missed the handle%s: %s -- closed again and backed out" % (after, words))
    raise raised_by("gripper", MoveError)("not seated in the handle (%s)%s: %s -- closed again and backed out, not lifted" % (
        kind.replace("_", " "), after, words))


class CupLost(MoveError):
    """drinking.grasp.held_check: the fingers no longer where the hold put them -- the cup not (well) held."""


def check_held(read: Callable[[], float | None] | None, where: str, s: dict, then: str = "stopped here",
               put_down: bool = False) -> None:
    """drinking.grasp.held_check (on by default): the cup still in the fingers -- at the end of the lift, before the
    swing to the user, before the approach, and (held_check.put_down, on by default) before the set-down moves -- the
    put-down refused, and the session no longer holding the cup, open or slipped (pick_up_drink again). rammp_feeding's
    fork.check_held rule on the cup's hold: the fingers' position now (read: the gripper's re-reader) against where
    the hold put them (the session's held_at) -- more than held_check.tol off, or open within lock_margin of
    gripper_open (nothing between them; judged with no hold value kept too): CupLost. Open, the session no longer
    holds the cup (nothing in the fingers; the next pick closes them); moved but not open, it still does (the cup may
    hang on: put-down sets it down). No position served: not checked, logged. Each check an event (cup_held)."""
    G = vessel.G()
    HC = G.get("held_check", None) or {}
    if not bool(HC.get("use", False)):
        return
    tol = float(HC.get("tol", 0.05))
    ref = s.get("held_at")
    at = None if read is None else read()
    if at is None:
        log.info("    the cup in the fingers %s: not checked (no position served)", where)
        record.event("cup_held", where=where, ok=None, at=None, ref=ref)
        return
    open_ = float(at) < float(G.gripper_open) + float(G.lock_margin) and not s.get("held_open")
    off = None if ref is None else abs(float(at) - float(ref))   # (held_open: the hold itself fully open on the handle,
                                                                 # its weight felt on the lift; open is where it holds)
    ok = not open_ and (off is None or off <= tol)
    record.event("cup_held", where=where, ok=ok, at=float(at), ref=ref, tol=tol, open=open_)
    if ok:
        log.info("    the cup in the fingers %s: at %.4f (%s)", where, at,
                 "no hold value kept: not open" if ref is None else "held at %.4f" % float(ref))
        return
    s["lost"] = dict(where=where, at=float(at), ref=ref, t=time.time())
    if open_ or put_down:
        s["holding"] = False                                 # (the session's handle kept, for recover)
    save_session(s)
    if put_down:
        raise CupLost("%s: the fingers are at %.4f%s: the cup is not held -- %s. The cup is %s; take it out of the "
                      "fingers by hand if it still hangs there, stand it up, then run pick_up_drink again (the "
                      "session no longer holds a cup)" % (
                          where, at, "" if ref is None else ", held at %.4f after the pick (at most %.2f off, "
                          "drinking.grasp.held_check.tol)" % (float(ref), tol), then,
                          "not in the fingers (open): probably on the table where it was picked up or under the "
                          "lift's path, standing or tipped" if open_ else
                          "slipping in the fingers: it may hang tilted from them or have dropped onto the table"))
    raise CupLost("%s: the fingers are at %.4f%s: the cup is not held -- %s; %s" % (
        where, at, "" if ref is None else ", held at %.4f after the pick (at most %.2f off, drinking.grasp.held_check."
        "tol)" % (float(ref), tol), then,
        "open, nothing between them: the cup is not in the gripper (look for it: on the table, or fallen); the next "
        "pick closes the fingers first" if open_ else
        "the cup slipping in the fingers, still held as far as we know: look at it, then rammp-drink put-down"))


def _weight_n(S, otherwise: float) -> float:
    """S.weight_fraction x the cup's weight (drinking.mug.weight_n) where it is known, else `otherwise`. (Not the
    weight the arm feels after the lift: the estimate's bias moves with the pose,
    several N over a long move on Snorlax.)"""
    w = vessel.M().get("weight_n", None)
    return float(S.weight_fraction) * float(w) if w is not None else float(otherwise)


def _touch_bar(arm: Arm, h: Handle, s: dict) -> Handle:
    """drinking.touch_bar: the closed fingers from inside_bottom up the handle to its top bar's underside by touch,
    backed off, the fingers open there. Returns the handle moved up or down its own x so its inside_top is where the
    fingers stopped (the found one kept in s as found_handle, the datum as bar). A miss: MoveError, the fingers in the
    handle (rammp-drink recover backs them out)."""
    TB, G = D().touch_bar, vessel.G()
    T_top, _ = grasp_poses(h)["inside_top"]
    T0, _ = arm.tool()
    way = T_top - T0
    dist = float(np.linalg.norm(way))
    t = force.touch(arm, way, dist + float(TB.extra_m), "up against the handle", mps=float(TB.mps),
                    along_n=_weight_n(TB, float(TB.along_n)), min_travel_m=max(0.0, dist - float(TB.within_m)),
                    back_off_m=float(TB.back_off_m), inside=("cup",))
    if t is None:
        raise raised_by("force_guard", MoveError)("up against the handle: nothing met %.0f mm up from the handle's bottom (inside_top %.0f mm) -- "
                        "the fingers not under its top bar? Still closed, in front of the cup: rammp-drink recover"
                        % (1000 * (dist + float(TB.extra_m)), 1000 * dist))
    x = h.R[:, 0]
    at = arm.tool()[0]
    moved = float((at - T_top) @ x)
    log.info("    the handle's top bar %.0f mm %s where it was found (the fingers %.0f mm under it)",
             abs(1000 * moved), "above" if moved >= 0 else "below", 1000 * float(TB.back_off_m))
    record.event("bar", tool_at=[float(v) for v in t.tool_at], moved_m=moved, overtravel_m=t.overtravel_m)
    s["found_handle"] = h.to_json()
    s["bar"] = dict(tool_at=[float(v) for v in t.tool_at], moved_m=moved, t=time.time())
    return Handle(h.p + moved * x, h.R, h.points, h.score, h.size_m)


def _lift_still(robot, arm: Arm, way, s: dict) -> float:
    """drinking.lift_check (still, the default): up still_m (15 mm) at mps, stopped, and the force on the tool read still
    (force.zero) against the closed fingers' reading before they opened in the handle (the session's closed_f: nothing
    on them then; none kept -- a pick resumed at the lift with no hold this run -- a still reading here, before the
    lift): at least weight_fraction x mug.weight_n (else min_n) more down is the cup carried. Two readings with the arm
    still, not a change while it moves: on Snorlax 2026-12-07 (a can in the cup, seated at 0.53) the weight came onto the
    fingers in the first 2-6 mm up, inside force.touch's blank_s (0.4 s) and the 0.2 s before its moving baseline has
    history, so the change it judged after that peaked at 2.06 N against a 2.1 N threshold -- refused, though the cup
    rose: the still readings 5.0 N apart. still_m short: the estimate's own drift with the pose grows with the travel
    (Snorlax's vertical moves, free air: 0.005-0.014 N per mm, against the weight's sign; at 0.1 N per mm the other way
    15 mm would read as 1.5 N). The opened fingers' push (push_n) is not added to the threshold: against the
    closed reading it is not in the difference. Not carried: MoveError, stopped there, still held. -> the weight seen."""
    L = D().lift_check
    up = np.asarray(way, float) / np.linalg.norm(way)
    probe, least = float(L.get("still_m", 0.015)), _weight_n(L, float(L.min_n))
    ref = s.get("closed_f")
    if ref is None:
        ref = [float(v) for v in force.zero(robot, "before the lift")[:3]]
        log.info("    no closed-finger reading from this pick's hold: the lift's check against a still reading here")
    T0, R0 = arm.tool()
    arm.straight(T0 + up * probe, R0, float(L.mps), "the cup up off the table", inside=("table",), carrying=True,
                 torque_stop=False)
    f = force.zero(robot, "the cup %.0f mm up" % (1000 * probe))[:3]
    w = -float((np.asarray(f, float) - np.asarray(ref, float)) @ up)
    record.event("lift_check", weight_n=w, least_n=least, probe_m=probe, reference="closed" if s.get("closed_f")
                 else "here")
    if w < least:
        raise raised_by("force_guard", MoveError)("the cup did not rise with the fingers: %.1f N more down on them %.0f mm up than closed before "
                        "the hold, at least %.1f -- the fingers stopped on something else? Still held as far as we "
                        "know: rammp-drink put-down" % (w, 1000 * probe, least))
    log.info("    the cup on the fingers: %.1f N more down %.0f mm up than the closed fingers before the hold (at least "
             "%.1f)", w, 1000 * probe, least)
    return w


def _lift_open_hold(robot, arm: Arm, h: Handle, tz: float, grip, s: dict, P) -> None:
    """A hold with the fingers fully open on the handle (grasp.open_hold): the lift's still weight check (_lift_still,
    drinking.lift_check's values) whether lift_check is on or not -- the only evidence that such a hold carries the cup
    (the fingers' position cannot tell: they are open either way). The cup not felt: it still stands, so it is let go
    there (closed, the session no longer holding it, out of the handle and up) and the pick fails as a miss (Try again /
    Cancel)."""
    try:
        _lift_still(robot, arm, P["lifted"][0] - arm.tool()[0], s)
    except MoveError as e:
        if "did not rise" not in str(e):
            raise
        G = vessel.G()
        log.info("    the fingers opened fully on the handle but the cup did not rise with them: letting go of it")
        grip(float(G.gripper_closed))
        s.update(holding=False, held_open=False, t=time.time())
        save_session(s)
        record.event("open_hold_not_carried", why=str(e)[:300])
        arm.hold(Gripper(tz, h))
        out_of_handle(arm, h)
        raise raised_by("gripper", MoveError)("missed the handle: the fingers opened fully and %s -- closed again and backed out" % (
            str(e).split(" -- ")[0])) from e


def _hang(arm: Arm, way) -> float:
    """drinking.touch_bar / lift_check: the lift's start by touch, up `way` slowly: the travel until the fingers carry
    the cup -- its weight coming onto them over a few mm, a change against force.touch's moving baseline, not a level
    compared across the whole lift (the estimate drifts with the pose) -- how far under where it was held the cup hangs
    from them, returned. Nothing carried: MoveError, stopped there (lift_check's: the cup did not rise)."""
    TB, L = D().touch_bar, D().lift_check
    if _on("lift_check"):
        most, mps, least = float(L.probe_m), float(L.mps), _weight_n(L, float(L.min_n))
    else:
        most, mps, least = float(TB.hang_max_m), float(TB.mps), _weight_n(TB, float(TB.along_n))
    S = L if _on("lift_check") else TB
    push = session().get("push_n", None)
    if push is not None and abs(push) + float(L.push_margin_n) > least:   # (its letting go as the fingers rise reads
        log.info("    the cup's weight wanted as %.1f N, over the opened fingers' push (%.1f N) + %.1f, not %.1f",  # as
                 abs(push) + float(L.push_margin_n), abs(push), float(L.push_margin_n), least)          # the cup's)
        least = abs(push) + float(L.push_margin_n)
    t = force.touch(arm, way, most, "the cup onto the fingers", mps=mps, along_n=least, inside=("table",),
                    carrying=True, baseline_s=S.get("baseline_s", None))
    if t is None:
        if _on("lift_check"):
            raise raised_by("force_guard", MoveError)("the cup did not rise with the fingers: its weight (%.1f N) not felt in %.0f mm up -- the "
                            "fingers stopped on something else? Still held as far as we know: rammp-drink put-down"
                            % (least, 1000 * most))
        raise raised_by("force_guard", MoveError)("the cup onto the fingers: its weight not felt in %.0f mm up -- the fingers not under the "
                        "handle's top bar? Still in the handle, the fingers open: rammp-drink put-down" % (1000 * most))
    log.info("    the cup hangs %.0f mm under where the fingers held it", 1000 * t.travelled_m)
    record.event("hang", hang_m=t.travelled_m)
    return float(t.travelled_m)


def corrected(h: Handle) -> Handle:
    """h turned drinking.set_down.yaw_back_deg about the base's vertical through it and moved offset_m (base x, y):
    where the cup is set down (rammp kit calc cup-walk). Both 0: h itself."""
    S = D().get("set_down", None)
    yaw = float(S.get("yaw_back_deg", 0.0) or 0.0) if S is not None else 0.0
    off = list(S.get("offset_m", None) or [0.0, 0.0]) if S is not None else [0.0, 0.0]
    if yaw == 0.0 and not any(float(v) for v in off):
        return h
    c, sn = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    log.info("    the set-down turned %.1f deg and moved (%.0f, %.0f) mm from where the cup was picked up", yaw,
             1000 * float(off[0]), 1000 * float(off[1]))
    return Handle(h.p + np.array([float(off[0]), float(off[1]), 0.0]), Rz @ h.R, h.points, h.score, h.size_m)


def _set_down_touch(arm: Arm, h: Handle, tz, s: dict) -> tuple[Handle, float | None]:
    """drinking.set_down.touch: fast (guarded as set_down) to slow_last_m above a window_m round where the cup should
    land (inside_top + its hang, s["hang_m"]), then by touch at slow_mps to window_m under it: landed where the table
    takes weight_fraction of the cup's weight. The fingers then lowered to release_m under the bar (however low it
    hung), and the handle as it now stands returned (with the table's top). Met above the window, across, or nothing:
    MoveError, still held."""
    S, G = D().set_down, vessel.G()
    label = "set the cup down"
    T, R = grasp_poses(h)["inside_top"]
    up = h.R[:, 0] / np.linalg.norm(h.R[:, 0])
    hang = s.get("hang_m", None)
    E = T + up * float(hang or 0.0)                          # the fingers where the table should take the cup
    win, slow = float(S.window_m), float(S.slow_last_m)
    above = min(float((arm.tool()[0] - E) @ up), win + slow)
    F = E + up * above
    g = force.ForceGuard(arm.robot, label, axis=F - arm.tool()[0], along_n=float(S.along_n),
                         across_n=float(S.across_n), baseline_s=S.get("fast_baseline_s", None)).start()
    try:
        arm.straight(F, R, float(G.lift_mps), label, inside=("table",), carrying=True, torque_stop=False, check=g)
    except MoveError as e:
        if g.hit is None:
            raise
        raise raised_by("force_guard", MoveError)("%s STOPPED: %.1f N on the way down, %.0f mm above where it should land -- something under or "
                        "beside the cup? still held, nothing pushed" % (
                            label, g.hit["along_n"] if g.hit["kind"] == "along" else g.hit["across_n"],
                            1000 * float((arm.tool()[0] - E) @ up))) from e
    finally:
        g.save()
    t = force.touch(arm, -up, above + win, label + " slowly", mps=float(S.slow_mps),
                    along_n=_weight_n(S, float(S.along_n)), across_n=float(S.across_n),
                    min_travel_m=max(0.0, above - win), inside=("table",), carrying=True)
    if t is None:
        raise raised_by("force_guard", MoveError)("%s: nothing took the cup's weight by %.0f mm under where it should land -- no table there? "
                        "still held" % (label, 1000 * win))
    landed = float((np.asarray(t.tool_at) - T) @ up)         # above where the fingers held it at the pick
    off = landed - float(hang or 0.0)
    log.info("    the cup landed %d mm from where its hang puts it (%d mm above where it stood; hang %s)",
             round(1000 * off), round(1000 * landed), "%d mm" % round(1000 * hang) if hang is not None else "not measured")
    shift = off if hang is not None else min(0.0, landed)    # the table that much higher (lower) than at the pick
    h2 = Handle(h.p + shift * up, h.R, h.points, h.score, h.size_m)
    tz2 = float(tz) + shift if tz is not None else tz
    arm.hold(Gripper(tz2, h2))                               # (the cup stands: the fingers in its handle)
    low = T + up * (shift - float(S.release_m))
    if float((arm.tool()[0] - low) @ up) > 0.0 and not vessel.is_can():   # (the can: nothing to lower off)
        arm.straight(low, R, float(G.approach_mps), "the fingers off the handle's bar", inside=("cup",),
                     torque_stop=False)
    record.event("landed", landed_m=landed, off_m=off, hang_m=hang, shift_m=shift)
    s["landed"] = dict(landed_m=landed, off_m=off, shift_m=shift, t=time.time())
    return h2, tz2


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
    G = vessel.G()
    run = _slice(PUT_STEPS, start_at, stop_after)
    s = dict(session())
    if "place" in run and not s.get("holding"):
        raise raised_by("held_record", MoveError)("no cup in the gripper")
    h, tz = _held(s)
    if h is None:
        raise raised_by("held_record", MoveError)("where the cup was picked up is not known -- put it down by hand (rammp-drink gripper close)")
    P = grasp_poses(h)
    if s.get("holding"):
        arm.hold(Mug(h, tz, kin=arm.kin))
    else:
        arm.hold(Gripper(tz, h))
    if "place" in run:
        step("place", 0.15, "Taking the cup back to the table")
        if bool((G.get("held_check", None) or {}).get("put_down", True)):
            check_held(getattr(grip, "position", None), "before the set-down", s, put_down=True,
                       then="the put-down REFUSED, nothing moved toward the table (open or slipped fingers come down "
                            "on a cup already standing or tipped under them)")
        q_lift = s.get("lifted_joints") or arm.ik(*P["lifted"], arm.q())
        if q_lift is None:
            raise raised_by("engine_check", MoveError)("over where the cup stood is out of the arm's reach")
        up_to_lifted(arm, P)                                 # (Stop mid-lift or mid-set-down: up first)
        if not arm.retrace(s.get("to_hold"), "over where the cup stood"):
            try:
                carry(arm, q_lift, "over where the cup stood")
            except PlanError as e:                       # (refused, nothing moved: the way the pick came, from
                if not by_hold(arm, s, q_lift, e):       # drink_hold, instead)
                    raise
    if "lower" in run:
        step("place", 0.40, "Lowering the cup onto the table")
        hc = corrected(h)
        if hc is not h:
            h, P = hc, grasp_poses(hc)
            s.update(handle=h.to_json())
            save_session(s)
        S = D().get("set_down", None)
        short = 0.0
        if S is not None and bool(S.get("touch", False)):
            h, tz = _set_down_touch(arm, h, tz, s)
            s.update(handle=h.to_json(), table_z=tz)
            save_session(s)
        else:
            short = _set_down(arm, *P["inside_top"], float(G.lift_mps))
        if short > 0.0:                                      # landed higher: the handle (and the table) is that much
            h = Handle(h.p + short * h.R[:, 0], h.R, h.points, h.score, h.size_m)   # higher (up the handle) -- the
            tz = float(tz) + short if tz is not None else tz                          # fingers come out of it there
            s.update(handle=h.to_json(), table_z=tz)
            save_session(s)
    if "release" in run:
        step("place", 0.55, "Letting go of the cup")
        if vessel.is_can():                                  # the fingers OPEN off the can's side: it lets go
            g = vessel.C().grip
            grip(float(g.open), float(G.open_speed), float(g.force))
        elif G.get("release_position", None) is None and G.get("release_speed", None) is None:
            grip(float(G.gripper_closed))                    # the fingers close: it lets go
        else:
            grip(float(G.gripper_closed if G.get("release_position", None) is None else G.release_position),
                 None if G.get("release_speed", None) is None else float(G.release_speed))
        s.update(holding=False, handle=h.to_json(), table_z=tz)
        save_session(s)
        arm.hold(Gripper(tz, h))
    if "out" in run:
        step("place", 0.65, "Backing away from the cup")
        out_of_handle(arm, h, down=not vessel.is_can(), at_pre=(lambda: _let_go(robot, s)) if _on("release_check")
                      else None)                             # (the can: straight back out level, then up)
        if vessel.is_can():
            grip(float(G.gripper_closed))                    # (closed again for the planned way home)
    if "home" in run:
        step("home", 0.80, "Going home")
        try:
            if arm.retrace(s.get("to_pre"), "back to drink_gaze"):
                arm.retrace(s.get("to_gaze"), "back to where the pick started")
            arm.travel(captured("home"), "home")             # (there already: a settle at most)
        except RuntimeError as e:                            # (MoveError, the planner's RobotError: the cup is down,
            if s.get("holding") or "release" not in run:     # let go and the fingers out of its handle -- a way home
                raise                                        # refused is not a failed put-down; anything else is)
            save_session({})
            log.warning("  the cup is down and let go; the way home was refused (%s) -- the arm stays where it is, "
                        "the cup put down", e)
            record.event("put_down", handle=h.to_json(), home=False, why=str(e)[:300])
            return dict(put_down=True, home=False, step_end="out")
        save_session({})
        record.event("put_down", handle=h.to_json())
    return dict(put_down=("home" in run or "release" in run), step_end=run[-1])


def home(robot, arm: Arm) -> None:
    arm.travel(captured("home"), "home")


def recover(robot, arm: Arm, say: Callable[[str], None] | None = None) -> None:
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
            if say is not None:
                say("Moving back from your face")
            back_off(arm, Te, Re, float(cfg.delivery.retract.back_off_mps), "back to drink_deliver", say=say)
        return
    last, _ = _held(s)
    if last is not None:
        T0, _ = arm.tool()
        x = last.R.T @ (T0 - last.p)                     # the tool in the handle's frame
        if abs(x[1]) < 0.06 and -0.05 < x[0] < 0.30 and 0.0 < x[2] < 0.12:   # (in front of the handle, closer than pre)
            if say is not None:
                say("Backing away from the handle")
            out_of_handle(arm, last, down=False)
