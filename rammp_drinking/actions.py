"""Drinking's actions, on rammp_feeding's guarded arm (rammp_feeding.arm.Arm, holding a Gripper or a Mug) and its
delivery. `grip(position, speed, force)` commands the gripper (0 open .. 1 closed) and returns where the fingers stopped
(None: not served); `step(name, fraction, message)` reports each stage.

  pick_up   the fingers closed; a planned path to the computed look (or drink_gaze); the handle and its opening found
            (handle.find, kept in the session); a continuous arm shape above the handle, planned path above it, straight
            down in front of it, into the opening (under grasp.insert_guard_n) and up under its top; the fingers opened
            slowly (stopped by the handle -> held; opened fully or creeping -> closed, backed out, error); straight up
            with the cup; planned path round the base the short way to drink_hold (HOLD_LEVEL).
  give_sip  a planned path to drink_deliver round the base the short way, carrying the cup; rammp_feeding's
            presentation (a face, an open mouth, the mouth measured once as it opens, one straight move to
            delivery.stop_m short of it); the cup held there drinking.sip_s (under sip_guard / sensitive contact); back
            straight to drink_deliver and retraced to drink_hold (Arm.retrace; planned path where it cannot).
  put_down  the lift's path retraced to where the cup was lifted; straight down to where it stood (drinking.set_down:
            stopped when the table takes the cup); fingers closed; out_of_handle; paths retraced, then home.
  recover   after an action stopped mid-way: at the user, straight back to drink_deliver; empty fingers at the session's
            handle, straight back out in front of it and up.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np

from rammp_drinking import vessel
from rammp_drinking.ui_text import at as raised_by  # (a failure's source: the failure panel's Source line)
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


def find(robot, arm: Arm, out: Path | None = None, **kw) -> Handle:
    """The vessel's grip frame from the wrist camera where the arm is (vessel.find: the cup's handle, or the can)."""
    return vessel.find(robot, arm, out, **kw)


def _can():
    from rammp_drinking import can
    return can


def _links() -> bool:
    """Straight moves check the gripper's and the wrist's own links against our boxes (the fork's stand, the user)
    while the can is handled: its ways in pass beside the stand (Arm.check_world, links)."""
    return vessel.is_can()


def _can_centre_on() -> bool:
    """drinking.can.centre_check.use: the can measured again from in front of it (can.centre)."""
    return bool((vessel.C().get("centre_check", None) or {}).get("use", True))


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


def no_cup(pos: float) -> bool:
    """The fingers at pos (0 open .. 1 closed) with no cup between them. The can: short of half the way to touching
    it (open). The mug: open, or closed past its handle."""
    if vessel.is_can():
        from rammp_drinking import can
        C = vessel.C()
        return pos < 0.5 * can.position_for(2 * float(C.radius_m)) or \
            pos > can.target() + float(C.grip.limit_band) + 0.02
    return pos < 0.15 or pos > float(D().grasp.gripper_closed) - 0.04


def drop_stale_hold(read: Callable[[], float | None] | None, where: str) -> bool:
    """The session holding a cup the fingers no longer hold (taken out by hand, the fingers opened from the arm's
    panel): the session cleared to empty -- True. Not holding, no position served, or a cup between the fingers:
    False."""
    s = dict(session())
    if not s.get("holding"):
        return False
    at = None if read is None else read()
    if at is None or not no_cup(float(at)):
        return False
    log.info("    no cup in the fingers %s (at %.3f): the session cleared to empty", where, float(at))
    record.event("stale_hold_cleared", where=where, at=float(at))
    s.update(holding=False, t=time.time())
    s.pop("measured", None)
    save_session(s)
    return True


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
        arm.straight(*P["inside_bottom"], float(G.approach_mps), "down in the handle", inside=("cup",),
                     torque_stop=False, links=_links())
    from rammp_drinking.pick_checks import fast
    arm.straight(*P["pre"], fast(G, "approach_fast_mps") or float(G.approach_mps), "back out of the handle",
                 inside=("cup",), torque_stop=False, links=_links())   # (the fingers closed: approach_fast_mps)
    if at_pre is not None:
        at_pre()
    arm.straight(P["pre"][0] + np.array([0.0, 0.0, float(G.rise_m)]), P["pre"][1], float(G.lift_mps), "up from the cup",
                 inside=("cup",), links=_links())


GAZE_FALLBACK_SAID = "No tracked position for the cup you tapped: looking at the cup's usual place"
OWN_BOXES = ("fork_standing", "fork_stand", "table", "cup")   # (our own boxes a start may lie in: rise_off_own)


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


def _to_gaze(robot, arm: Arm, step: Step | None = None) -> dict:
    """Move arm to look at the cup: computed from the tapped cup when gaze_from_selection is on and the tracker places
    it (gaze.plan), or the captured drink_gaze only when there is no tracked position at all (or gaze_from_selection is
    off). -> session record of the chosen look."""
    from rammp_drinking import gaze
    tracker = False
    if gaze.on():
        g = gaze.plan(robot, arm)
        if "refuse" in g:
            raise raised_by("engine_check", MoveError)("REFUSED, nothing moved: %s" % g["refuse"])
        if "q" in g:
            _travel(arm, g["q"], "to look at the tapped cup", pose=True)
            return dict(source="selection", instance_id=g["cup"]["instance_id"], cup_xy=g["cup"]["xy"],
                        aim=g["aim"], tracked=g["cup"].get("source", "tap"))
        why = g["none"]
        tracker = "cup" not in g and not why.startswith(("no selection kept", "no object tapped"))
        if "cup" in g:
            raise raised_by("engine_check", MoveError)(
                "REFUSED, nothing moved: no view of the tapped cup the arm can reach (%s) "
                "-- Move the cup nearer the front of the arm." % why)
    else:
        why = "drinking.gaze_from_selection.use false"
        tapped = gaze.tapped()
        log.info("  the look at the cup: the captured drink_gaze -- %s%s", why,
                 "" if not tapped else " (the tapped %s not looked up)" % tapped)
        record.event("gaze_source", source="captured", why=why, tapped=tapped)
    if step is not None:
        step("gaze", 0.06, GAZE_FALLBACK_SAID)
    _travel(arm, captured("drink_gaze"), "to drink_gaze", pose=True)
    return dict(source="captured", why=why, **({"tracker_none": True} if tracker else {}))


def _scan_on() -> bool:
    """drinking.can.scan.use, with drink_scan captured (the can only: the handle needs the close look)."""
    from rammp_feeding.config import state_dir
    sc = (vessel.C().get("scan", None) or {}) if vessel.is_can() else {}
    return bool(sc.get("use", False)) and (state_dir() / "drink_scan.json").exists()


def _to_scan(robot, arm: Arm, step: Step) -> dict | None:
    """The look over the whole table (drink_scan): planned to its captured joints (that arm shape, each continuous
    joint the short way), and where the planner refuses them (the shape now in its world's way), to their tool pose in
    the shape it picks -- the camera's view is what matters. Either is Arm.travel's path: the short way round the base,
    no joint swept past max_joint_travel_deg. -> the session's record of the look (source scan; the tapped cup's
    tracked place where the tracker has one: the can nearest it is taken), or None where the planner refuses both
    (then the look at the tapped cup)."""
    from rammp_drinking import gaze
    step("gaze", 0.06, "Looking over the table")
    q = captured("drink_scan")
    try:
        _travel(arm, q, "to look over the table")
    except PlanError as e:                                   # (refused before anything moved)
        log.info("  the look over the table in its captured arm shape refused (%s): planned to its view instead", e)
        try:
            _travel(arm, q, "to look over the table", pose=True)
        except PlanError as e2:
            log.info("  the look over the table refused by the planner (%s): the look at the tapped cup instead", e2)
            record.event("gaze_source", source="scan_refused", why=str(e2)[:300])
            return None
    got = gaze.locate(robot)
    g = dict(source="scan")
    if "xy" in got:
        g.update(cup_xy=[float(v) for v in got["xy"]], instance_id=got.get("instance_id"))
    log.info("  the look over the table: the can %s", "nearest the tapped %s's tracked place (%.3f, %.3f)" % (
        got.get("instance_id"), *got["xy"]) if "xy" in got else "SAM3 is surest of (no tracked place: %s)" % got["none"])
    record.event("gaze_source", source="scan", cup=got if "xy" in got else None)
    return g


def _look_dir(out: Path | None, n: int, name: str) -> Path | None:
    """Each look's frames, depth and SAM3 masks in their own folder of the pick's record (a retry's too)."""
    if out is None:
        return None
    d = Path(out) / ("%s_look%d_%s" % (time.strftime("%H%M%S"), n, name))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _recentre_if_clipped(robot, arm: Arm, h: Handle, step: Step, out: Path | None, n: int) -> Handle:
    """When the initial handle detection was clipped at the image border or very far (>0.65 m), recenter once
    using gaze.joints(arm, h.p) so the full handle sits cleanly inside the frame. Fine square-on centering is
    performed right at PRE by _recalibrate_at_pre() via a small local wrist pitch (no cuRobo replan)."""
    from rammp_drinking import gaze
    v = getattr(h, "_view", None)
    clipped = bool(getattr(v, "clipped", False))
    dist_m = float(getattr(v, "cam_dist_m", 0.0) or 0.0)
    if not (clipped or dist_m > 0.65):
        return h
    q, how = gaze.joints(arm, h.p)
    if q is None:
        return h
    why = "clipped at the image edge" if clipped else "seen from %.0f mm away" % (1000 * dist_m)
    log.info("  recentering gaze on handle (%s): moving to %s", why, how)
    step("find", 0.24, "Centering on the cup's handle")
    try:
        _travel(arm, q, "to recenter on the handle", pose=True)
        h2 = find(robot, arm, _look_dir(out, n + 1, "recentre"))
        shift_mm = 1000.0 * float(np.linalg.norm(h2.p - h.p))
        if shift_mm > 80.0:
            log.warning("  recentered handle jumped %.0f mm (too far): keeping initial reading", shift_mm)
            return h
        dp_h = 1000.0 * ((h2.p - h.p) @ h.R)
        log.info("  recentered handle at (%.3f %.3f %.3f) (shift %.1f mm: up %+.1f, left %+.1f, out %+.1f mm)",
                 *h2.p, shift_mm, dp_h[0], dp_h[1], dp_h[2])
        return h2
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "Cancelled":
            raise
        log.info("  gaze recenter failed (%s): keeping initial reading", e)
        return h


def _pre_recal_pose(arm: Arm, h: Handle, P: dict, q_pre) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Solve a small local downward wrist-pitch look pose right from PRE so the wrist camera views the entire handle
    dead square-on (0 deg oblique) at ~28 cm without calling cuRobo."""
    from scipy.spatial.transform import Rotation
    PR = D().handle.get("pre_recal", None) or {}
    back_m = float(PR.get("back_m", 0.04))
    up_m = float(PR.get("up_m", 0.02))
    pitch_deg = float(PR.get("pitch_deg", 18.0))
    max_step_deg = float(PR.get("max_step_deg", 45.0))
    T_pre, R_pre = np.asarray(P["pre"][0], float), np.asarray(P["pre"][1], float)
    candidates = [
        (back_m, up_m, pitch_deg),
        (0.0, 0.0, pitch_deg),
        (back_m + 0.02, up_m + 0.02, pitch_deg + 2.0),
    ]
    for bm, um, pd in candidates:
        T_look = T_pre + h.R[:, 2] * float(bm) + np.array([0.0, 0.0, float(um)])
        R_look = R_pre @ Rotation.from_euler("x", np.radians(float(pd))).as_matrix()
        q_look = arm.ik(T_look, R_look, q_pre)
        if q_look is None:
            continue
        step_d = float(max_step(q_look, q_pre))
        if step_d > max_step_deg:
            continue
        path, _, _ = arm.line(q_pre, T_look, R_look, 0.01)
        if path is None or len(path) < 2:
            continue
        return T_look, R_look, "back %.0f cm, up %.0f cm, pitch +%.0f deg (%.1f deg step)" % (
            100 * bm, 100 * um, pd, step_d)
    return None


def _recalibrate_at_pre(robot, arm: Arm, h: Handle, tz: float, P: dict, s: dict, step: Step,
                        out: Path | None, on_handle: Callable | None = None) -> tuple[Handle, float, dict]:
    """Square-on close-up recalibration right at PRE before insertion: pitches wrist down slightly via local
    arm.straight(), re-detects the handle at ~28 cm / 0 deg oblique, updates (h, tz, P), and levels back to the
    refined PRE. Any failure falls back cleanly to original (h, tz, P)."""
    G = D().grasp
    PR = D().handle.get("pre_recal", None) or {}
    q_pre = arm.q()
    sol = _pre_recal_pose(arm, h, P, q_pre)
    if sol is None:
        log.info("  PRE close-up recalibration: no local wrist-pitch IK from PRE -- keeping initial reading")
        return h, tz, P
    T_look, R_look, how = sol
    moved = False
    try:
        step("grasp", 0.46, "Checking handle alignment close-up")
        log.info("  PRE close-up recalibration: %s", how)
        arm.straight(T_look, R_look, float(G.lift_mps), "look close at the handle", inside=("cup",))
        moved = True
        n_dep = int(PR.get("depth_frames", 6))
        pre_finder = str(PR.get("finder", "sam3_model"))
        h2 = find(robot, arm, _look_dir(out, 99, "pre_recal"), depth_frames=n_dep,
                  fixed_R=h.R, finder_override=pre_finder)
        shift_m = float(np.linalg.norm(h2.p - h.p))
        max_shift = float(PR.get("max_shift_m", 0.06))
        yaw_dot = float(np.clip(float(h2.R[:2, 2] @ h.R[:2, 2]), -1.0, 1.0))
        yaw_diff_deg = float(np.degrees(np.arccos(yaw_dot)))
        max_yaw = float(PR.get("max_yaw_deg", 25.0))
        if shift_m > max_shift or yaw_diff_deg > max_yaw:
            log.warning("  PRE recalibration rejected (shift %.1f mm > %.0f or yaw %.1f deg > %.0f): keeping initial",
                        1000 * shift_m, 1000 * max_shift, yaw_diff_deg, max_yaw)
            arm.straight(*P["pre"], float(G.lift_mps), "back in front of the handle", inside=("cup",))
            return h, tz, P
        # Preserve the clean gaze orientation h.R so close-range (~28 cm) stereo noise cannot skew insertion yaw.
        h2 = Handle(h2.p, h.R.copy(), h2.points, h2.score, h2.size_m)
        tz2 = table_z(h2)
        P2 = grasp_poses(h2)
        q_pre2 = arm.ik(*P2["pre"], q_pre)
        if q_pre2 is None or arm.line(q_pre2, *P2["inside_bottom"], 0.01)[0] is None:
            log.warning("  PRE recalibration refined pose out of local IK: keeping initial reading")
            arm.straight(*P["pre"], float(G.lift_mps), "back in front of the handle", inside=("cup",))
            return h, tz, P
        dp_h = 1000.0 * ((h2.p - h.p) @ h.R)
        log.info("  PRE recalibrated handle at (%.3f %.3f %.3f) (shift %.1f mm: up %+.1f, left %+.1f, out %+.1f mm; yaw %.1f deg)",
                 *h2.p, 1000 * shift_m, dp_h[0], dp_h[1], dp_h[2], yaw_diff_deg)
        record.event("pre_recal", shift_mm=round(1000 * shift_m, 1), yaw_diff_deg=round(yaw_diff_deg, 1),
                     dp_handle_mm=[round(float(v), 1) for v in dp_h], handle=h2.to_json())
        arm.hold(Gripper(tz2, h2))
        arm.straight(*P2["pre"], float(G.lift_mps), "align with the handle", inside=("cup",))
        s.update(handle=h2.to_json(), table_z=tz2)
        save_session(s)
        _save_last_cup(h2, tz2, holding=False)
        if on_handle is not None:
            on_handle(h2)
        return h2, tz2, P2
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "Cancelled":
            raise
        log.info("  PRE close-up recalibration failed (%s): returning to initial PRE", e)
        if moved:
            arm.straight(*P["pre"], float(G.lift_mps), "back in front of the handle", inside=("cup",))
        return h, tz, P


def _find_handle(robot, arm: Arm, s: dict, step: Step, out: Path | None) -> Handle:
    """The handle from the look the arm is at; from a computed look and not found: more looks round the tracked cup
    (gaze.retry_looks: re-centred on the cup's body, higher, either side, then drink_gaze fallback; each a planned move,
    said on the screen). If a detected handle is clipped at the image border, re-centers once for a clean full-frame fit."""
    from rammp_drinking import gaze
    g = s.get("gaze") or {}
    misses = []
    if g.get("source") == "scan":
        try:
            return find(robot, arm, _look_dir(out, 0, "scan"), near_xy=g.get("cup_xy"))
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "Cancelled":
                raise
            log.info("  no can from the look over the table (%s): the look at the tapped cup", e)
            record.event("gaze_retry", look="scan", why=str(e)[:300])
            step("find", 0.15, "Looking closer for the can")
            g = _to_gaze(robot, arm, step)
            s["gaze"], s["to_gaze"] = g, arm.last_run
            save_session(s)
    try:
        h = find(robot, arm, _look_dir(out, 1, "computed" if g.get("source") == "selection" else "drink_gaze"))
        return _recentre_if_clipped(robot, arm, h, step, out, 1)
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
        return _recentre_if_clipped(robot, arm, h, step, out, n)
    where = "(%s at (%.3f, %.3f))" % (g.get("instance_id"), *(g.get("cup_xy") or (float("nan"), float("nan"))))
    record.event("gaze_source", source="none", why="no handle from %d view(s) round the tapped cup: %s"
                 % (n, "; ".join(misses)))
    raise raised_by("camera", RuntimeError)(
        "no handle seen from %d views round the tapped cup %s; the arm stays by the cup: %s"
        % (n, where, "; ".join(misses)))


def _align_before_insert(robot, arm: Arm, h: Handle, tz: float, P: dict, s: dict, step: Step,
                         align_check: Callable, on_handle: Callable | None = None) -> tuple[Handle, dict, bool]:
    """Advance the closed fingertips just outside the handle plane (fingertip_m + gap_m) and let the user inspect
    the live wrist-camera crosshair and nudge Left / Right in step_m (3 mm) increments before final insertion."""
    from rammp_drinking import pick_checks
    G = D().grasp
    AC = G.get("align_check", None) or {}
    ft = float(G.get("fingertip_m", 0.048) or 0.048)
    gap_m = float(AC.get("gap_m", 0.015))
    step_m = float(AC.get("step_m", 0.003))
    max_off = float(AC.get("max_offset_m", 0.030))
    timeout_s = float(AC.get("timeout_s", 120.0))
    in_m = np.asarray(G.inside_bottom_m, float)
    pre_m = np.asarray(G.pre_m, float)
    z_check = float(np.clip(ft + gap_m, float(in_m[2]) + 0.005, float(pre_m[2])))

    def _check_pose(hh: Handle, PP: dict) -> tuple[np.ndarray, np.ndarray]:
        return hh.p + hh.R @ np.array([float(in_m[0]), float(in_m[1]), z_check]), np.asarray(PP["inside_bottom"][1], float)

    T_chk, R_chk = _check_pose(h, P)
    step("grasp", 0.48, "Moving close to the handle for alignment check")
    arm.straight(T_chk, R_chk, pick_checks.fast(G, "approach_fast_mps"), "just outside the handle", inside=("cup",))

    total_off = 0.0
    while True:
        choice = align_check(1000.0 * total_off, gap_m, timeout_s)
        if choice not in ("left", "right"):
            log.info("  alignment check confirmed (%s, total shift %+.1f mm): inserting", choice or "insert", 1000.0 * total_off)
            record.event("align_check_done", choice=str(choice or "insert"), offset_mm=round(1000.0 * total_off, 1))
            return h, P, True
        delta = +step_m if choice == "left" else -step_m
        if abs(total_off + delta) > max_off + 1e-6:
            log.warning("  alignment nudge %s refused: at %.0f mm limit", choice, 1000.0 * max_off)
            continue
        h_new = Handle(h.p + delta * h.R[:, 1], h.R.copy(), h.points, h.score, h.size_m)
        P_new = grasp_poses(h_new)
        T_new, R_new = _check_pose(h_new, P_new)
        q_now = arm.q()
        q_chk = arm.ik(T_new, R_new, q_now)
        if q_chk is None or arm.line(q_chk, *P_new["inside_bottom"], 0.01)[0] is None:
            log.warning("  alignment nudge %s out of local IK: staying at %+.1f mm", choice, 1000.0 * total_off)
            continue
        arm.straight(T_new, R_new, min(0.04, float(G.approach_mps) * 1.5), "nudge %s 3 mm" % choice, inside=("cup",))
        h, P = h_new, P_new
        total_off += delta
        arm.hold(Gripper(tz, h))
        s.update(handle=h.to_json())
        save_session(s)
        _save_last_cup(h, tz, holding=False)
        if on_handle is not None:
            on_handle(h)
        log.info("  alignment nudge %s %.1f mm -> total %+.1f mm", choice, 1000.0 * abs(delta), 1000.0 * total_off)
        record.event("align_nudge", direction=choice, step_mm=round(1000.0 * abs(delta), 1),
                     total_offset_mm=round(1000.0 * total_off, 1))


class DirectMiss(MoveError):
    """The meal's direct path given up where the arm is clear of the can, the fingers closed and empty (no way in from
    the meal's place, nothing moved; or the close look from in front of it did not place the can within
    drinking.meal_direct.max_off_m, the arm moved up out of the way): today's search follows."""


def pick_up(robot, arm: Arm, grip: Callable[[float], None], step: Step = _no_step, out: Path | None = None,
            start_at: str = "", stop_after: str = "", on_handle: Callable | None = None,
            align_check: Callable | None = None, direct: dict | None = None) -> dict:
    """The pick (module docstring). direct: the meal's drink (meal_direct.validate) -- from where the arm is straight
    above in front of it, no look from afar, the close look at pre held to drinking.meal_direct.max_off_m; given up
    (DirectMiss, the arm clear of the can): the pick as without it, from where the arm is."""
    run = _slice(PICK_STEPS, start_at, stop_after)
    if direct is None or not vessel.is_can() or "gaze" not in run or "find" not in run:
        return _pick_up(robot, arm, grip, step, out, start_at, stop_after, on_handle, align_check)
    try:
        return _pick_up(robot, arm, grip, step, out, start_at, stop_after, on_handle, align_check, direct=direct)
    except DirectMiss as e:
        log.info("  the meal's direct way to the can given up (%s): looking for it as without the meal's place", e)
        record.event("meal_direct", used=False, stage="given_up", why=str(e)[:500])
        step("find", 0.15, "Looking over the table for the can")
        return _pick_up(robot, arm, grip, step, out, start_at, stop_after, on_handle, align_check)


def _meal_way_in(arm: Arm, direct: dict, step: Step) -> tuple[dict, Handle]:
    """The meal's can: its grip and way in from where the arm is (meal_direct.way_in), nothing moved -> (the session's
    gaze record, source meal; the grip). No way in: DirectMiss."""
    from rammp_drinking import meal_direct
    step("gaze", 0.06, "Going to the can")
    h, how = meal_direct.way_in(arm, direct)
    if h is None:
        raise DirectMiss("no way in from the meal's place (%.3f, %.3f): %s" % (*direct["xy"], how))
    log.info("  the can from the meal's look at (%.3f %.3f) (%s %s, %.0f s old), its grip %.0f mm over the table "
             "(z %.3f); %s", *direct["xy"], direct.get("label") or "a drink", direct.get("instance_id") or "",
             float(direct.get("age_s") or 0.0), 1000 * (h.p[2] - float(direct["table_z"])), h.p[2], how)
    record.event("meal_direct", used=True, stage="way_in", xy=direct["xy"], grip=[float(v) for v in h.p],
                 age_s=direct.get("age_s"), label=direct.get("label"), instance_id=direct.get("instance_id"),
                 measured=h.measured, how=how)
    return dict(source="meal", cup_xy=list(direct["xy"]), instance_id=direct.get("instance_id") or None), h


def _pick_up(robot, arm: Arm, grip: Callable[[float], None], step: Step = _no_step, out: Path | None = None,
             start_at: str = "", stop_after: str = "", on_handle: Callable | None = None,
             align_check: Callable | None = None, direct: dict | None = None) -> dict:
    G = vessel.G()
    can = vessel.is_can()
    run = _slice(PICK_STEPS, start_at, stop_after)
    s = dict(session())
    if "gaze" in run and s.get("holding"):
        raise raised_by("held_record", MoveError)("the gripper already holds the cup -- put it down first")
    if not s.get("holding"):
        arm.hold(Gripper())
    h_direct = None
    if "gaze" in run:
        step("gaze", 0.05, "Looking for the can" if can else "Looking for the cup")
        s.pop("measured", None)                              # (new pick: never carry a prior vessel's height into gaze)
        save_session(s)
        grip(float(G.gripper_closed))
        if direct is not None:                               # (the meal's can: no look from afar, nothing moved yet)
            s["gaze"], h_direct = _meal_way_in(arm, direct, step)
            s["to_gaze"] = None
        else:
            s["gaze"] = (_to_scan(robot, arm, step) if _scan_on() else None) or _to_gaze(robot, arm, step)
            s["to_gaze"] = arm.last_run
        save_session(s)
    if "find" in run:
        step("find", 0.2, "Finding the can" if can else "Finding the cup's handle")
        h = h_direct if h_direct is not None else _find_handle(robot, arm, s, step, out)
        from rammp_drinking import gaze
        gaze.found(h, s.get("gaze") or {})
        if on_handle is not None:
            on_handle(h)
        tz = table_z(h)
        s.update(holding=False, vessel=vessel.kind(), handle=h.to_json(), table_z=tz,
                 measured=getattr(h, "measured", None))
        save_session(s)
        _save_last_cup(h, tz, holding=False)   # (recover: out of this handle after a stop; also enables step-by-step resume)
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
        step("grasp", 0.30, "Moving in front of the can" if can else "Moving in front of the handle")
        q_known = _can().above_for(h, tz) if can else None   # (the can: the shape its way in was chosen with)
        if q_known is not None:
            q_pre, h_use, P_use, yaw_off = q_known, h, P, 0.0
            log.info("    the arm's shape above the can: the one its way in was chosen with")
        else:
            q_pre, h_use, P_use, yaw_off = _arm_shape_for_handle(arm, P, h)
        if yaw_off != 0.0:
            h, P = h_use, P_use
            arm.hold(Gripper(tz, h))
            if "lift" in run and not s.get("holding") and ("in" in run or "find" in run):
                lift_clear(arm, h, tz)
            s.update(handle=h.to_json())
            save_session(s)
            _save_last_cup(h, tz, holding=False)
            if on_handle is not None:
                on_handle(h)
        try:
            try:
                arm.travel(q_pre, "above in front of the handle")
            except PlanError as e:                           # (start inside cup/table/stand: rise, or fall back to pose)
                if rise_off_cup(arm, e) or rise_off_own(arm, e):
                    try:
                        arm.travel(q_pre, "above in front of the handle")
                    except PlanError:
                        arm.travel(q_pre, "above in front of the handle", pose=True)
                else:
                    log.info("    above in front of the handle (%s): planning to its tool pose instead", e)
                    arm.travel(q_pre, "above in front of the handle", pose=True)
        except PlanError as e:                               # (refused before it moved: the meal's way given up)
            if h_direct is None:
                raise
            raise DirectMiss("the planner refused the way from here to above in front of the can: %s" % e) from e
        # If we moved to a low close-up square look before `above`, don't retrace `to_pre` back down in front of the
        # cup during put_down's `home` step: plan cleanly from high `above` straight to `home`.
        s["to_pre"] = None if getattr(h, "_recalibrated", False) else arm.last_run
        save_session(s)
    if "pre" in run:
        step("grasp", 0.42, "Lining up with the can" if can else "Lining up with the handle")
        arm.straight(*P["pre"], float(G.lift_mps), "down in front of the handle", inside=("cup",), links=_links())
        if can:
            if h_direct is not None:                         # (the meal's place: seen from here, within max_off_m, or
                from rammp_drinking import meal_direct       # up out of the way and today's search -- never in blind)
                h2 = _can().centre(robot, arm, h, s, out, step=step, max_m=meal_direct.settings()["max_off_m"],
                                   required=True, refuse=DirectMiss)
            elif _can_centre_on():
                h2 = _can().centre(robot, arm, h, s, out, step=step)
            else:
                h2 = h
            if h2 is not h:
                h, P = h2, grasp_poses(h2)
                if on_handle is not None:
                    on_handle(h2)
                s.update(handle=h2.to_json(), table_z=tz)
                save_session(s)
                _save_last_cup(h2, tz, holding=False)
        elif "in" in run and bool((D().handle.get("pre_recal", None) or {}).get("use", True)):
            h, tz, P = _recalibrate_at_pre(robot, arm, h, tz, P, s, step, out, on_handle=on_handle)
    if "in" in run:
        from_check = False
        if can:
            step("grasp", 0.52, "Reaching around the can")
            cg = vessel.C().grip
            grip(float(cg.open), float(cg.speed), float(cg.force))
            _insert(robot, arm, h, P, grip=grip)
        else:
            if align_check is not None:
                h, P, from_check = _align_before_insert(robot, arm, h, tz, P, s, step, align_check, on_handle=on_handle)
            step("grasp", 0.52, "Reaching into the handle")
            _insert(robot, arm, h, P, skip_fast=from_check)
    if "top" in run and not can:
        arm.straight(*P["inside_top"], float(G.approach_mps), "up against the handle", inside=("cup",),
                     torque_stop=False)
    if "hold" in run and can:
        step("grasp", 0.62, "Gripping the can")
        at, at_limit = _can().squeeze(robot, arm, h, grip)
        s.update(holding=True, vessel="can", handle=h.to_json(), table_z=tz, t=time.time(), held_at=at,
                 held_open=False, held_at_limit=bool(at_limit))
        save_session(s)
        _save_last_cup(h, tz, holding=True)
    elif "hold" in run:
        step("grasp", 0.62, "Gripping the handle")
        at = _open_in_handle(robot, arm, h, grip)
        s.update(holding=True, vessel="mug", handle=h.to_json(), table_z=tz, t=time.time(), held_at=at)
        save_session(s)                                      # (held from here: a later stop puts it down from here on)
        _save_last_cup(h, tz, holding=True)
    if "lift" in run:
        step("grasp", 0.74, "Lifting the can" if can else "Lifting the cup")
        arm.hold(Mug(h, tz, kin=arm.kin))
        try:
            arm.straight(*P["lifted"], float(G.lift_mps), "lift the cup", inside=("table",), carrying=True,
                         torque_stop=False, links=_links())
        except MoveError as e:
            if "not moving" not in str(e):                   # (refused before it moved: the cup still stands)
                raise
            let_go_in_place(arm, h, tz, grip, s, e)
        s["lifted_joints"] = [float(v) for v in arm.q()]
        save_session(s)
        check_held(getattr(grip, "position", None), "at the end of the lift", s)
    if "carry" in run:
        arm.hold(Mug(h, tz, kin=arm.kin))
        step("hold", 0.85, "Bringing the can to ready position" if can else "Bringing the cup to ready position")
        if "lift" not in run:                                # (resumed at the carry: the lift's check here)
            check_held(getattr(grip, "position", None), "before the carry", s)
        carry(arm, captured("drink_hold"), "to drink_hold", short_way=True)
        s["to_hold"] = arm.last_run
        save_session(s)
        record.event("picked_up", vessel=vessel.kind(), handle=h.to_json(), table_z=tz)
    return dict(holding=bool(s.get("holding")), vessel=vessel.kind(), step_end=run[-1],
                cup_xyz_m=[round(float(v), 3) for v in h.p])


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
    arm.straight(Tl, Rl, float(D().grasp.lift_mps), "up to over where the cup stood", inside=("table",), carrying=True,
                 torque_stop=False, links=_links())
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
    back to gripper_closed (or opened for a can), the session no longer holding it, the empty fingers backed out and up
    -- and the refusal raised with which way to move the cup."""
    G = vessel.G()
    log.warning("    the lift was refused before it moved (%s): letting go of the cup where it stands", e)
    grip(vessel.release_position())
    s.update(holding=False, t=time.time())
    s.pop("lifted_joints", None)
    save_session(s)
    record.event("lift_refused_let_go", why=str(e)[:300])
    arm.hold(Gripper(tz, h))
    out_of_handle(arm, h, down=not vessel.is_can())
    if vessel.is_can():
        grip(float(G.gripper_closed))
    raise raised_by("engine_check", MoveError)("%s -- the cup let go where it stands and the fingers backed out of its handle. %s"
                    % (e, _away_from_stand(h, 0.03)))


def level_where_it_is(arm: Arm, goal) -> None:
    """A level carry starting tilted from goal's tilt (the arm moved from its panel while it held the cup): the
    planner's HOLD_LEVEL keeps one tilt from start to goal and refuses the two apart. So the cup is first turned
    upright where it stands, to goal's tilt, its spin about the vertical kept: a turn about the tool point, checked
    against the world (the arm's links too for the can), at drinking.level_first_dps. Within drinking.level_first_deg
    of it: nothing to do."""
    from rammp_feeding.geometry import rodrigues
    T, R = arm.tool()
    _, Rg = arm.tool(goal)
    ez = np.array([0.0, 0.0, 1.0])
    u, ug = R.T @ ez, Rg.T @ ez                              # (the vertical in the tool's frame: its tilt, spin-free)
    off = math.degrees(math.acos(float(np.clip(u @ ug, -1.0, 1.0))))
    if off <= float(D().get("level_first_deg", 1.0)):
        return
    w = np.cross(ug, u)
    Rn = R @ rodrigues(w / float(np.linalg.norm(w)) * math.atan2(float(np.linalg.norm(w)), float(ug @ u)))
    label = "level the cup where it is"
    log.info("    %-28s %.1f deg off the carry's tilt: turned upright first", label, off)
    record.event("level_first", off_deg=round(off, 2))
    path, err, _ = arm.line(arm.q(), T, Rn)
    if path is None:
        raise MoveError("%s: %s -- not moving" % (label, err))
    if len(path) > 1:
        arm.check_world(path, label, carrying=True, links=_links())
        arm.run(path, label, dps=float(D().get("level_first_dps", 15.0)), carrying=True)


def carry(arm: Arm, goal, label: str, **kw) -> list:
    """arm.travel carrying the cup, level (our carried-cup check runs on every path), from goal's tilt."""
    level_where_it_is(arm, goal)
    return arm.travel(goal, label, carrying=True, level=True, **kw)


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
    Drinking defaults to wait_open=True, pre_approach_wait_s=0.0, stop_m=0.15, aim_dz_m=-0.03, sip_s=5.0.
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
    from rammp_feeding.deliver import _load_mouth, approach, observe_mouth, wait_before_approach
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

    def taken_back(e: Exception) -> None:
        """The cup back to drink_hold after e at the user (the look, the wait, the approach, the sip), whatever e is:
        a camera or driver error (RobotError) or any other fault leaves the cup in front of the face as a MoveError
        does, so it is taken back all the same. Not a Stop (Cancelled): the arm stays where it stopped. The take-back
        failing too: MoveError "<e>; then taking it back: <why>" (the engine's _back_at_hold reads it)."""
        if type(e).__name__ == "Cancelled" or "back" not in run:
            return
        if not isinstance(e, MoveError):
            log.warning("    %s: %s at the user -- taking the drink back all the same", type(e).__name__, e)
        step("back", 0.85, "Taking the drink back")
        try:
            back(robot, arm, way, say=say_back)
        except Exception as e2:  # noqa: BLE001  (a Stop during the take-back: the Stop)
            if type(e2).__name__ == "Cancelled":
                raise
            raise MoveError("%s; then taking it back: %s" % (e, e2)) from e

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
            rc, mouth = observe_mouth(robot, arm, face, out, use_wait_open, open_timeout_s,
                                      save_global=("approach" not in run))
        except Exception as e:  # noqa: BLE001  (any failure here leaves the cup at the user: taken_back)
            taken_back(e)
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
        try:
            wait_before_approach(robot, wait_s)
        except Exception as e:  # noqa: BLE001
            taken_back(e)
            raise
    if "approach" in run:
        step("approach", 0.5, "Bringing the drink close to your mouth")
        if mouth is None:
            mouth = _load_mouth(out)
        if mouth is None:
            raise MoveError("no measured mouth yet -- run `rammp-drink sip --start-at look --stop-after look` first")
        try:
            check_held(fingers, "before the approach", s, then="not taken to the mouth")
            approach(arm, mouth)
        except Exception as e:  # noqa: BLE001  (any failure here leaves the cup at the user: taken_back)
            taken_back(e)
            raise
    sip_end = "timeout"
    if "sip" in run:
        step("sip", 0.6, "Holding the drink for a sip")
        try:
            sip_end = _sip(robot, arm, pressed=pressed)
        except Exception as e:  # noqa: BLE001  (any failure here leaves the cup at the user: taken_back)
            taken_back(e)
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
    (state_dir/last_mouth.json), when drinking.user_boxes.use and it is at most max_age_s old. If stale boxes overlap
    drink_deliver, ignore them and let the swing proceed so look() measures the current mouth afresh."""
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
                log.warning("    ignoring stale last_mouth.json (%.0f s old): %s overlaps drink_deliver by %.0f mm",
                            age, names[bi], -1000.0 * worst)
                scene.measured_mouth(None)
                return False
    return True


def _sip(robot, arm: Arm, pressed: Callable[[], str | None] | None = None) -> str:
    """Hold the cup at the mouth up to drinking.sip_s (or ended early by `pressed()` returning "done" / "not_now"),
    with sensitive contact thresholds and sip_guard active."""
    guard = None
    ended = "timeout"
    try:
        with force.contact_profile(robot, "the sip"):
            if sip_guarded():
                guard = sip_guard(arm)
            t_end = time.time() + float(D().sip_s)
            while time.time() < t_end:
                robot.check()
                if pressed is not None:
                    btn = pressed()
                    if btn in ("done", "not_now"):
                        ended = btn
                        log.info("    sip ended early by user button: %s", btn)
                        break
                why = guard(arm.q()) if guard is not None else None
                if why:
                    raise raised_by("force_guard", MoveError)("the sip STOPPED: %s -- taking the cup back" % why)
                time.sleep(0.05)
    finally:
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
    arm.straight(T + np.array([0.0, 0.0, rise]), R, float(D().grasp.lift_mps), "up, clear of the cup", inside=("cup",))
    record.event("rise_off_cup", risen_m=round(rise, 3), why=str(e)[:300])
    return True


def _save_last_cup(h: Handle | None, tz: float | None, holding: bool) -> None:
    """Persist last known cup XY in arm_mount frame (state_dir/last_cup.json) so rammp_feeding's cuRobo world
    always tracks the resting drink_cup as its 3rd table obstacle (and skips it while held)."""
    if h is None:
        return
    try:
        from rammp_feeding.config import state_dir
        bottom, _ = cup_axis(h)
        rec = {
            "cup_xy": [round(float(bottom[0]), 4), round(float(bottom[1]), 4)],
            "handle_xy": [round(float(h.p[0]), 4), round(float(h.p[1]), 4)],
            "table_z": None if tz is None else round(float(tz), 4),
            "holding": bool(holding),
            "t": time.time(),
        }
        (state_dir() / "last_cup.json").write_text(json.dumps(rec, indent=1))
    except Exception:  # noqa: BLE001
        pass


def _arm_shape_for_handle(arm: Arm, P, h: Handle | None = None) -> tuple[list[float], Handle | None, dict, float]:
    """Choose the arm shape above the handle with a continuous in-limit IK chain down, in, up, and lifted.
    Tries the exact handle normal (yaw_off = 0) first; for mug handles, if unreachable or razor-thin
    (< yaw_fallback_margin_deg), searches small horizontal approach yaws (up to +-20 deg around the handle centre)
    to clear J4 elbow fold limits on closer cup placements."""
    from rammp_drinking import gaze, pick_checks, reachability
    G = vessel.G()
    A = pick_checks.setting(G, "arm_shape")
    t0 = time.time()
    q_now = arm.q()
    c_xy = None if h is None else cup_axis(h)[0][:2]
    h_yaw = None if h is None else math.degrees(math.atan2(-float(h.R[1, 2]), -float(h.R[0, 2])))
    seeds = reachability.diverse_seeds(arm, q0=q_now, cup_xy=c_xy, yaw_deg=h_yaw)
    q, info = pick_checks.arm_shape(arm, P, float(G.rise_m), q_now, seeds, float(A["min_margin_deg"]),
                                    n_random=int(A["seeds"]), spread_deg=float(A["spread_deg"]))

    best_q, best_info, best_h, best_P, best_yaw = q, info, h, P, 0.0
    fb_margin = float(A.get("yaw_fallback_margin_deg", 4.0) or 0.0)
    yaws = tuple(float(y) for y in (A.get("approach_yaws_deg", None) or ()))
    need_yaw = (not vessel.is_can() and h is not None and bool(yaws)
                and (best_q is None or float(best_info.get("margin") or 0.0) < fb_margin))
    if need_yaw:
        target_margin = max(6.0, fb_margin)
        total_sols = int(info.get("solutions") or 0)
        for dy in yaws:
            R2 = gaze._rz(dy) @ h.R
            h2 = Handle(h.p.copy(), R2, h.points, h.score, h.size_m)
            if hasattr(h, "_view"):
                h2._view = h._view
            if hasattr(h, "_recalibrated"):
                h2._recalibrated = h._recalibrated
            P2 = grasp_poses(h2)
            yaw2 = math.degrees(math.atan2(-float(R2[1, 2]), -float(R2[0, 2])))
            seeds2 = reachability.diverse_seeds(arm, q0=q_now, cup_xy=c_xy, yaw_deg=yaw2)
            q2, info2 = pick_checks.arm_shape(arm, P2, float(G.rise_m), q_now, seeds2, float(A["min_margin_deg"]),
                                              n_random=int(A["seeds"]), spread_deg=float(A["spread_deg"]))
            total_sols += int(info2.get("solutions") or 0)
            if q2 is None:
                continue
            m2 = float(info2.get("margin") or 0.0)
            if best_q is None or m2 > float(best_info.get("margin") or -1.0):
                best_q, best_info, best_h, best_P, best_yaw = q2, info2, h2, P2, dy
            if m2 >= target_margin:
                break
        if best_q is None:
            best_info = dict(best_info, solutions=total_sols)

    record.event("arm_shape", seconds=round(time.time() - t0, 2), yaw_off_deg=round(best_yaw, 1), **best_info)
    if best_q is None:
        raise raised_by("engine_check", MoveError)(
            "in front of the handle is out of the arm's reach: no continuous arm shape from above the handle "
            "down, in and up (%d shapes tried) -- Move the cup nearer the front of the arm." % best_info["solutions"])
    if best_yaw != 0.0:
        log.info("    handle approach yaw adjusted %+.0f deg to clear joint limits (margin %.1f deg)",
                 best_yaw, best_info["margin"])
    log.info("    the arm's shape above the handle: %.1f deg from every joint limit all the way in and up%s, %.0f deg "
             "from the arm's own (%d of %d shapes tried, %.1f s)", best_info["margin"],
             "" if best_info["roomy"] else " (less than arm_shape.min_margin_deg %.0f: the roomiest)" % float(A["min_margin_deg"]),
             best_info["step_deg"], best_info["tried"], best_info["solutions"], time.time() - t0)
    return best_q, best_h, best_P, best_yaw


def _arm_shape(arm: Arm, P, h: Handle | None = None) -> list[float]:
    """Choose the arm shape above the handle with a continuous in-limit IK chain down, in, up, and lifted."""
    return _arm_shape_for_handle(arm, P, h)[0]


def _insert(robot, arm: Arm, h: Handle, P, skip_fast: bool = False, grip=None) -> None:
    """In front of the handle -> into it (inside_bottom), at approach_mps. drinking.grasp.insert_guard_n: under the
    arm driver's force estimate (force.ForceGuard), at most that back along the way in or across it (Snorlax at 0.010
    m/s: the estimate swings +-1 N, peaks 1.8 N in free air; 1.5 N false-trips; an empty cup tips near 1 N on a post,
    one with a can near 2.9 N) -- a hit stops there, backs straight out in front of the handle and up, MoveError.
    null: no guard (as before)."""
    from rammp_drinking import pick_checks
    G = vessel.G()
    lim = pick_checks.insert_guard_n(G)
    T, R = P["inside_bottom"]
    F = None if skip_fast else _fast_until(h, P)
    if F is not None:                                        # the free air at approach_fast_mps, unguarded by force
        arm.straight(F, R, pick_checks.fast(G, "approach_fast_mps"), "toward the handle", inside=("cup",), links=_links())
    if lim is None:
        arm.straight(T, R, float(G.approach_mps), "into the handle", inside=("cup",), torque_stop=False, links=_links())
        return
    g = force.ForceGuard(robot, "into the handle", axis=np.asarray(T, float) - arm.tool()[0], along_n=float(lim),
                         across_n=float(lim)).start()
    try:
        arm.straight(T, R, float(G.approach_mps), "into the handle", inside=("cup",), torque_stop=False, check=g,
                     links=_links())
    except MoveError as e:
        if g.hit is None:
            raise
        felt = g.hit["along_n"] if g.hit["kind"] == "along" else g.hit["across_n"]
        went = float(np.linalg.norm(arm.tool()[0] - P["pre"][0]))
        out_of_handle(arm, h, down=False)
        if grip is not None and vessel.is_can():
            grip(float(G.gripper_closed))
        raise raised_by("force_guard", MoveError)("the fingers met the handle on the way in: %.1f N %s %.0f mm in (at most %.1f, drinking.grasp."
                        "insert_guard_n) -- backed straight out and up; the cup may have moved" % (
                            felt, "back along the way in" if g.hit["kind"] == "along" else "across the way in",
                            1000 * went, float(lim))) from e
    finally:
        g.save()


def _open_in_handle(robot, arm: Arm, h: Handle, grip) -> float | None:
    """Open the fingers slowly inside the handle; fail and back out if still creeping (hold_settle) or opened fully."""
    G = D().grasp
    at = grip(float(G.gripper_open), float(G.open_speed), float(G.open_force))
    HS, now = G.get("hold_settle", None), getattr(grip, "position", None)
    if at is not None and now is not None and HS is not None and float(HS.window_s) > 0:
        from rammp_feeding.fork import settled_fingers
        first = at
        at, still = settled_fingers(now, float(HS.window_s), float(HS.band), float(HS.timeout_s))
        at = first if at is None else at
        if not still:
            grip(float(G.gripper_closed))
            out_of_handle(arm, h)
            raise raised_by("gripper", MoveError)(
                "missed the handle: the fingers still moving %.1f s after they first stopped (%.2f, now %.2f) "
                "-- the cup slipping off them; closed again and backed out"
                % (float(HS.timeout_s), first, at))
    if at is None:
        log.info("    the arm node serves no gripper position: the hold is not checked")
    elif at < float(G.gripper_open) + float(G.lock_margin):
        grip(float(G.gripper_closed))
        out_of_handle(arm, h)
        raise raised_by("gripper", MoveError)(
            "missed the handle: the fingers opened fully (%.2f) -- closed again and backed out" % at)
    else:
        log.info("    the fingers stopped at %.2f (open %.2f): the handle between them", at, float(G.gripper_open))
    return at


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
    zf = fast(G, "fingertip_m") + fast(G, "slow_within_m") + vessel.face_m()
    if not zi < zf < zp - 0.005:
        return None
    return pre + (ib - pre) * (zp - zf) / (zp - zi)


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
    off = None if ref is None else abs(float(at) - float(ref))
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


def _set_down(arm: Arm, T, R, mps: float) -> float:
    """Straight down to where the cup stood (T, R). With drinking.set_down: stopped when the force back up the way
    down passes along_n (the table taking the cup) within landed_within_m of T -- landed, the metres short returned; a
    force across the way down, or the cup stopped higher, is a miss: stopped there, still held, MoveError."""
    label = "set the cup down"
    S = D().get("set_down", None)
    if S is None or not bool(S.get("use", False)):
        arm.straight(T, R, mps, label, inside=("table",), carrying=True, torque_stop=False, links=_links())
        return 0.0
    g = force.ForceGuard(arm.robot, label, axis=np.asarray(T, float) - arm.tool()[0], along_n=float(S.along_n),
                         across_n=float(S.across_n)).start()
    try:
        arm.straight(T, R, mps, label, inside=("table",), carrying=True, torque_stop=False, check=g, links=_links())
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
             start_at: str = "", stop_after: str = "", end_home: bool = True) -> dict:
    """The put-down (module docstring). end_home False (a goal inside feeding's meal, params.meal): the arm back along
    the pick's own way (to_pre: to the meal's look, where the pick came straight from it; else to the look over the
    table, then to_gaze) and left there, not taken home -- feeding's meal_look is planned from there."""
    G = vessel.G()
    can = vessel.is_can()
    run = _slice(PUT_STEPS, start_at, stop_after)
    if "place" in run and drop_stale_hold(getattr(grip, "position", None), "before the put-down"):
        step("place", 1.0, "No can in the gripper — nothing to put down" if can else
             "No cup in the gripper — nothing to put down")
        return {"put_down": True, "already_down": True}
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
        step("place", 0.15, "Taking the can back to the table" if can else "Taking the cup back to the table")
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
        step("place", 0.40, "Lowering the can onto the table" if can else "Lowering the cup onto the table")
        short = _set_down(arm, *P["inside_top"], float(G.lift_mps))
        if short > 0.0:                                      # landed higher: the handle (and the table) is that much
            h = Handle(h.p + short * h.R[:, 0], h.R, h.points, h.score, h.size_m)   # higher (up the handle) -- the
            tz = float(tz) + short if tz is not None else tz                          # fingers come out of it there
            s.update(handle=h.to_json(), table_z=tz)
            save_session(s)
    if "release" in run:
        step("place", 0.55, "Letting go of the can" if can else "Letting go of the cup")
        if can:
            cg = vessel.C().grip
            grip(float(cg.open), float(G.open_speed), float(cg.force))
        else:
            grip(float(G.gripper_closed))                    # the fingers close: it lets go
        s.update(holding=False, handle=h.to_json(), table_z=tz)
        save_session(s)
        _save_last_cup(h, tz, holding=False)
        arm.hold(Gripper(tz, h))
    if "out" in run:
        step("place", 0.65, "Backing away from the can" if can else "Backing away from the cup")
        out_of_handle(arm, h, down=not can)
        if can:
            grip(float(G.gripper_closed))                    # closed again for the planned way home
    if "home" in run:
        from_meal = (s.get("gaze") or {}).get("source") == "meal"
        step("home", 0.80, "Going home" if end_home else "Moving back from the table")
        try:
            if arm.retrace(s.get("to_pre"), "back to the meal's look" if from_meal else "back to drink_gaze"):
                arm.retrace(s.get("to_gaze"), "back to where the pick started")
            if end_home:
                arm.travel(captured("home"), "home")         # (there already: a settle at most)
            else:                                            # (the cup down and let go, the fingers closed, clear of
                log.info("    inside a meal (params.meal): not home -- the arm left where the pick's way back ends, "
                         "feeding's meal look next")         # it: nothing here needs home)
        except RuntimeError as e:                            # (MoveError, the planner's RobotError: the cup is down,
            if s.get("holding") or "release" not in run:     # let go and the fingers out of its handle -- a way home
                raise                                        # refused is not a failed put-down; anything else is)
            save_session({})
            log.warning("  the cup is down and let go; the way home was refused (%s) -- the arm stays where it is, "
                        "the cup put down", e)
            record.event("put_down", handle=h.to_json(), home=False, why=str(e)[:300])
            return dict(put_down=True, home=False, step_end="out")
        save_session({})
        record.event("put_down", handle=h.to_json(), **({} if end_home else {"end": "meal"}))
    out = dict(put_down=("home" in run or "release" in run), step_end=run[-1])
    if "home" in run and not end_home:                       # (not home on purpose: never the refused way's home False)
        out["end"] = "meal"
    return out


def home(robot, arm: Arm) -> None:
    arm.travel(captured("home"), "home")


def start_from_home(robot, arm: Arm, say: Callable[[str], None] | None = None) -> None:
    """Every drinking action starts from its resting pose, wherever the arm was left (after recover: clear of the user
    and of the cup): the empty gripper home, a held drink carried level to drink_hold (home's gripper is not level: the
    planner's level hold refuses it). Planned (Arm.travel: the short way, no long joint sweeps); nothing moves where
    the arm is there already."""
    s = session()
    holding = bool(s.get("holding"))
    goal = captured("drink_hold" if holding else "home")
    if max_step(arm.q(), goal) <= float(cfg.motion.near_pose_deg):
        return
    if say is not None:
        say("Taking the drink to its ready position" if holding else "Going home first")
    if holding:
        h, tz = _held(s)
        arm.hold(Mug(h, tz, kin=arm.kin))
        carry(arm, goal, "to drink_hold first", short_way=True)
    else:
        arm.hold(Gripper())
        _travel(arm, goal, "home first")
    record.event("start_from_home", holding=holding)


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
        if abs(x[1]) < 0.06 and -0.05 < x[0] < 0.30 and -0.04 < x[2] < 0.12:   # (inside or in front of the handle, closer than pre)
            if say is not None:
                say("Backing away from the handle")
            out_of_handle(arm, last, down=False)
