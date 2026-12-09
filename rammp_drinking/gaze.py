"""The look at the cup from where the stack places the tapped cup (drinking.gaze_from_selection), not only the captured
drink_gaze: the orchestrator activates the engine with the tapped instance and its world state (rammp_feeding.selection
keeps it; the tracker's box in the scene camera's frame, taken into the arm's base frame by tf); the wrist camera is put
where the captured drink_gaze's own orientation looks at that cup -- the tool at the aim point + offset_m (Snorlax
2026-12-07: the handle + (-0.24, -0.015, +0.24) put the handle in view at drink_gaze's orientation, found at SAM3 0.89).
The aim point is the cup's x/y (the tracker's heights read high) at the handle's height over the cup's table
(mug.handle_centre_above_bottom_m). The handle is up to mug.handle_to_axis_m (8.5 cm) off the cup's axis, in a direction
unknown until seen: the view at offset_m holds it either way -- and the same anywhere on the table (offset_m is a
translation in one orientation: the cup sits at the same pixel at the same range wherever the IK reaches; checked on
Snorlax's model 2026-12-08, x 0.45-0.70, y -0.10..0.45). The handle finder (handle.find) stays the measurement.

Where the cup is (locate): the orchestrator's world state NOW (bind(): the engine's /rammp_orchestrator/get_world_state
reader, asked at every look -- a retry in the same goal, 20-60 s after the tap, reads the tracker afresh), the tapped
track if fresh, else the nearest fresh track of the class to where it was (odom3d re-births ids every few minutes:
5093 -> 6718 -> ... -> 15203 -> 15973 on 2026-12-08); no reader or nothing fresh near: the activate's snapshot
(rammp_feeding.selection.locate). The tap belongs to this goal when it came at most max_kept_s before the goal started.

Anywhere on the table: the tracked cup is the primary source wherever it stands (the "too far from drink_gaze" rule is
gone: on 2026-12-08 it sent the arm 40 cm from the tapped cup at y 0.059 to drink_gaze at y 0.463). The bounds are the
arm's: the cup within reach_m of the base (a sanity bound on the tracker), and (pickable) an arm shape that reaches in
front of a handle at the cup facing the chair -- the pick's own check (pick_checks.arm_shape) -- else a refusal BEFORE
anything moves, saying which way to move the cup (toward where drink_gaze looks, which is pickable).

A tracked object that cannot be the cup (not_the_cup: its box far shorter than drinking.mug.height_m, or the fork's
holder) is refused before moving, said on the screen.

No handle from the computed look (retry_looks, actions.pick_up): up to retry.looks more looks round the TRACKED cup,
each re-centred on the cup's body as the wrist camera sees it (SAM3 on retry.cup_prompts): higher and farther back
(a wider view), then from either side (a handle turned away); each a planned, checked move said on the screen, bounded
in number and time. None: the action ends there, the arm by the cup, the failure saying from how many views -- never
the captured drink_gaze for a cup the tracker placed (captured_fallback: the owner, 2026-12-08, read the jump to it as
the robot ignoring the tap). drink_gaze only with no tracked place at all (no tap, a stale track with nothing fresh
near), said on the screen before the arm moves."""

from __future__ import annotations

import logging
import time

import numpy as np

from rammp_drinking.config import D, captured, cfg
from rammp_feeding import record
from rammp_feeding.geometry import max_step

log = logging.getLogger("rammp")

RETRY = dict(use=True, looks=3, max_s=30.0, wider_scale=1.3, side_deg=40.0, recentre_max_m=0.12,
             cup_prompts=["white cup", "cup", "mug", "tumbler"], cup_score=0.3)
WORDS = dict(plus_x="farther from you", minus_x="nearer to you", plus_y="to your left", minus_y="to your right")

_BOUND: dict = {}                        # read (a callable: the world state now, or None), goal_t (the goal's start)
_LAST: dict = {}                         # tapped id -> the base-frame x/y it was last located at, this goal
_LAST_CUP_XY: list[float] | None = None  # latest tapped cup [x, y] (for reachability overlay on refusal/retry)


def _g(key: str, default):
    v = cfg.get("drinking.gaze_from_selection.%s" % key, default)
    return default if v is None else v


def _retry() -> dict:
    d = dict(RETRY)
    d.update({k: v for k, v in dict(_g("retry", {}) or {}).items() if v is not None})
    return d


def on() -> bool:
    """drinking.gaze_from_selection.use (on by default since 0.2.24: the owner's direction of 2026-12-07, object places
    from the orchestrator's tracker, a fixed look pose only the fallback; 2026-12-08 trial 21 ran with it off, absent
    from the site's file, and every pick went to drink_gaze. Off from 0.2.x until then: on 2026-12-07 the tracker kept
    seven "drink cup" tracks, none on the real cup -- every such doubt is drink_gaze in the same action, said)."""
    return bool(_g("use", True))


def bind(read_world, goal_t: float | None = None) -> None:
    """The engine, at a goal's start: read_world() -> the orchestrator's world state now (a dict, None when it does not
    answer), and when the goal started (the tap's age is measured to it, not to each look)."""
    global _LAST_CUP_XY
    _BOUND.clear()
    _LAST.clear()
    _LAST_CUP_XY = None
    _BOUND.update(read=read_world, goal_t=goal_t if goal_t is not None else time.time())


def unbind() -> None:
    global _LAST_CUP_XY
    _BOUND.clear()
    _LAST.clear()
    _LAST_CUP_XY = None


def last_cup_xy() -> list[float] | None:
    """Latest tapped cup [x, y] in arm_mount frame during this goal (or None)."""
    return None if _LAST_CUP_XY is None else list(_LAST_CUP_XY)


def fresh_world() -> dict | None:
    read = _BOUND.get("read")
    if read is None:
        return None
    try:
        w = read()
    except Exception as e:  # noqa: BLE001                  (never in the way: the tap's snapshot instead)
        if type(e).__name__ == "Cancelled":
            raise
        log.info("  the orchestrator's world state could not be read (%s: %s): the tap's snapshot", type(e).__name__, e)
        return None
    return w if isinstance(w, dict) else None


def tapped() -> str:
    """The instance the last activate kept (rammp_feeding.selection), "" if none: for the log when it is not used."""
    from rammp_feeding import selection
    try:
        return str(selection.kept().get("instance_id") or "")
    except Exception:  # noqa: BLE001                  (never in the way)
        return ""


def offset() -> np.ndarray:
    return np.asarray(_g("offset_m", [-0.24, -0.015, 0.24]), float)


def _aim_z() -> float | None:
    from rammp_drinking.mug import cup_table
    tz = cup_table()[0]
    up = D().mug.get("handle_centre_above_bottom_m", None)
    return None if tz is None or up is None else float(tz) + float(up)


def captured_aim(arm) -> np.ndarray:
    """Where the captured drink_gaze looks, by the same offset: its tool position - offset_m."""
    T, _ = arm.tool(captured("drink_gaze"))
    return np.asarray(T, float) - offset()


def _classes() -> set:
    return {str(c) for c in _g("classes", ["drink cup", "cup", "mug"])}


def _fresh(robot, k: dict, world: dict) -> dict:
    """The tapped cup in the world state now: the tapped track if fresh, else the nearest fresh track of the class
    within nearest_m of where it was last located (this goal) or tapped; else, the only fresh one within moved_m (the
    user moved it when asked). -> selection.point's dict + instance_id, tapped, how, age_s, perception_class, or
    dict(none=why)."""
    from rammp_feeding import selection
    base, classes = str(cfg.arm.base_frame), _classes()
    max_age, near_m = float(_g("max_age_s", 3.0)), float(_g("nearest_m", 0.10))
    moved_m, fbf = float(_g("moved_m", 0.25)), float(_g("front_bias_frac", 0.5))
    tid = str(k.get("instance_id") or "")
    if not tid:
        return dict(none="no object tapped (a direct goal)")
    now, frames = time.time(), {}

    def at(rec):
        f = str(rec["pose_frame_id"])
        if f not in frames:
            frames[f] = robot.transform(base, f)
        return dict(selection.point(rec, frames[f], fbf), height_m=box_height(rec, frames[f]))
    objects = world.get("objects") or {}
    rec = objects.get(tid)
    if rec is not None and rec.get("perception_class") in classes and selection._xyz(rec) is not None \
            and selection._age(rec, now) <= max_age:
        return dict(at(rec), instance_id=tid, tapped=tid, age_s=selection._age(rec, now),
                    perception_class=rec.get("perception_class"),
                    how="the tapped %s in the world state now, seen %.1f s ago" % (tid, selection._age(rec, now)))
    ref = _LAST.get(tid)
    if ref is None:
        r0 = (k.get("world") or {}).get("objects", {}).get(tid)
        if r0 is None or selection._xyz(r0) is None:
            return dict(none="the tapped %s is not in the activate's world state" % tid)
        ref = at(r0)["xy"]
    ref = np.asarray(ref, float)
    cands = []
    for iid, o in objects.items():
        if o.get("perception_class") not in classes or selection._xyz(o) is None or not o.get("pose_frame_id"):
            continue
        if selection._age(o, now) > max_age:
            continue
        p = at(o)
        cands.append((float(np.linalg.norm(np.asarray(p["xy"]) - ref)), iid, o, p))
    near = [c for c in cands if c[0] <= near_m]
    moved = [c for c in cands if c[0] <= moved_m]
    pick = min(near, key=lambda c: c[0]) if near else (moved[0] if len(moved) == 1 else None)
    if pick is None:
        return dict(none="no fresh %s in the world state now within %.0f mm of where the tapped %s was (%.3f, %.3f)%s"
                    % (" or ".join(sorted(classes)), 1000 * (moved_m if len(moved) != 1 else near_m), tid, *ref,
                       "" if not cands else " (nearest %s at %.0f mm%s)" % (
                           min(cands, key=lambda c: c[0])[1], 1000 * min(c[0] for c in cands),
                           "" if len(moved) < 2 else "; %d within %.0f mm" % (len(moved), 1000 * moved_m))))
    d, iid, o, p = pick
    return dict(p, instance_id=iid, tapped=tid, age_s=selection._age(o, now), perception_class=o.get("perception_class"),
                how="%s in the world state now, the fresh track nearest where the tapped %s was (%.0f mm; seen %.1f s "
                    "ago)" % (iid, tid, 1000 * d, selection._age(o, now)))


def locate(robot) -> dict:
    """The tapped cup, now -> dict(xy, raw_xyz, ..., instance_id, tapped, how, source: "now" | "tap") or
    dict(none=why). The world state now where the engine can read it; else the activate's snapshot. Never raises."""
    from rammp_feeding import selection
    try:
        k = selection.kept()
        if not k:
            return dict(none="no selection kept (no activate since the last goal)")
        goal_t = _BOUND.get("goal_t")
        ref_t = float(goal_t) if goal_t is not None else time.time()
        age = ref_t - float(k.get("t", 0.0))
        if age > float(_g("max_kept_s", 20.0)):
            return dict(none="the kept selection (%s) is %.0f s old%s, more than %.0f: no activate before this goal" % (
                k.get("instance_id") or "nothing tapped", age, " at the goal's start" if goal_t is not None else "",
                float(_g("max_kept_s", 20.0))))
        world = fresh_world()
        why_now = None
        if world is not None:
            got = _fresh(robot, k, world)
            if "none" not in got:
                _LAST[str(k.get("instance_id") or "")] = list(got["xy"])
                return dict(got, source="now")
            why_now = got["none"]
        got = selection.locate(robot, str(cfg.arm.base_frame), list(_classes()), float(_g("max_age_s", 3.0)),
                               float(_g("nearest_m", 0.10)), float(_g("front_bias_frac", 0.5)), snapshot=k,
                               max_kept_s=None)
        if "none" in got:
            return dict(none=got["none"] if why_now is None else "%s; at the tap: %s" % (why_now, got["none"]))
        how = got["how"] + (" (the tap's snapshot: the world state now not read)" if world is None else
                            " (the tap's snapshot: %s)" % why_now)
        rec = ((k.get("world") or {}).get("objects") or {}).get(got["instance_id"]) or {}
        h = None
        if rec.get("pose_frame_id"):
            h = box_height(rec, robot.transform(str(cfg.arm.base_frame), str(rec["pose_frame_id"])))
        return dict(got, how=how, source="tap", height_m=h)
    except Exception as e:  # noqa: BLE001                  (never in the way: the captured pose instead)
        if type(e).__name__ == "Cancelled":
            raise
        return dict(none="the tracked position could not be read (%s: %s)" % (type(e).__name__, e))


def box_height(rec: dict, base_from_frame) -> float | None:
    """The tracker's box's vertical extent in the base frame (its size along its own axes, turned by its pose's
    orientation and the camera's), None without a size."""
    from rammp_feeding.geometry import quat_matrix
    s = rec.get("last_size") or {}
    try:
        size = np.array([float(s[k]) for k in ("x", "y", "z")])
    except (KeyError, TypeError, ValueError):
        return None
    p = rec.get("last_pose") or {}
    try:
        Rb = quat_matrix([float(p.get(k, 0.0)) for k in ("qx", "qy", "qz")] + [float(p.get("qw", 1.0))])
    except (TypeError, ValueError):
        Rb = np.eye(3)
    R = np.asarray(base_from_frame, float)[:3, :3] @ Rb
    return float(np.abs(R[2, :]) @ size)


def not_the_cup(got: dict) -> str:
    """Why the tracked object cannot be the cup in use ("" where it may be): its box's height under min_height_frac
    of drinking.mug.height_m (the tracker's box covers the cup's front, the 8-92% of its points: shorter than the cup,
    never this short), or its centre within holder_m of rammp_feeding's fork holder (the holder is blue like the
    handle; 2026-12-08 the tracker labelled it "drink cup" and "food container"). 2026-12-08's five taps: boxes 62-106
    mm high against the 226 mm cup, one 66 mm from the holder."""
    from rammp_drinking.handle import fork_stand_xy
    M = D().mug
    frac = _g("min_height_frac", 0.4)
    h, cup_h = got.get("height_m"), M.get("height_m", None)
    if frac and h is not None and cup_h:
        if float(h) < float(frac) * float(cup_h):
            return ("that doesn't look like the cup: it is too short -- the tracked %s's box is %.0f mm high, the cup "
                    "%.0f mm (drinking.gaze_from_selection.min_height_frac %.2f: at least %.0f mm)" % (
                        got.get("instance_id"), 1000 * float(h), 1000 * float(cup_h), float(frac),
                        1000 * float(frac) * float(cup_h)))
    r = _g("holder_m", 0.075)
    st = fork_stand_xy() if r else None
    if st is not None:
        d = float(np.linalg.norm(np.asarray(got["xy"], float) - st))
        if d < float(r):
            return ("that doesn't look like the cup: it is the fork's holder -- the tracked %s at (%.3f, %.3f) is %.0f "
                    "mm from the holder (drinking.gaze_from_selection.holder_m %.0f mm)" % (
                        got.get("instance_id"), *got["xy"], 1000 * d, 1000 * float(r)))
    return ""


def aim(robot, arm) -> dict:
    """The tapped cup to aim the look at -> dict(aim=[x, y, z], cup=locate's, from_captured_m) or dict(none=why), or
    dict(refuse=why, cup=...) for a cup beyond reach_m of the arm's base. Never raises."""
    try:
        got = locate(robot)
        if "none" in got:
            return got
        z = _aim_z()
        if z is None:
            return dict(none="no table height or mug.handle_centre_above_bottom_m for the aim's height", cup=got)
        p = np.array([got["xy"][0], got["xy"][1], z])
        not_cup = not_the_cup(got)
        if not_cup:
            return dict(not_cup=not_cup, cup=got)
        lo, hi = (float(v) for v in _g("reach_m", [0.30, 0.95]))
        r = float(np.hypot(*p[:2]))
        if not lo <= r <= hi:
            return dict(refuse="the tapped cup (%s) is at (%.3f, %.3f), %.0f mm from the arm's base, out of the arm's "
                               "reach (drinking.gaze_from_selection.reach_m %.0f-%.0f mm) -- %s" % (
                                   got["instance_id"], *p[:2], 1000 * r, 1000 * lo, 1000 * hi,
                                   _move_words(p[:2], captured_aim(arm)[:2], None)), cup=got)
        d = float(np.hypot(*(p - captured_aim(arm))[:2]))
        return dict(aim=[float(v) for v in p], cup=got, from_captured_m=d)
    except Exception as e:  # noqa: BLE001                  (never in the way: the captured pose instead)
        if type(e).__name__ == "Cancelled":
            raise
        return dict(none="the tracked cup could not be aimed at (%s: %s)" % (type(e).__name__, e))


def _rz(deg: float) -> np.ndarray:
    a = np.radians(float(deg))
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _look_tool_pos(p, R: np.ndarray, Z: np.ndarray, scale: float) -> np.ndarray:
    """Tool position for a look at aim point p with tool orientation R (turned Z about z): exact optical-axis
    centering when drinking.gaze_from_selection.standoff_m is set and wrist extrinsics are calibrated
    (C_cam = p - (scale * standoff_m) * z_cam, T_tool = C_cam - R @ t_tc), else p + Z @ (scale * offset_m)."""
    standoff = _g("standoff_m", None)
    if standoff is not None:
        from rammp_feeding import scene as fscene
        t_tc, R_tc = fscene.cam_in_tool(), fscene.cam_rot()
        if t_tc is not None and R_tc is not None:
            z_cam = (R @ np.asarray(R_tc, float))[:, 2]
            c_cam = np.asarray(p, float) - (float(scale) * float(standoff)) * z_cam
            return c_cam - R @ np.asarray(t_tc, float)
    return np.asarray(p, float) + Z @ (float(scale) * offset())


def joints(arm, p, scale: float = 1.0, yaw_deg: float = 0.0) -> tuple[list[float] | None, str]:
    """IK for the tool looking at p (optical-axis standoff_m when set, else p + offset_m x scale, turned yaw_deg about
    the vertical through p) in the captured drink_gaze's orientation (turned the same): seeded from drink_gaze, the
    arm's own joints and grasp.ik_seeds_deg (the IK is local: one seed missed a 10-15 cm move on 2026-12-07), the
    solution with every joint grasp.min_limit_margin_deg from its limit nearest drink_gaze's joints. When yaw_deg is 0
    and straight-ahead IK fails on an off-center cup (|y| > 0.15 m), falls back to panning yaw toward atan2(y, x).
    (joints, how) or (None, why)."""
    G = D().grasp
    q0 = captured("drink_gaze")
    _, R0 = arm.tool(q0)
    t_seeds: list[list[float]] = []
    try:
        from rammp_feeding import seeds as teacher_seeds
        if len(p) >= 2:
            t_seeds = teacher_seeds.nearest_seeds("drink_cup_seeds", "cup_pre", p[:2], yaw_deg=yaw_deg, k=4)
    except Exception:  # noqa: BLE001
        pass
    seeds = [q0, arm.q(), *t_seeds, *[list(s) for s in (G.get("ik_seeds_deg", None) or [])]]
    from rammp_drinking import batch_ik
    bk = None if "ik" in getattr(arm, "__dict__", {}) else batch_ik.for_arm(arm)
    floor = float(G.min_limit_margin_deg)

    def _solve_yaw(yd: float):
        Z = _rz(yd)
        R = Z @ R0
        T = _look_tool_pos(p, R, Z, scale)
        if bk is not None:
            q_arr, ok_arr = bk.ik_batch(T, R, np.array(seeds, float))
            sols = [[float(v) for v in q_arr[i]] for i in np.nonzero(ok_arr)[0]]
        else:
            sols = [q for q in (arm.ik(T, R, s) for s in seeds) if q is not None]
        roomy = [q for q in sols if arm.margin(q) >= floor]
        return T, sols, roomy

    T, sols, roomy = _solve_yaw(yaw_deg)
    used_yaw = float(yaw_deg)
    if not roomy and abs(float(yaw_deg)) < 1e-6 and len(p) >= 2 and abs(float(p[1])) > 0.15:
        aim_yaw = float(np.clip(np.degrees(np.arctan2(float(p[1]), max(0.20, float(p[0])))), -45.0, 45.0))
        sign = 1.0 if float(p[1]) >= 0.0 else -1.0
        for cand_yaw in (aim_yaw, sign * 25.0, sign * 40.0):
            if abs(cand_yaw) < 5.0:
                continue
            T2, sols2, roomy2 = _solve_yaw(cand_yaw)
            if roomy2:
                T, sols, roomy, used_yaw = T2, sols2, roomy2, cand_yaw
                break
    if not roomy:
        return None, ("no IK for the look at (%.3f, %.3f, %.3f) from %d seeds%s" % (
            *T, len(seeds), "" if not sols else " with every joint %.0f deg from its limit (best %.1f)" % (
                floor, max(arm.margin(q) for q in sols))))
    q = min(roomy, key=lambda q: max_step(q0, q))
    return [float(v) for v in q], "the tool at (%.3f, %.3f, %.3f), drink_gaze's orientation%s; %.0f deg from its " \
        "joints" % (*T, "" if not used_yaw else " turned %+.0f deg" % used_yaw, max_step(q0, q))


# ------------------------------------------------------------------ the pick's reach, before anything moves
def nominal_handle(xy, turn_deg: float = 0.0):
    """A handle on a cup standing at xy (its axis), facing the chair (-x) turned turn_deg anticlockwise from above,
    at the handle's height over the cup's table: the pick's reach is checked for it before the look."""
    from rammp_drinking.handle import Handle
    from rammp_drinking.mug import cup_table
    M = D().mug
    R = _rz(turn_deg) @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]).T
    tz = cup_table()[0]
    a = np.array([float(xy[0]), float(xy[1]), (0.0 if tz is None else float(tz)) +
                  float(M.get("handle_centre_above_bottom_m", 0.0) or 0.0)])
    v = M.get("handle_to_axis_m", 0.0)
    p = a - R @ np.asarray(v, float) if isinstance(v, (list, tuple)) else a + R[:, 2] * float(v or 0.0)
    return Handle(p, R)


def pickable(arm, xy, q0=None) -> bool:
    """An arm shape reaches in front of a handle at a cup standing at xy (trying reach_turns_deg, default 0 / -20 / +20
    deg): the pick's own check (pick_checks.arm_shape, stopping on the first chain keeping grasp.min_limit_margin_deg)
    -- where it finds none for any nominal turn the pick would refuse after the look ("in front of the handle is out of
    the arm's reach"). Uses vectorized batched IK via pick_checks.arm_shape (~50-100 ms total)."""
    from rammp_drinking import pick_checks, reachability
    from rammp_drinking.handle import grasp_poses
    G = D().grasp
    A = pick_checks.setting(G, "arm_shape")
    q_gaze = captured("drink_gaze")
    seed_q0 = list(q0) if q0 is not None else list(q_gaze)
    extra_seeds = reachability.diverse_seeds(arm, q0=q_gaze, cup_xy=xy)
    turns = _g("reach_turns_deg", [0.0, -20.0, 20.0]) or [0.0]
    floor_deg = float(G.min_limit_margin_deg)
    n_rand = min(16, int(A["seeds"]))
    for turn_deg in turns:
        P = grasp_poses(nominal_handle(xy, turn_deg=float(turn_deg)))
        q, _ = pick_checks.arm_shape(arm, P, float(G.rise_m), seed_q0, extra_seeds,
                                     floor_deg, floor_deg,
                                     n_random=n_rand, spread_deg=float(A["spread_deg"]))
        if q is not None:
            return True
    return False


_REAL_PICKABLE = pickable


def _move_words(xy, toward, arm, q0=None, step_m: float = 0.05, steps: int = 8) -> str:
    """"Move the cup about N cm <which way>." -- toward the nearest full-cycle reachable spot from the cached
    ReachMap (< 1 ms) when available, else stepping toward `toward` (where drink_gaze looks: pickable)."""
    xy, toward = np.asarray(xy, float), np.asarray(toward, float)
    d = toward - xy
    n = float(np.linalg.norm(d))
    if n < 1e-3:
        return "Move the cup nearer the front of the arm."
    move = d
    turn_note = ""
    if arm is None:                                      # (off the arm's reach_m: just inside it, along the way)
        lo, hi = (float(v) for v in _g("reach_m", [0.30, 0.95]))
        for f in np.linspace(0.0, 1.0, 41):
            if lo + 0.02 <= float(np.hypot(*(xy + f * d))) <= hi - 0.02:
                move = f * d
                break
    else:
        used_map = False
        if pickable is _REAL_PICKABLE:
            from rammp_drinking import reachability
            rmap = reachability.get_reach_map(arm)
            if rmap is not None:
                near_xy, _ = rmap.nearest_green(xy)
                if near_xy is not None:
                    move = near_xy - xy
                    used_map = True
                    st, _, best_td = rmap.check_point(xy)
                    if st == "amber" and abs(best_td) >= 25.0:
                        turn_note = " (or turn the handle about %+.0f deg)" % best_td
        if not used_map:
            for k in range(1, steps + 1):
                f = min(1.0, k * step_m / n)
                if pickable(arm, xy + f * d, q0):
                    move = f * d
                    break
                if f >= 1.0:
                    break
    W = dict(WORDS, **dict(_g("words", {}) or {}))
    parts = []
    for v, plus, minus in ((move[0], "plus_x", "minus_x"), (move[1], "plus_y", "minus_y")):
        if abs(v) >= 0.02:
            parts.append((abs(v), "%d cm %s" % (max(1, int(round(100 * abs(v) / 5.0)) * 5) if abs(v) >= 0.05
                                               else int(round(100 * abs(v))), W[plus if v > 0 else minus])))
    if not parts:
        return "Move the cup nearer the front of the arm." + turn_note
    parts.sort(key=lambda t: -t[0])
    return "Move the cup about %s.%s" % (" and ".join(t[1] for t in parts), turn_note)


def plan(robot, arm) -> dict:
    """The computed look: dict(q, aim, cup, how), dict(refuse=why) (out of the pick's reach: nothing moves), or
    dict(none=why) -- logged and recorded either way."""
    global _LAST_CUP_XY
    a = aim(robot, arm)
    if isinstance(a.get("cup"), dict) and a["cup"].get("xy") is not None:
        _LAST_CUP_XY = [float(a["cup"]["xy"][0]), float(a["cup"]["xy"][1])]
    if "not_cup" in a:
        log.info("  the look at the cup: refused before moving -- %s", a["not_cup"])
        record.event("gaze_source", source="not_cup", why=a["not_cup"], cup=a.get("cup"))
        return a
    if "refuse" in a:
        log.info("  the look at the cup: refused before moving -- %s", a["refuse"])
        record.event("gaze_source", source="refused", why=a["refuse"], cup=a.get("cup"))
        return a
    if "none" in a:
        log.info("  the look at the cup: the captured drink_gaze -- %s", a["none"])
        record.event("gaze_source", source="captured", why=a["none"], cup=a.get("cup"))
        return a
    q, how = joints(arm, a["aim"])
    if q is None:
        log.info("  the look at the cup: the captured drink_gaze -- %s", how)
        record.event("gaze_source", source="captured", why=how, cup=a["cup"])
        return dict(none=how, cup=a["cup"])
    c = a["cup"]
    if bool(_g("reach_check", True)) and not pickable(arm, a["aim"][:2], q):
        why = ("the tapped cup (%s) at (%.3f, %.3f) is out of the arm's reach for a pick: no arm shape reaches in "
               "front of its handle facing you (drinking.gaze_from_selection.reach_check) -- %s" % (
                   c["instance_id"], *a["aim"][:2], _move_words(a["aim"][:2], captured_aim(arm)[:2], arm, q)))
        log.info("  the look at the cup: refused before moving -- %s", why)
        record.event("gaze_source", source="refused", why=why, cup=c)
        return dict(refuse=why, cup=c)
    log.info("  the look at the cup from the tapped cup (%s): the tracker's centre (%.3f, %.3f, z %.3f), moved %.0f mm "
             "away from the scene camera -> (%.3f, %.3f); aimed at (%.3f, %.3f, %.3f), %.0f mm from where drink_gaze "
             "looks; %s", c["how"], *c["raw_xyz"], 1000 * c["shift_m"], *c["xy"], *a["aim"],
             1000 * a["from_captured_m"], how)
    record.event("gaze_source", source="selection", q=q, aim=a["aim"], cup=c, how=how)
    return dict(a, q=q, how=how)


# ------------------------------------------------------------------ more looks round the tracked cup
def cup_body_xy(robot, arm, near_xy) -> tuple[np.ndarray | None, str]:
    """The cup's axis x/y as the wrist camera sees it from here: SAM3 on retry.cup_prompts, the best mask whose points
    (above the table) centre within retry.recentre_max_m of near_xy, moved level away from the camera by the cup's
    radius (its front is what is seen). (xy, how) or (None, why)."""
    from rammp_drinking.mug import cup_table
    from rammp_feeding import scene
    from rammp_feeding.perception import _in, world_points
    H, Rt = D().handle, _retry()
    q = arm.q()
    since = time.time()
    Dm = robot.cameras["camera"].depth_median(int(H.depth_frames), since, wait_s=float(H.depth_wait_s))
    dets = robot.detect("camera", [str(p) for p in Rt["cup_prompts"]], float(Rt["cup_score"]))
    if not dets:
        return None, "SAM3 found no cup (%s)" % ", ".join(Rt["cup_prompts"])
    W, uv, _ = world_points(arm.cam, arm, Dm, q)
    o, _ = scene.camera_pose(arm, q)
    tz = cup_table()[0]
    r = float(D().mug.get("radius_m", 0.04) or 0.04)
    seen = []
    for d in sorted(dets, key=lambda d: -d.score):
        pts = W[_in(d.mask, uv)]
        if tz is not None and len(pts):
            pts = pts[pts[:, 2] > float(tz) + 0.02]
        if len(pts) < int(H.min_points):
            seen.append("%r %d points" % (d.label, len(pts)))
            continue
        m = np.median(pts[:, :2], 0)
        if np.linalg.norm(m - np.asarray(near_xy)[:2]) > float(Rt["recentre_max_m"]):
            seen.append("%r %.0f mm off" % (d.label, 1000 * np.linalg.norm(m - np.asarray(near_xy)[:2])))
            continue
        away = m - o[:2]
        xy = m + r * away / max(1e-6, float(np.linalg.norm(away)))
        return xy, "SAM3 %r %.2f, %d points" % (d.label, d.score, len(pts))
    return None, "no cup mask near the aim (%s)" % ", ".join(seen)


def retry_looks(robot, arm, g: dict, deadline: float):
    """After no handle from the computed look (g: the session's gaze record, its aim): up to retry.looks more looks round
    the tracked cup, each re-centred on the cup's body seen from where the arm is (cup_body_xy) -- higher and farther
    back (retry.wider_scale x offset_m: a wider view), then from either side (retry.side_deg: a handle turned away).
    Yields dict(q, label, said, name, aim, how) for each look with IK; the caller moves (a planned, checked move) and
    looks. Stops at the deadline."""
    Rt = _retry()
    if not bool(Rt["use"]) or not g.get("aim"):
        return
    aim0 = np.asarray(g["aim"], float)
    plans = (("higher", float(Rt["wider_scale"]), 0.0, "Looking at the cup again from higher up"),
             ("side_a", 1.0, float(Rt["side_deg"]), "Looking at the cup from another side"),
             ("side_b", 1.0, -float(Rt["side_deg"]), "Looking at the cup from the other side"))
    a = aim0.copy()
    for name, scale, yaw, said in plans[:max(0, int(Rt["looks"]))]:
        if time.time() > deadline:
            log.info("    no more looks: retry.max_s %.0f s spent", float(Rt["max_s"]))
            return
        try:
            xy, how = cup_body_xy(robot, arm, aim0[:2])
        except Exception as e:  # noqa: BLE001                  (the tracked place then)
            if type(e).__name__ == "Cancelled":
                raise
            xy, how = None, "%s: %s" % (type(e).__name__, e)
        if xy is not None:
            a = np.r_[xy, aim0[2]]
            log.info("    the cup seen from here at (%.3f, %.3f), %.0f mm from the tracker's (%s): re-centred", *xy,
                     1000 * np.linalg.norm(xy - aim0[:2]), how)
        else:
            log.info("    the cup's body not seen from here (%s): the last aim (%.3f, %.3f)", how, *a[:2])
        record.event("gaze_retry_aim", look=name, aim=[float(v) for v in a], seen=None if xy is None else
                     [float(v) for v in xy], how=how)
        q, qhow = joints(arm, a, scale, yaw)
        if q is None:
            log.info("    the look %s: %s -- skipped", name, qhow)
            continue
        yield dict(q=q, label="to look at the cup (%s)" % name.replace("_", " "), said=said, name=name,
                   aim=[float(v) for v in a], how=qhow)


def found(h, g: dict) -> None:
    """After the handle finder, from a computed look (g: the session's gaze record, updated here): how far the handle is
    from the tracker's cup (the handle is mug.handle_to_axis_m off the axis: the rest is the tracker's error), logged."""
    if g.get("source") != "selection" or not g.get("cup_xy"):
        return
    d = float(np.hypot(*(np.asarray(h.p[:2], float) - np.asarray(g["cup_xy"], float))))
    ax = D().mug.get("handle_to_axis_m", None)
    ax = float(np.linalg.norm(ax)) if isinstance(ax, (list, tuple)) else (None if ax is None else float(ax))
    log.info("  the handle %.0f mm from the tracker's cup (%s)%s", 1000 * d, g.get("instance_id"),
             "" if ax is None else "; the handle is %.0f mm off the cup's axis, so the tracker %.0f-%.0f mm off" % (
                 1000 * ax, 1000 * abs(d - ax), 1000 * (d + ax)))
    g["handle_from_cup_m"] = round(d, 4)
    record.event("gaze_found", handle=[float(v) for v in h.p], **g)
