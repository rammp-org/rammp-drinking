"""Where to look for the cup (drinking.gaze_from_selection): computed from the cup the user tapped (the orchestrator's
world state read afresh at every look; else the activate's snapshot), with the captured drink_gaze pose only when no
tracked position exists.

No handle from the computed look (retry_looks): up to retry.looks extra looks round the tracked cup, each re-centred on
the cup's body as the wrist camera sees it (higher, then from either side)."""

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

_BOUND: dict = {}                        # read (a callable: the world state now, or None), goal_t
_LAST: dict = {}                         # tapped id -> base-frame x/y last located at this goal
_LAST_CUP_XY: list[float] | None = None  # latest tapped cup [x, y] (for reachability overlay on retry)


def _g(key: str, default):
    v = cfg.get("drinking.gaze_from_selection.%s" % key, default)
    return default if v is None else v


def _retry() -> dict:
    from rammp_drinking import vessel
    d = dict(RETRY)
    d.update({k: v for k, v in dict(_g("retry", {}) or {}).items() if v is not None})
    if vessel.is_can():
        d["cup_prompts"] = vessel.body_prompts()
    return d


def on() -> bool:
    return bool(_g("use", True))


def bind(read_world, goal_t: float | None = None) -> None:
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
    return None if _LAST_CUP_XY is None else list(_LAST_CUP_XY)


def fresh_world() -> dict | None:
    read = _BOUND.get("read")
    if read is None:
        return None
    try:
        w = read()
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "Cancelled":
            raise
        log.info("  the orchestrator's world state could not be read (%s: %s): the tap's snapshot", type(e).__name__, e)
        return None
    return w if isinstance(w, dict) else None


def tapped() -> str:
    from rammp_feeding import selection
    try:
        return str(selection.kept().get("instance_id") or "")
    except Exception:  # noqa: BLE001
        return ""


def offset() -> np.ndarray:
    return np.asarray(_g("offset_m", [-0.24, -0.015, 0.24]), float)


def _aim_z() -> float | None:
    from rammp_drinking import vessel
    from rammp_drinking.mug import cup_table
    tz = cup_table()[0]
    up = vessel.M().get("handle_centre_above_bottom_m", None)
    return None if tz is None or up is None else float(tz) + float(up)


def captured_aim(arm) -> np.ndarray:
    T, _ = arm.tool(captured("drink_gaze"))
    return np.asarray(T, float) - offset()


def _classes() -> set:
    return {str(c) for c in _g("classes", ["drink cup", "cup", "mug", "can", "soda can", "drink can"])}


def _fresh(robot, k: dict, world: dict) -> dict:
    """Locate the tapped cup in the live world state (or re-associate within nearest_m / moved_m if its ID changed)."""
    from rammp_feeding import selection
    base, classes = str(cfg.arm.base_frame), _classes()
    near_m = float(_g("nearest_m", 0.10))
    moved_m, fbf = float(_g("moved_m", 0.25)), float(_g("front_bias_frac", 0.5))
    tid = str(k.get("instance_id") or "")
    if not tid:
        return dict(none="no object tapped (a direct goal)")
    now, frames = time.time(), {}

    def at(rec):
        f = str(rec["pose_frame_id"])
        if f not in frames:
            frames[f] = robot.transform(base, f)
        return selection.point(rec, frames[f], fbf)

    objects = world.get("objects") or {}
    rec = objects.get(tid)
    if rec is not None:
        if rec.get("perception_class") not in classes:
            return dict(none="the tapped %s is %r, not a %s" % (tid, rec.get("perception_class"), " or ".join(sorted(classes))))
        if selection._xyz(rec) is not None:
            return dict(at(rec), instance_id=tid, tapped=tid, age_s=selection._age(rec, now),
                        perception_class=rec.get("perception_class"),
                        how="the tapped %s in the world state now, seen %.1f s ago" % (tid, selection._age(rec, now)))
    ref = _LAST.get(tid)
    if ref is None:
        r0 = (k.get("world") or {}).get("objects", {}).get(tid)
        if r0 is None or selection._xyz(r0) is None:
            return dict(none="the tapped %s is not in the activate's world state" % tid)
        if r0.get("perception_class") not in classes:
            return dict(none="the tapped %s is %r, not a %s" % (tid, r0.get("perception_class"), " or ".join(sorted(classes))))
        ref = at(r0)["xy"]
    ref = np.asarray(ref, float)
    cands = []
    for iid, o in objects.items():
        if o.get("perception_class") not in classes or selection._xyz(o) is None or not o.get("pose_frame_id"):
            continue
        p = at(o)
        cands.append((float(np.linalg.norm(np.asarray(p["xy"]) - ref)), iid, o, p))
    near = [c for c in cands if c[0] <= near_m]
    moved = [c for c in cands if c[0] <= moved_m]
    pick = min(near, key=lambda c: c[0]) if near else (moved[0] if len(moved) == 1 else None)
    if pick is None:
        return dict(none="no %s in the world state now within %.0f mm of where the tapped %s was (%.3f, %.3f)" % (
            " or ".join(sorted(classes)), 1000 * (moved_m if len(moved) != 1 else near_m), tid, *ref))
    d, iid, o, p = pick
    return dict(p, instance_id=iid, tapped=tid, age_s=selection._age(o, now), perception_class=o.get("perception_class"),
                how="%s in the world state now, nearest where the tapped %s was (%.0f mm)" % (iid, tid, 1000 * d))


def locate(robot) -> dict:
    """Locate the tapped cup from live world state, else from the activate snapshot. Never raises."""
    from rammp_feeding import selection
    try:
        k = selection.kept()
        if not k:
            return dict(none="no selection kept (no activate since the last goal)")
        tid = str(k.get("instance_id") or "")
        r0 = ((k.get("world") or {}).get("objects") or {}).get(tid) if tid else None
        if r0 is not None and r0.get("perception_class") not in _classes():
            return dict(none="the tapped %s is %r, not a %s" % (tid, r0.get("perception_class"), " or ".join(sorted(_classes()))))
        world = fresh_world()
        why_now = None
        if world is not None:
            got = _fresh(robot, k, world)
            if "none" not in got:
                _LAST[str(k.get("instance_id") or "")] = list(got["xy"])
                return dict(got, source="now")
            why_now = got["none"]
        got = selection.locate(robot, str(cfg.arm.base_frame), list(_classes()), float("inf"),
                               float(_g("nearest_m", 0.10)), float(_g("front_bias_frac", 0.5)), snapshot=k,
                               max_kept_s=None)
        if "none" in got:
            return dict(none=got["none"] if why_now is None else "%s; at the tap: %s" % (why_now, got["none"]))
        how = got["how"] + (" (the tap's snapshot: the world state now not read)" if world is None else
                            " (the tap's snapshot: %s)" % why_now)
        return dict(got, how=how, source="tap")
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "Cancelled":
            raise
        return dict(none="the tracked position could not be read (%s: %s)" % (type(e).__name__, e))


def _tracked_aim_z(got: dict) -> float | None:
    """Handle aim height estimated directly from the tracker's 3D box (generalizes to any surface height).
    Anchored from the box top using at least the cup body height (~0.72 * height_m) so a partially occluded
    upper/lid box (e.g. sz[2] = 4-6 cm) never falsely inflates aim_z above the table."""
    raw = got.get("raw_xyz")
    if raw is None or len(raw) < 3 or not np.isfinite(raw[2]):
        return None
    from rammp_drinking import vessel
    M = vessel.M()
    up = M.get("handle_centre_above_bottom_m", None)
    if up is None:
        return float(raw[2])
    sz = got.get("size_m") or [0.0, 0.0, 0.0]
    nom_h = float(M.get("height_m", 0.0) or 0.0)
    box_h = float(sz[2]) if len(sz) >= 3 and float(sz[2]) > 0.02 else nom_h
    eff_h = max(box_h, 0.72 * nom_h) if nom_h > 0.02 else box_h
    return float(raw[2]) + 0.5 * box_h - eff_h + float(up)


def aim(robot, arm) -> dict:
    """Aim point for the tapped cup -> dict(aim=[x, y, z], cup=..., from_captured_m), dict(refuse=...), or dict(none=...)."""
    try:
        got = locate(robot)
        if "none" in got:
            return got
        z_tab = _aim_z()
        z_trk = _tracked_aim_z(got)
        # Follow the live 3D tracked height whenever the cup is not on the nominal table (or no table height is set)
        if z_tab is None:
            z = z_trk
        elif z_trk is not None and abs(z_trk - z_tab) > 0.06:
            z = z_trk
        else:
            z = z_tab
        if z is None:
            return dict(none="no table height or tracked 3D height for the aim", cup=got)
        p = np.array([got["xy"][0], got["xy"][1], z])
        lo, hi = (float(v) for v in _g("reach_m", [0.25, 1.05]))
        r = float(np.hypot(*p[:2]))
        if not lo <= r <= hi:
            return dict(refuse="the tapped cup (%s) is at (%.3f, %.3f), %.0f mm from the arm's base, out of the arm's "
                               "reach (%.0f-%.0f mm) -- Move the cup nearer the front of the arm." % (
                                   got["instance_id"], *p[:2], 1000 * r, 1000 * lo, 1000 * hi), cup=got)
        d = float(np.hypot(*(p - captured_aim(arm))[:2]))
        return dict(aim=[float(v) for v in p], cup=got, from_captured_m=d)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "Cancelled":
            raise
        return dict(none="the tracked cup could not be aimed at (%s: %s)" % (type(e).__name__, e))


def _rz(deg: float) -> np.ndarray:
    a = np.radians(float(deg))
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _look_tool_pos(p, R: np.ndarray, Z: np.ndarray, scale: float) -> np.ndarray:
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
    """IK for the tool looking at p in drink_gaze's orientation (turned yaw_deg about z), seeded from drink_gaze,
    current joints, teacher seeds, and grasp.ik_seeds_deg; accepts any valid in-limit IK solution nearest drink_gaze."""
    from rammp_drinking import vessel
    G = vessel.G()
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

    def _solve_yaw(yd: float):
        Z = _rz(yd)
        R = Z @ R0
        T = _look_tool_pos(p, R, Z, scale)
        if bk is not None:
            q_arr, ok_arr = bk.ik_batch(T, R, np.array(seeds, float))
            sols = [[float(v) for v in q_arr[i]] for i in np.nonzero(ok_arr)[0]]
        else:
            sols = [q for q in (arm.ik(T, R, s) for s in seeds) if q is not None]
        valid = [q for q in sols if arm.margin(q) >= 0.0]
        return T, valid

    T, valid = _solve_yaw(yaw_deg)
    used_yaw = float(yaw_deg)
    if not valid and abs(float(yaw_deg)) < 1e-6 and len(p) >= 2 and abs(float(p[1])) > 0.15:
        aim_yaw = float(np.clip(np.degrees(np.arctan2(float(p[1]), max(0.20, float(p[0])))), -45.0, 45.0))
        sign = 1.0 if float(p[1]) >= 0.0 else -1.0
        for cand_yaw in (aim_yaw, sign * 25.0, sign * 40.0):
            if abs(cand_yaw) < 5.0:
                continue
            T2, valid2 = _solve_yaw(cand_yaw)
            if valid2:
                T, valid, used_yaw = T2, valid2, cand_yaw
                break
    if not valid:
        return None, "no IK for the look at (%.3f, %.3f, %.3f) from %d seeds" % (*T, len(seeds))
    q = min(valid, key=lambda q: max_step(q0, q))
    return [float(v) for v in q], "the tool at (%.3f, %.3f, %.3f), drink_gaze's orientation%s; %.0f deg from its " \
        "joints" % (*T, "" if not used_yaw else " turned %+.0f deg" % used_yaw, max_step(q0, q))


def plan(robot, arm) -> dict:
    """Compute look joints for the tapped cup -> dict(q, aim, cup, how), dict(refuse=why), or dict(none=why)."""
    global _LAST_CUP_XY
    a = aim(robot, arm)
    if isinstance(a.get("cup"), dict) and a["cup"].get("xy") is not None:
        _LAST_CUP_XY = [float(a["cup"]["xy"][0]), float(a["cup"]["xy"][1])]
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
    log.info("  the look at the cup from the tapped cup (%s): the tracker's centre (%.3f, %.3f, z %.3f), moved %.0f mm "
             "away from the scene camera -> (%.3f, %.3f); aimed at (%.3f, %.3f, %.3f), %.0f mm from where drink_gaze "
             "looks; %s", c["how"], *c["raw_xyz"], 1000 * c["shift_m"], *c["xy"], *a["aim"],
             1000 * a["from_captured_m"], how)
    record.event("gaze_source", source="selection", q=q, aim=a["aim"], cup=c, how=how)
    return dict(a, q=q, how=how)


# ------------------------------------------------------------------ more looks round the tracked cup
def cup_body_xy(robot, arm, near_xy) -> tuple[np.ndarray | None, str]:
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
    from rammp_drinking import vessel
    r = float(vessel.M().get("radius_m", 0.04) or 0.04)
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
        except Exception as e:  # noqa: BLE001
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
    # Fallback to calibrated drink_gaze in case the scene tracker pointed at a stray object (e.g. a can)
    if time.time() <= deadline:
        try:
            qg = captured("drink_gaze")
            yield dict(q=qg, label="to drink_gaze", said="Looking at the cup's usual place", name="drink_gaze",
                       aim=[float(v) for v in captured_aim(arm)], how="captured drink_gaze fallback")
        except Exception:  # noqa: BLE001
            pass


def found(h, g: dict) -> None:
    if g.get("source") != "selection" or not g.get("cup_xy"):
        return
    d = float(np.hypot(*(np.asarray(h.p[:2], float) - np.asarray(g["cup_xy"], float))))
    from rammp_drinking import vessel
    ax = vessel.M().get("handle_to_axis_m", None)
    ax = float(np.linalg.norm(ax)) if isinstance(ax, (list, tuple)) else (None if ax is None else float(ax))
    log.info("  the handle %.0f mm from the tracker's cup (%s)%s", 1000 * d, g.get("instance_id"),
             "" if ax is None else "; the handle is %.0f mm off the cup's axis, so the tracker %.0f-%.0f mm off" % (
                 1000 * ax, 1000 * abs(d - ax), 1000 * (d + ax)))
    g["handle_from_cup_m"] = round(d, 4)
    record.event("gaze_found", handle=[float(v) for v in h.p], **g)
