"""The look at the cup from where the stack places the tapped cup (drinking.gaze_from_selection), not only the captured
drink_gaze: the orchestrator activates the engine with the tapped instance and its world state (rammp_feeding.selection
keeps it; the tracker's box in the scene camera's frame, taken into the arm's base frame by tf); the wrist camera is put
where the captured drink_gaze's own orientation looks at that cup -- the tool at the aim point + offset_m (Snorlax
2026-12-07: the handle + (-0.24, -0.015, +0.24) put the handle in view at drink_gaze's orientation, found at SAM3 0.89).
The aim point is the cup's x/y (the tracker's heights read high) at the handle's height over the cup's table
(mug.handle_centre_above_bottom_m). The handle is up to mug.handle_to_axis_m (8.5 cm) off the cup's axis, in a direction
unknown until seen: the view at offset_m holds it either way. The handle finder (handle.find) stays the measurement.

Any doubt is a fall-back to the captured drink_gaze, said in the log: no fresh tapped cup (rammp_feeding.selection.choose:
the tapped id if seen within max_age_s; else the nearest fresh cup track within nearest_m of where it was), the aim
farther than max_from_captured_m from where the captured drink_gaze looks, no IK solution with every joint
grasp.min_limit_margin_deg from its limit, and (actions.pick_up) a planner refusal or a handle the finder does not find
from the computed look."""

from __future__ import annotations

import logging

import numpy as np

from rammp_drinking.config import D, captured, cfg
from rammp_feeding import record
from rammp_feeding.geometry import max_step

log = logging.getLogger("rammp")


def _g(key: str, default):
    v = cfg.get("drinking.gaze_from_selection.%s" % key, default)
    return default if v is None else v


def on() -> bool:
    """drinking.gaze_from_selection.use (on by default since 0.2.24: the owner's direction of 2026-12-07, object places
    from the orchestrator's tracker, a fixed look pose only the fallback; 2026-12-08 trial 21 ran with it off, absent
    from the site's file, and every pick went to drink_gaze. Off from 0.2.x until then: on 2026-12-07 the tracker kept
    seven "drink cup" tracks, none on the real cup -- every such doubt is drink_gaze in the same action, said)."""
    return bool(_g("use", True))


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


def aim(robot, arm) -> dict:
    """The tapped cup to aim the look at -> dict(aim=[x, y, z], cup=selection.locate's, from_captured_m) or
    dict(none=why). Never raises."""
    from rammp_feeding import selection
    try:
        got = selection.locate(robot, str(cfg.arm.base_frame), list(_g("classes", ["drink cup", "cup", "mug"])),
                               float(_g("max_age_s", 3.0)), float(_g("nearest_m", 0.10)),
                               float(_g("front_bias_frac", 0.5)), max_kept_s=float(_g("max_kept_s", 20.0)))
        if "none" in got:
            return got
        z = _aim_z()
        if z is None:
            return dict(none="no table height or mug.handle_centre_above_bottom_m for the aim's height", cup=got)
        p = np.array([got["xy"][0], got["xy"][1], z])
        ref = captured_aim(arm)
        d = float(np.hypot(*(p - ref)[:2]))
        if d > float(_g("max_from_captured_m", 0.30)):
            return dict(none="the tracked %s at (%.3f, %.3f) is %.0f mm from where drink_gaze looks (%.3f, %.3f), more "
                             "than %.0f" % (got["instance_id"], *got["xy"], 1000 * d, *ref[:2],
                                            1000 * float(_g("max_from_captured_m", 0.30))), cup=got)
        return dict(aim=[float(v) for v in p], cup=got, from_captured_m=d)
    except Exception as e:  # noqa: BLE001                  (never in the way: the captured pose instead)
        return dict(none="the tracked cup could not be aimed at (%s: %s)" % (type(e).__name__, e))


def joints(arm, p) -> tuple[list[float] | None, str]:
    """IK for the tool at p + offset_m in the captured drink_gaze's orientation: seeded from drink_gaze, the arm's own
    joints and grasp.ik_seeds_deg (the IK is local: one seed missed a 10-15 cm move on 2026-12-07), the solution with
    every joint grasp.min_limit_margin_deg from its limit nearest drink_gaze's joints. (joints, how) or (None, why)."""
    G = D().grasp
    q0 = captured("drink_gaze")
    _, R = arm.tool(q0)
    T = np.asarray(p, float) + offset()
    seeds = [q0, arm.q(), *[list(s) for s in (G.get("ik_seeds_deg", None) or [])]]
    sols = [q for q in (arm.ik(T, R, s) for s in seeds) if q is not None]
    roomy = [q for q in sols if arm.margin(q) >= float(G.min_limit_margin_deg)]
    if not roomy:
        return None, ("no IK for the look at (%.3f, %.3f, %.3f) from %d seeds%s" % (
            *T, len(seeds), "" if not sols else " with every joint %.0f deg from its limit (best %.1f)" % (
                float(G.min_limit_margin_deg), max(arm.margin(q) for q in sols))))
    q = min(roomy, key=lambda q: max_step(q0, q))
    return [float(v) for v in q], "the tool at (%.3f, %.3f, %.3f), drink_gaze's orientation; %.0f deg from its joints" \
        % (*T, max_step(q0, q))


def plan(robot, arm) -> dict:
    """The computed look: dict(q, aim, cup, how) or dict(none=why) -- logged and recorded either way."""
    a = aim(robot, arm)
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
