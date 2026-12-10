"""The drink's pick straight from rammp-feeding's meal look (drinking.meal_direct): a `drink` or `pick_up_drink` goal
sent by meal_mode (params {"meal": true}) carrying the can it measured from its meal_look pose (params "drink",
docs/interface.md) goes from where the arm is -- the meal's look -- straight above in front of that can: no home first,
no look over the table (drink_scan), no SAM3 search from afar. The close look from in front of it (can.centre) still
places the grip before the fingers go in, held to max_off_m of the meal's place; further, or not seen there: up out
of the way and today's search instead (actions.pick_up). Missing, stale or implausible params: today's whole pick,
home first, nothing moved before the decision.

    params = {"meal": true, "drink": {"xyz": [x, y, top_z], "frame": "arm_mount", "t": <epoch s>,
              "radius_m": r, "height_m": h, "label": "soda can", "how": "depth", "instance_id": "meal_drink_2"}}
"""

from __future__ import annotations

import logging
import math
import time

from rammp_drinking.config import D, cfg

log = logging.getLogger("rammp")

DEFAULTS = dict(use=True, max_age_s=3600.0, max_off_m=0.04, future_s=5.0)


def settings() -> dict:
    """drinking.meal_direct (use, max_age_s, max_off_m, future_s): defaults in code too (an overlay over an older
    image's drinking.yaml)."""
    M = D().get("meal_direct", None) or {}
    return dict(use=bool(M.get("use", DEFAULTS["use"])),
                max_age_s=float(M.get("max_age_s", DEFAULTS["max_age_s"])),
                max_off_m=float(M.get("max_off_m", DEFAULTS["max_off_m"])),
                future_s=float(M.get("future_s", DEFAULTS["future_s"])))


def _num(v) -> float | None:
    """v as a finite float, None for null, NaN or anything not a number (bool too)."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def validate(params, now: float | None = None) -> tuple[dict | None, str]:
    """The meal's drink from a goal's params -> (the drink, "") or (None, why the direct path is not taken). Taken only
    with params.meal true, drinking.meal_direct.use, the vessel a can, and params.drink: xyz [x, y, top z or null] in
    the arm's base frame (frame: cfg.arm.base_frame, a leading "/" ignored), t its look's time (epoch s) at most
    max_age_s old (and at most future_s ahead: the two nodes' clocks are the one host's), x/y within
    drinking.gaze_from_selection.reach_m of the base and on the cup's table (drinking.table / workspace extent, the
    can's radius over its edges), the top (where given) between 3 cm under and 40 cm over the table. height_m and
    radius_m are kept where finite and positive (null: the can's own)."""
    from rammp_drinking import vessel
    from rammp_drinking.can import _on_table
    from rammp_drinking.mug import cup_table
    if not (isinstance(params, dict) and bool(params.get("meal"))):
        return None, "not a meal goal"
    S = settings()
    if not S["use"]:
        return None, "drinking.meal_direct.use false"
    d = params.get("drink")
    if d is None:
        return None, "the goal carries no params.drink"
    if not isinstance(d, dict):
        return None, "params.drink is not an object"
    if not vessel.is_can():
        return None, "the vessel is the %s (the direct path is the can's)" % vessel.kind()
    base = str(cfg.arm.base_frame)
    frame = str(d.get("frame") or "").lstrip("/")
    if frame != base:
        return None, "params.drink.frame %r is not the arm's base frame %r" % (d.get("frame"), base)
    xyz = d.get("xyz")
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
        return None, "params.drink.xyz is not [x, y, z]"
    x, y, z = (_num(v) for v in xyz)
    if x is None or y is None:
        return None, "params.drink.xyz %r: x and y must be numbers" % (list(xyz),)
    t = _num(d.get("t"))
    if t is None:
        return None, "params.drink.t (the look's time, epoch s) missing"
    now = time.time() if now is None else float(now)
    age = now - t
    if age > S["max_age_s"]:
        return None, "params.drink is %.0f s old (at most %.0f, drinking.meal_direct.max_age_s)" % (age, S["max_age_s"])
    if age < -S["future_s"]:
        return None, "params.drink.t is %.0f s in the future (the clocks disagree)" % -age
    lo, hi = (float(v) for v in (D().gaze_from_selection.get("reach_m", None) or [0.25, 1.05]))
    rng = float(math.hypot(x, y))
    if not lo <= rng <= hi:
        return None, "params.drink at (%.3f, %.3f) is %.2f m from the arm's base (%.2f-%.2f, drinking.gaze_from_" \
                     "selection.reach_m)" % (x, y, rng, lo, hi)
    tz, ext = cup_table()
    if tz is None:
        return None, "the cup's table height is not set (drinking.table.height_m, workspace.table_height_m)"
    tz = float(tz)
    r = float(vessel.C().radius_m)
    if not _on_table((x, y), ext, r):
        return None, "params.drink at (%.3f, %.3f) is off the cup's table" % (x, y)
    if z is not None and not tz - 0.03 <= z <= tz + 0.40:
        return None, "params.drink's top z %.3f is not over the table (z %.3f): another frame?" % (z, tz)
    h = _num(d.get("height_m"))
    radius = _num(d.get("radius_m"))
    return dict(xy=[x, y], top_z=z, height_m=h if h is not None and h > 0.0 else None,
                radius_m=radius if radius is not None and radius > 0.0 else None, t=t, age_s=round(age, 1),
                label=str(d.get("label") or ""), how=str(d.get("how") or ""),
                instance_id=str(d.get("instance_id") or ""), table_z=tz), ""


def grip_height_for(d: dict) -> tuple[float, dict | None]:
    """The grip's height over the table for the meal's can, and the session's "measured" (its own height, as the find
    from afar keeps it) -> (gh, measured or None). Its height: height_m, else its top z over the table, where within
    drinking.can.size_tol of the can's (a meal look's top band reads a couple of cm off); else the can's own."""
    from rammp_drinking import vessel
    c = vessel.C()
    lo, hi = (float(v) for v in c.size_tol)
    ht = float(c.height_m)
    h = d.get("height_m")
    if h is None and d.get("top_z") is not None:
        h = float(d["top_z"]) - float(d["table_z"])
    if h is not None and lo * ht <= float(h) <= hi * ht:
        gh = vessel.grip_height(float(h))
        return gh, dict(height_m=round(float(h), 4), grip_h_m=round(float(gh), 4))
    return vessel.grip_height(c.height_m), None


def way_in(arm, d: dict):
    """The can's grip frame (a Handle, as can.find gives it) at the meal's place, its way in chosen from where the arm
    is (can.reach: the first of can.approach_turns_deg clear of the fork's stand whose arm shape above it reaches
    down, in and up) -> (the Handle, how) or (None, why: no way in). Nothing moves."""
    from rammp_drinking import can, vessel
    gh, measured = grip_height_for(d)
    tz = float(d["table_z"])
    turn, ok, how = can.reach(arm, d["xy"], tz, gh=gh)
    if not ok:
        return None, how
    h = can.grip_at(d["xy"], tz, turn, gh)
    c = vessel.C()
    h.points, h.score = 0, 1.0
    h.size_m = [float(d.get("height_m") or c.height_m), 2.0 * float(d.get("radius_m") or c.radius_m)]
    h.measured = measured
    return h, how

