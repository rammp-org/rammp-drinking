"""The soda can (drinking.vessel: can; drinking.can): found by the wrist camera, gripped round its side with the fingers
CLOSING, let go of by OPENING them. Its grip is a Handle-shaped frame (vessel.py): the can's axis at grip_frac of its
height above the table, x up, z level toward where the gripper comes in -- so the grasp's poses, the carried cylinder,
the lift, the carry, the held check and the set-down are the mug's code on the can's numbers.

find      SAM3 on can.prompts in the wrist camera, the depth under the best mask that can be a can (its seen width and
          height against 66 x 122 mm, its top no higher than the can's), its axis from the seen front (the known-radius
          circle fitted to the points, seen from above), its height from the table (not from the mask); the way in the
          first of can.approach_turns_deg with an arm shape all the way down, in and up (pick_checks.arm_shape)
centre    at pre, the can measured again from a little further out (the camera beyond its depth's minimum), again
          from in front of each new place until two looks agree (can.centre_check), and the grip moved to it
squeeze   the fingers commanded to can.grip.target_gap_m under can.grip.force, whichever first: stopped short of the
          target with the pads at most the can's width apart -- held; wider -- on something else, a miss; at the
          target -- held only where the close's trace shows contact on the way (or, with no usable trace, the wrist
          camera sees the can between the fingers), else a miss. A miss: the fingers opened, backed out level, up,
          closed again (gripper_closed) for the planned moves
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

from rammp_drinking.config import D
from rammp_drinking.handle import Handle, grasp_poses, not_the_handle
from rammp_drinking.ui_text import at as raised_by
from rammp_drinking.vessel import C, G, grip_height
from rammp_feeding import record
from rammp_feeding.arm import MoveError

log = logging.getLogger("rammp")


# ------------------------------------------------------------------ the fingers' positions and the pads' gap
def gap_at(position: float) -> float:
    """The pads' gap (m) at a gripper position."""
    g = C().grip
    return float(g.stroke_m) * (float(g.pads_meet_at) - float(position))


def position_for(gap_m: float) -> float:
    """The gripper position where the pads are gap_m apart."""
    g = C().grip
    return float(g.pads_meet_at) - float(gap_m) / float(g.stroke_m)


def target() -> float:
    """The squeeze's position: the target gap's, refused (a site error) outside 40 mm .. the can's width."""
    g, c = C().grip, C()
    gap = float(g.target_gap_m)
    if not 0.040 <= gap <= 2 * float(c.radius_m):
        raise raised_by("site_config", ValueError)("drinking.can.grip.target_gap_m %.0f mm: between 40 mm and the can's "
                                                   "%.0f mm" % (1000 * gap, 2000 * float(c.radius_m)))
    return position_for(gap)


# ------------------------------------------------------------------ the grip frame
def frame(turn_deg: float) -> np.ndarray:
    """base <- grip frame: x up, z level facing the chair (-x) turned turn_deg anticlockwise from above, y = z x x."""
    a = np.radians(float(turn_deg))
    z = np.array([-np.cos(a), -np.sin(a), 0.0])
    x = np.array([0.0, 0.0, 1.0])
    return np.stack([x, np.cross(z, x), z], 1)


def grip_at(xy, tz: float, turn_deg: float = 0.0) -> Handle:
    return Handle(np.array([float(xy[0]), float(xy[1]), float(tz) + grip_height()]), frame(turn_deg))


def axis_from_front(pts_xy: np.ndarray, camera_xy: np.ndarray, r: float, fit_max_m: float) -> tuple[np.ndarray, str]:
    """The can's axis x/y from the points of its seen front (seen from above, an arc of a circle of radius r): the arc's
    median moved r away from the camera, then the known-radius circle fitted to the points (Gauss-Newton) -- kept where
    it lands within fit_max_m of that start, else the start."""
    cam = np.asarray(camera_xy, float)[:2]
    away = np.median(pts_xy, 0) - cam
    u = away / max(1e-6, float(np.linalg.norm(away)))
    w = np.array([-u[1], u[0]])
    d = pts_xy - cam                                     # (the front's nearest layer, not its median, moved back by r:
    c0 = cam + u * (float(np.percentile(d @ u, 5)) + r) + w * float(np.median(d @ w))   # the arc's median is behind it)
    c = c0.copy()
    for _ in range(20):
        d = pts_xy - c
        n = np.linalg.norm(d, axis=1)
        ok = n > 1e-6
        if ok.sum() < 3:
            break
        J = -d[ok] / n[ok, None]                         # d(|p - c|)/dc
        res = n[ok] - r
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        c = c + step
        if np.linalg.norm(step) < 1e-5:
            break
    if not np.all(np.isfinite(c)) or np.linalg.norm(c - c0) > float(fit_max_m):
        return c0, "the front moved back by the radius (the circle fit %s)" % (
            "failed" if not np.all(np.isfinite(c)) else "%.0f mm off it" % (1000 * np.linalg.norm(c - c0)))
    return c, "the known-radius circle fitted to the front (%.0f mm from the front moved back by the radius)" % (
        1000 * np.linalg.norm(c - c0))


def measure(robot, arm, out: Path | None = None, near_xy=None, near_m: float | None = None, name: str = "can"):
    """The can as the wrist camera sees it from here (the arm still) -> (dict(xy, tz, points, score, size_m, label,
    mask, q, how), None) or (None, why)."""
    from rammp_drinking.mug import cup_table
    from rammp_feeding import scene
    from rammp_feeding.perception import _in, world_points
    c, H = C(), D().handle
    tz = cup_table()[0]
    if tz is None:
        raise raised_by("site_config", RuntimeError)("the can's table height is not set (drinking.table.height_m, else "
                                                      "workspace.table_height_m): the can's grip height comes from it")
    tz = float(tz)
    r, ht = float(c.radius_m), float(c.height_m)
    lo, hi = (float(v) for v in c.size_tol)
    q = arm.q()
    cam = robot.cameras["camera"]
    since = time.time()
    _, rgb = cam.frame(after=since)
    Dm = cam.depth_median(int(H.depth_frames), since, wait_s=float(H.depth_wait_s))
    record.save_image(out, "%s_colour.jpg" % name, rgb, quality=95)
    record.save_npy(out, "%s_depth.npy" % name, Dm)
    dets = robot.detect("camera", [str(p) for p in c.prompts], float(c.score_threshold))
    W, uv, _ = world_points(arm.cam, arm, Dm, q)
    o, Ro = scene.camera_pose(arm, q)
    why, best, seen = "SAM3 found no can (%s)" % ", ".join(str(p) for p in c.prompts), None, []
    for d in sorted(dets, key=lambda d: -d.score):
        pts = W[_in(d.mask, uv)]
        if len(pts):
            pts = pts[(pts[:, 2] > tz + 0.005) & (pts[:, 2] < tz + ht + float(c.top_over_m) + 0.05)]
        if len(pts):
            m = np.median(pts[:, :2], 0)
            pts = pts[np.linalg.norm(pts[:, :2] - m, axis=1) < 2.5 * r]
        if len(pts) < int(c.min_points):
            why = "the can's mask (SAM3 %r) has %d depth points above the table (at least %d)" % (
                d.label, len(pts), int(c.min_points))
            seen.append(why)
            continue
        not_it = not_the_handle(pts, d.label)
        if not_it:
            why = not_it.replace("the handle", "the can")
            seen.append(why)
            continue
        if near_xy is not None and np.linalg.norm(np.median(pts[:, :2], 0) - np.asarray(near_xy)[:2]) > \
                float(near_m) + r:
            why = "SAM3 %r is %.0f mm from where the can was (at most %.0f)" % (
                d.label, 1000 * np.linalg.norm(np.median(pts[:, :2], 0) - np.asarray(near_xy)[:2]),
                1000 * (float(near_m) + r))
            seen.append(why)
            continue
        view = np.median(pts[:, :2], 0) - o[:2]
        view /= max(1e-6, float(np.linalg.norm(view)))
        across = np.array([-view[1], view[0]])
        a = pts[:, :2] @ across
        z5, z95 = np.percentile(pts[:, 2], [5, 95])
        a5, a95 = np.percentile(a, [5, 95])
        width, high = float(a95 - a5), float(z95 - z5)
        if not (lo * 2 * r <= width <= hi * 2 * r and lo * ht <= high <= hi * ht and z95 <= tz + ht +
                float(c.top_over_m)):
            why = ("SAM3 %r is %.0f mm across x %.0f mm high, its top %.0f mm over the table: not a %.0f x %.0f mm can "
                   "(drinking.can.size_tol %.2f-%.2f)" % (d.label, 1000 * width, 1000 * high, 1000 * (z95 - tz),
                                                          2000 * r, 1000 * ht, lo, hi))
            seen.append(why)
            log.info("  not the can: %s", why)
            continue
        xy, how = axis_from_front(pts[:, :2], o, r, float(c.fit_max_m))
        best = dict(xy=[float(v) for v in xy], tz=tz, points=int(len(pts)), score=float(d.score),
                    size_m=[high, width], label=d.label, mask=d.mask, q=q, how=how,
                    depth=depth_stats(pts, o, Ro, d.mask, Dm, xy, r, how))
        break
    record.save_json(out, "%s.json" % name, dict(
        can=None if best is None else {k: v for k, v in best.items() if k not in ("mask", "q")},
        why=None if best else why, rejected=seen,
        detections=[dict(label=d.label, score=d.score, box=d.box) for d in dets]))
    return (best, None) if best is not None else (None, why)


def fit_rms(pts_xy: np.ndarray, c, r: float) -> float:
    """The points' rms distance (m) from the circle of radius r about c, seen from above."""
    return float(np.sqrt(np.mean((np.linalg.norm(np.asarray(pts_xy)[:, :2] - np.asarray(c)[:2], axis=1) - r) ** 2)))


def depth_stats(pts: np.ndarray, o: np.ndarray, Ro: np.ndarray, mask, Dm, xy, r: float, how: str) -> dict:
    """How far to trust a measurement: range_m, the points' median depth from the camera (along its optical axis);
    valid_frac, the share of the mask's pixels with a depth; fit_rms_m, the points' rms off the fitted circle;
    fell_back, the circle fit was not kept; inside_min, range_m under can.centre_check.camera_min_depth_m (the OAK-D
    Pro's depth starts about 0.24 m out: nearer, its depth is missing or wrong)."""
    rng = float(np.median((pts - np.asarray(o)[None, :3]) @ np.asarray(Ro)[:, 2]))
    m = np.asarray(mask).astype(bool)
    Dv = np.asarray(Dm)
    if m.shape == Dv.shape and m.any():
        v = Dv[m]
        valid = float(np.mean(np.isfinite(v) & (v > 0)))
    else:
        valid = None
    lo = float((C().get("centre_check", None) or {}).get("camera_min_depth_m", 0.24))
    return dict(range_m=rng, valid_frac=valid, fit_rms_m=fit_rms(pts[:, :2], xy, r),
                fell_back=how.startswith("the front moved back"), inside_min=rng < lo)


def reach(arm, xy, tz: float, q0=None, deadline: float | None = None) -> tuple[float | None, bool | None, str]:
    """The way in to a can standing at xy: the first of can.approach_turns_deg with an arm shape from above, down, in
    and up -- the pick's own criterion (pick_checks.arm_shape finds one: pick_checks.reachable). Quick first: every turn
    with can.reach.quick_seeds of the pick's random seeds (a prefix of its fixed draw: a shape found here the pick finds
    too); then every turn with all of them. -> (turn, True, how), (None, False, why): none of the turns -- the pick
    would refuse --, or (None, None, why): the deadline (time.time()) passed first, not decided. q0: the arm's joints
    there (the look's; None: the arm's now). The pre-look check (gaze.pickable) and the pick's way in (find) both."""
    from rammp_drinking import pick_checks
    g = G()
    A = pick_checks.setting(g, "arm_shape")
    turns = [float(v) for v in (C().get("approach_turns_deg", None) or [0.0])]
    q0 = list(arm.q() if q0 is None else q0)
    quick = int((C().get("reach", None) or {}).get("quick_seeds", 6))
    t0 = time.time()
    for n in ([min(quick, int(A["seeds"]))] if quick < int(A["seeds"]) else []) + [int(A["seeds"])]:
        for t in turns:
            P = grasp_poses(grip_at(xy, tz, t))
            floor_deg = float(g.get("min_limit_margin_deg", 0.0) or 0.0)
            ok = pick_checks.reachable(arm, P, float(g.rise_m), q0, g.ik_seeds_deg, floor_deg,
                                       n_random=n, spread_deg=float(A["spread_deg"]), deadline=deadline)
            if ok:
                return t, True, "the way in turned %+.0f deg from facing the chair (an arm shape reaches it; %d seeds, " \
                    "%.1f s)" % (t, n, time.time() - t0)
            if ok is None:
                return None, None, "not decided in %.1f s (%d seeds, turn %+.0f deg)" % (time.time() - t0, n, t)
    return None, False, "no arm shape reaches the can from any way in (%s deg from facing the chair; %.1f s)" % (
        ", ".join("%+.0f" % t for t in turns), time.time() - t0)


def choose_turn(arm, xy, tz: float) -> tuple[float, str]:
    """The way in (reach, from where the arm is); none: the first turn -- the pick's own check then refuses."""
    t, ok, how = reach(arm, xy, tz)
    if ok:
        return t, how
    turns = [float(v) for v in (C().get("approach_turns_deg", None) or [0.0])]
    return turns[0], how + ": the first"


def find(robot, arm, out: Path | None = None) -> Handle:
    """The can's grip frame (a Handle: module docstring) from the wrist camera where the arm is."""
    got, why = measure(robot, arm, out)
    if got is None:
        raise raised_by("camera", RuntimeError)(why)
    turn, how = choose_turn(arm, got["xy"], got["tz"])
    h = grip_at(got["xy"], got["tz"], turn)
    h.points, h.score, h.size_m = got["points"], got["score"], got["size_m"]
    from types import SimpleNamespace
    h._view = SimpleNamespace(mask=got["mask"], q=got["q"], window_m=None)
    log.info("  the can at (%.3f %.3f), its grip %.0f mm over the table (z %.3f): SAM3 %r %.2f, %d points, seen %.0f "
             "high x %.0f across; its axis %s; %s", *got["xy"], 1000 * grip_height(), h.p[2], got["label"], got["score"],
             got["points"], 1000 * got["size_m"][0], 1000 * got["size_m"][1], got["how"], how)
    record.event("can_found", xy=got["xy"], grip=[float(v) for v in h.p], turn_deg=turn, score=got["score"],
                 points=got["points"], size_m=got["size_m"], how=got["how"])
    return h


def look_extra(arm, h: Handle) -> tuple[float, str]:
    """How much further out than pre (m, along the grip's z) the tool stands for centre's looks: can.centre_check.
    look_out_m (the tool this far out from inside, as pre_out_m) where set; null: just far enough that the can's front
    is min_range_m from the wrist camera along its optical axis (the camera's mount, scene.CAM_IN_TOOL / CAM_ROT), at
    most look_extra_max_m -- the OAK-D Pro's depth starts about 0.24 m out, and at pre its front is nearer."""
    from rammp_feeding import scene
    K = C().centre_check
    pre_out = float(C().grasp.pre_out_m)
    if K.get("look_out_m", None) is not None:
        return max(0.0, float(K.look_out_m) - pre_out), "look_out_m %.0f mm" % (1000 * float(K.look_out_m))
    t_tc = scene.cam_in_tool() if hasattr(scene, "cam_in_tool") else getattr(scene, "CAM_IN_TOOL", None)
    R_tc = scene.cam_rot() if hasattr(scene, "cam_rot") else getattr(scene, "CAM_ROT", None)
    if t_tc is None or R_tc is None:
        return 0.0, "the camera's mount not measured: from pre"
    pos, R = grasp_poses(h)["pre"]
    Rc = R @ R_tc
    o = pos + R @ t_tc
    front = h.p + h.R[:, 2] * float(C().radius_m)
    d0, k = float((front - o) @ Rc[:, 2]), float(-(h.R[:, 2] @ Rc[:, 2]))
    want, top = float(K.get("min_range_m", 0.30)), float(K.get("look_extra_max_m", 0.15))
    e = 0.0 if d0 >= want else (top if k < 0.1 else min(top, (want - d0) / k))
    return float(e), "the can's front %.0f mm from the camera at pre, %.0f mm wanted (min_range_m)" % (
        1000 * d0, 1000 * want)


def look_back(arm, h: Handle, q0=None) -> tuple[float, str]:
    """look_extra, cut in 10 mm steps to what a straight line out from pre reaches with every joint at least
    grasp.min_limit_margin_deg from its limit (arm.line from q0, the arm's joints at pre; None: now) -- 0 where none:
    the looks from pre, their depth flagged (inside_min)."""
    e, how = look_extra(arm, h)
    pos, R = grasp_poses(h)["pre"]
    q0 = list(arm.q() if q0 is None else q0)
    least = float(G().get("min_limit_margin_deg", 0.0) or 0.0)
    want = e
    while e > 0.001:
        path, err, _ = arm.line(q0, pos + h.R[:, 2] * e, R)
        if path is not None and min(arm.margin(q) for q in path) >= least:
            break
        e = round(e - 0.01, 3) if e > 0.01 else 0.0
    if e < want - 1e-6:
        how += "; %.0f mm out reachable (%.0f wanted, every joint %.0f deg from its limit)" % (1000 * e, 1000 * want, least)
    return float(max(0.0, e)), how


def centre(robot, arm, h: Handle, s: dict, out: Path | None = None, step=None) -> Handle:
    """can.centre_check, the arm at pre: the tool back out to the look (look_extra: the camera beyond its depth's
    minimum), the can measured again there (near where it was last seen). Within agree_m of the last place (the find's
    first) -- agreed: the grip moved there (where more than tol_m off) and the arm in to its pre. More (up to max_m):
    the look moved across in front of the new place and the can measured again ("Lining up with the can again"), at
    most max_rounds measurements; never agreeing, or more than max_m off, or lost from view after a move: up out of
    the way, refused. Not seen at the first look: the first measurement kept (required: refused). Each measurement an
    event can_centre with its depth stats (depth_stats). -> the grip (h itself where none was needed)."""
    K = C().centre_check
    g = G()
    tol, agree, big = float(K.tol_m), float(K.get("agree_m", 0.008)), float(K.max_m)
    rounds = max(1, int(K.get("max_rounds", 3)))
    near = max(float(K.near_m), big)
    extra, why_out = look_back(arm, h)
    back = h.R[:, 2] * extra

    def look_at(hh: Handle):
        pos, R = grasp_poses(hh)["pre"]
        return pos + back, R

    def up_and_refuse(words: str):
        T, R = arm.tool()
        arm.straight(np.asarray(T) + np.array([0.0, 0.0, float(g.rise_m)]), R, float(g.lift_mps),
                     "up from the can", inside=("cup",))
        raise raised_by("camera", MoveError)("the can not lined up from in front of it: %s -- not gone in; the arm moved "
                                             "up out of the way" % words)

    def to(pose, what: str):
        T, _ = arm.tool()
        if np.linalg.norm(np.asarray(pose[0]) - np.asarray(T)) > 0.001:
            try:
                arm.straight(*pose, float(g.approach_mps), what, inside=("cup",))
            except MoveError as e:                           # (refused before moving: up from here, not gone in)
                up_and_refuse("the move %s refused (%s)" % (what, e))

    if extra > 0.001:
        log.info("    back %.0f mm for the look (%s)", 1000 * extra, why_out)
        to(look_at(h), "back from the can to look at it")
    cur, offs = h, []
    for k in range(rounds):
        got, why = measure(robot, arm, out, near_xy=cur.p[:2], near_m=near, name="can_pre%d" % k if k else "can_pre")
        if got is None:
            record.event("can_centre", round=k, seen=False, why=why, back_m=extra)
            if k or bool(K.get("required", False)):
                up_and_refuse("not seen from there (%s)" % why)
            log.info("    the can not seen from in front of it (%s): its first measurement kept", why)
            to(grasp_poses(h)["pre"], "in front of the can")
            return h
        n = float(np.linalg.norm(np.asarray(got["xy"], float) - cur.p[:2]))
        offs.append(n)
        dep = got.get("depth") or {}
        record.event("can_centre", round=k, seen=True, off_m=n, xy=got["xy"], how=got["how"], back_m=extra, **dep)
        log.info("    look %d: the can at (%.3f %.3f), %.1f mm from the last place; %s; depth %s", k + 1, *got["xy"], 1000 * n,
                 got["how"], ", ".join("%s %s" % (a, ("%.3f" % b) if isinstance(b, float) else b) for a, b in dep.items()))
        if n > big:
            up_and_refuse("%.0f mm from where it was last seen (at most %.0f)" % (1000 * n, 1000 * big))
        nxt = cur if (k == 0 and n <= tol) else Handle(np.array([got["xy"][0], got["xy"][1], h.p[2]]), h.R, h.points,
                                                         h.score, h.size_m)
        if nxt is not cur and hasattr(h, "_view"):
            nxt._view = h._view
        if n <= agree:
            to(grasp_poses(nxt)["pre"], "in to in front of the can")
            if nxt is not h:
                s["found_handle"] = s.get("found_handle") or h.to_json()
            log.info("    lined up after %d look%s: the can %.1f mm from the last place%s", k + 1, "s" if k else "",
                     1000 * n, "" if nxt is h else ", the grip moved there")
            return nxt
        if k + 1 < rounds:
            if step is not None:
                step("grasp", 0.44, "Lining up with the can again")
            to(look_at(nxt), "across in front of the can")
        cur = nxt
    up_and_refuse("its place moved %s mm between looks (two in a row within %.0f mm needed, %d looks)" % (
        ", ".join("%.0f" % (1000 * v) for v in offs), 1000 * agree, rounds))


# ------------------------------------------------------------------ the squeeze
class Trace:
    """/gripper_state sampled while the fingers close (grip.state: position, current), every period_s, in a thread."""

    def __init__(self, read, period_s: float = 0.05):
        self.read, self.period_s, self.samples, self._stop = read, period_s, [], threading.Event()
        self._t = None

    def __enter__(self):
        if self.read is not None:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            try:
                st = self.read()
                if st is not None and getattr(st, "present", True):
                    self.samples.append((time.monotonic(), float(st.position), float(getattr(st, "current", 0.0))))
            except Exception:  # noqa: BLE001                  (a missed sample: the next)
                pass
            self._stop.wait(self.period_s)

    def __exit__(self, *exc):
        self._stop.set()
        if self._t is not None:
            self._t.join(1.0)
        return False


def contact(samples, touch: float, limit: float, cfg_contact) -> dict:
    """Contact in the close's trace [(t, position, current)]: the free close (positions under `touch`: the pads wider
    than the can) against the stretch from `touch` to `limit` (the limit's band itself left out: the gripper's own
    deceleration onto its target). -> dict(seen: True / False / None (no usable trace), at, why, free_speed,
    free_current_p95, peak_current, n)."""
    s = sorted(samples)
    out = dict(seen=None, at=None, n=len(s), free_speed=None, free_current_p95=None,
               peak_current=max((c for _, _, c in s), default=None))
    if len(s) < 3:
        out["why"] = "%d samples of the close" % len(s)
        return out
    t, p, cur = (np.array(v, float) for v in zip(*s))
    v = np.diff(p) / np.maximum(np.diff(t), 1e-3)
    mid = 0.5 * (p[1:] + p[:-1])
    free = (mid < touch) & (v > 1e-3)
    if free.sum() < int(cfg_contact.min_free):
        out["why"] = "%d free-running samples before first touch (at least %d)" % (int(free.sum()),
                                                                                  int(cfg_contact.min_free))
        return out
    vf = float(np.median(v[free]))
    cf = float(np.percentile(cur[:-1][free], 95))
    out.update(free_speed=vf, free_current_p95=cf)
    zone = (mid >= touch) & (mid < limit)
    for k in np.nonzero(zone)[0]:
        if v[k] < float(cfg_contact.slow_frac) * vf:
            out.update(seen=True, at=float(mid[k]), why="the fingers at %.2f of their free speed at %.3f" % (
                v[k] / vf, mid[k]))
            return out
        if cur[k + 1] > cf + float(cfg_contact.current_rise_a):
            out.update(seen=True, at=float(p[k + 1]), why="the current %.2f A over the free close's %.2f at %.3f" % (
                cur[k + 1], cf, p[k + 1]))
            return out
    out.update(seen=False, why="no slowing under %.2f x or current over %.2f A + %.2f between %.3f and %.3f (%d "
               "samples there)" % (float(cfg_contact.slow_frac), cf, float(cfg_contact.current_rise_a), touch, limit,
                                   int(zone.sum())))
    return out


def seen_between_fingers(robot, arm, h: Handle) -> tuple[bool | None, str]:
    """The wrist camera: SAM3's can mask over where the can's grip point (h.p, the grip's own height and a little
    above it) projects in the colour frame -- True / False, or None (it projects outside the frame)."""
    from rammp_feeding import scene
    c = C()
    q = arm.q()
    o, Rc = scene.camera_pose(arm, q)
    K = arm.cam.colour
    pix = []
    for dz in (0.0, 0.015, 0.03):
        v = Rc.T @ (np.asarray(h.p, float) + np.array([0.0, 0.0, dz]) - o)
        if v[2] <= 0.01:
            continue
        u, w = K.fx * v[0] / v[2] + K.cx, K.fy * v[1] / v[2] + K.cy
        if 0 <= u < K.width and 0 <= w < K.height:
            pix.append((int(u), int(w)))
    if not pix:
        return None, "the can's grip point projects outside the wrist camera's frame"
    dets = robot.detect("camera", [str(p) for p in c.prompts], float(c.score_threshold))
    for d in dets:
        m = np.asarray(d.mask, bool)
        if any(m[w, u] for u, w in pix):
            return True, "SAM3 %r %.2f over the can's grip point" % (d.label, d.score)
    return False, "no SAM3 can mask over the can's grip point (%d mask(s))" % len(dets)


def let_go_and_back_out(arm, h: Handle, grip) -> None:
    """The fingers opened off the can, backed out level the way they came in, up, closed again (gripper_closed: the
    planned moves after keep them as the planner's model has them)."""
    from rammp_drinking.actions import out_of_handle
    g = C().grip
    grip(float(g.open), float(g.speed), float(g.force))
    out_of_handle(arm, h, down=False)
    grip(float(G().gripper_closed))


def squeeze(robot, arm, h: Handle, grip) -> tuple[float | None, bool]:
    """The fingers closed on the can (module docstring) -> (where they stopped, at the limit). A miss: opened, backed
    out, up, closed; MoveError ("missed the can")."""
    g, c = C().grip, C()
    tgt = target()
    touch = position_for(2 * float(c.radius_m) + float(g.wide_m))
    limit = tgt - float(g.limit_band)
    with Trace(getattr(grip, "state", None)) as tr:
        at = grip(tgt, float(g.speed), float(g.force))
    HS, now = G().get("hold_settle", None), getattr(grip, "position", None)
    if at is not None and now is not None and HS is not None and float(HS.window_s) > 0:
        from rammp_feeding.fork import settled_fingers
        first = at
        at, still = settled_fingers(now, float(HS.window_s), float(HS.band), float(HS.timeout_s))
        at = first if at is None else at
        if not still:
            let_go_and_back_out(arm, h, grip)
            raise raised_by("gripper", MoveError)("missed the can: the fingers still moving %.1f s after they first "
                                                  "stopped (%.2f, now %.2f) -- opened and backed out"
                                                  % (float(HS.timeout_s), first, at))
    ct = contact(tr.samples, touch, limit, g.contact) if bool(g.contact.get("use", True)) else \
        dict(seen=None, why="can.grip.contact.use false", n=len(tr.samples), peak_current=None)
    ev = dict(at=at, gap_mm=None if at is None else round(1000 * gap_at(at), 1), target=round(tgt, 4),
              touch=round(touch, 4), limit=round(limit, 4), force=float(g.force), contact=ct["seen"],
              contact_at=ct.get("at"), contact_why=ct.get("why"), peak_current=ct.get("peak_current"),
              free_speed=ct.get("free_speed"), free_current_p95=ct.get("free_current_p95"), samples=ct.get("n"))
    if at is None:
        record.event("can_squeeze", ok=None, **ev)
        log.info("    the arm node serves no gripper position: the squeeze is not checked")
        return None, False
    words = "the fingers stopped at %.3f, the pads %.0f mm apart" % (at, 1000 * gap_at(at))
    if at < touch:
        record.event("can_squeeze", ok=False, verdict="wide", **ev)
        let_go_and_back_out(arm, h, grip)
        raise raised_by("gripper", MoveError)("missed the can: %s, wider than the can's %.0f mm (+ %.0f) -- on "
                                              "something else; opened and backed out" % (
                                                  words, 2000 * float(c.radius_m), 1000 * float(g.wide_m)))
    if at < limit:
        record.event("can_squeeze", ok=True, verdict="stopped_by_can", **ev)
        log.info("    held: %s, short of the %.0f mm limit (%.3f)", words, 1000 * float(g.target_gap_m), tgt)
        return at, False
    by = "the close's trace: %s" % ct.get("why")
    seen = ct["seen"]
    if seen is None and bool(g.get("camera_check", True)):
        cam, why = seen_between_fingers(robot, arm, h)
        by = "no usable trace (%s); the wrist camera: %s" % (ct.get("why"), why)
        seen = cam
        ev.update(camera=cam, camera_why=why)
    if not seen:
        record.event("can_squeeze", ok=False, verdict="limit_no_contact", by=by, **ev)
        let_go_and_back_out(arm, h, grip)
        raise raised_by("gripper", MoveError)("missed the can: %s, at the %.0f mm limit, and no contact on the way (%s) "
                                              "-- opened and backed out" % (words, 1000 * float(g.target_gap_m), by))
    record.event("can_squeeze", ok=True, verdict="limit_contact", by=by, **ev)
    log.info("    held at the limit: %s (the %.0f mm target), contact seen -- %s", words, 1000 * float(g.target_gap_m),
             by)
    return at, True


def limit_recheck(robot, arm, h: Handle, where: str) -> None:
    """Held at the limit (s["held_at_limit"]): the fingers cannot show a slip (they are at the target either way), so
    the wrist camera looks for the can between them again (can.grip.limit_recheck): not seen -- logged and an event;
    with fail: true, the can not held (actions.CupLost)."""
    R = C().grip.get("limit_recheck", None) or {}
    if not bool(R.get("use", True)):
        return
    from rammp_drinking.handle import handle_in_tool, nominal
    T, Rt = arm.tool()
    X = handle_in_tool(h if h is not None else nominal())
    p = T + Rt @ X[:3, 3]
    seen, why = seen_between_fingers(robot, arm, Handle(p, h.R if h is not None else np.eye(3)))
    record.event("can_limit_recheck", where=where, seen=seen, why=why)
    if seen is False:
        log.warning("    the can between the fingers %s: NOT seen by the wrist camera (%s)", where, why)
        if bool(R.get("fail", False)):
            from rammp_drinking.actions import CupLost
            raise CupLost("%s: the can is not held -- held at the fingers' limit and the wrist camera no longer sees "
                          "it between them (%s)" % (where, why))
    else:
        log.info("    the can between the fingers %s: %s", where, why)
