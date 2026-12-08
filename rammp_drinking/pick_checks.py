"""The pick's checks that the hand-run sequence on Snorlax proved (2026-12-07), each behind its own drinking.grasp key:

  arm_shape     the arm's shape above the handle chosen for the whole way down, in and up (not only where the planner's
                path ends): every point of the straights it then runs (Arm.line, the same IK path Arm.straight runs) at
                least min_margin_deg from every joint limit -- the nearest such shape to the arm's own
  centre_check  at pre, the wrist camera's colour frame: the handle's two blue posts on the image row of the closed
                fingers' line where it meets the handle's face, the fingers' offset across from their middle
  seat          where the fingers stopped as they opened in the handle, sorted: seated, too deep, too shallow, on a
                flank, missed
  open_hold     the fingers opened fully: held only where the force on the tool shows the handle bearing on them
                (the lift's weight check then decides)

Pure numpy / OpenCV: no ROS (the offline tests load it). actions.pick_up calls them.
"""

from __future__ import annotations

import logging

import numpy as np

from rammp_feeding.geometry import max_step

log = logging.getLogger("rammp")

# The checks' own defaults, the same as config/drinking.yaml's (a test holds them equal): a development overlay of this
# package's code alone (<state_dir>/dev/rammp_drinking, no config/) loads the installed image's drinking.yaml, which may
# not have these keys yet -- absent, the robot-proven values, never silently off. A site's value (local.yaml,
# RAMMP_SET) goes over them; insert_guard_n: null and <name>.use: false turn them off.
DEFAULTS = {
    "arm_shape": dict(use=True, min_margin_deg=28.0, seeds=80, spread_deg=35.0),
    "centre_check": dict(use=False, camera_offset_m=0.006, tol_m=0.002, max_corrections=2, hsv_min=[95, 120, 60],
                         hsv_max=[125, 255, 255]),
    "seat": dict(use=True, stop_min=0.49, stop_max=0.545, max_up_n=None, shallow_min=0.72, deep_min=0.79,
                 retry=dict(use=True, jiggle_tries=3, step_m=0.004, fine_step_m=0.002, max_tries=3, max_shift_m=0.008,
                            stall_tol=0.0)),
    "open_hold": dict(use=True, min_n=2.0),
}
INSERT_GUARD_N = 2.5
FAST = dict(approach_fast_mps=0.04, slow_within_m=0.030, fingertip_m=0.048)   # (the fast way in and the way out)
DEPTH_KINDS = ("flank", "too_shallow", "too_deep")    # (seat kinds a depth change or a jiggle may fix)


def setting(G, name: str) -> dict:
    """drinking.grasp.<name> (arm_shape, centre_check, seat, open_hold) over DEFAULTS[name]."""
    d = dict(DEFAULTS[name])
    for k, v in dict(G.get(name, None) or {}).items():
        d[k] = dict(d[k], **dict(v)) if isinstance(d.get(k), dict) and v is not None else v   # (one level down: retry)
    return d


def fast(G, key: str):
    """drinking.grasp.<key> of FAST (approach_fast_mps, slow_within_m, fingertip_m): absent, FAST's (an overlay over an
    image's drinking.yaml without them: 2026-12-07 the closed fingers' way out ran at approach_mps, 13.3 s, not 3.5);
    approach_fast_mps null: None (all slow, as before)."""
    v = G.get(key, FAST[key])
    return None if v is None else float(v)


def insert_guard_n(G) -> float | None:
    """drinking.grasp.insert_guard_n: absent, INSERT_GUARD_N; null or <= 0, None (no guard)."""
    v = G.get("insert_guard_n", INSERT_GUARD_N)
    return None if v is None or float(v) <= 0 else float(v)


# ------------------------------------------------------------------ arm_shape
def chain_margin(arm, q_above, P, rise_m: float, step_m: float = 0.005) -> float | None:
    """The least joint-limit margin (deg) along the pick's straights from q_above: down to pre, into the handle
    (inside_bottom), up under its top (inside_top) and the lift (lifted) -- each Arm.line, the IK path Arm.straight
    runs. None where one has no continuous IK path."""
    q, m = list(q_above), arm.margin(q_above)
    for k in ("pre", "inside_bottom", "inside_top", "lifted"):
        path, _, _ = arm.line(q, *P[k], step_m)
        if path is None:
            return None
        m = min(m, min(arm.margin(p) for p in path))
        q = path[-1]
    return float(m)


def arm_shape(arm, P, rise_m: float, q0, seeds_deg, min_margin_deg: float, floor_deg: float, n_random: int = 80,
              spread_deg: float = 35.0, rng_seed: int = 1, distinct_deg: float = 5.0) -> tuple[list[float] | None, dict]:
    """The arm's shape grasp.rise_m above pre: IK from q0 (the arm's joints now), the configured seeds and n_random
    seeds scattered spread_deg round q0 (a fixed draw: the same answer each time); the distinct ones at least
    min_margin_deg from every limit tried nearest q0 first, the first whose whole chain (chain_margin) keeps
    min_margin_deg taken. None keeps it: the roomiest chain at least floor_deg (grasp.min_limit_margin_deg), logged.
    Uses vectorized batched IK/chain checks when arm.kin is a 7-DoF Chain (~50-200x faster).
    -> (joints or None, {margin, step_deg, tried, solutions, roomy})."""
    from rammp_drinking import batch_ik

    above = (P["pre"][0] + np.array([0.0, 0.0, float(rise_m)]), P["pre"][1])
    rng = np.random.default_rng(int(rng_seed))
    q0 = [float(v) for v in q0]
    det_seeds = [q0, *[list(map(float, s)) for s in seeds_deg]]
    bk = batch_ik.for_arm(arm)

    if bk is not None:
        return _arm_shape_batched(arm, bk, above, P, rise_m, q0, det_seeds, min_margin_deg, floor_deg,
                                  n_random, spread_deg, rng, distinct_deg)

    # Serial fallback for mock/fake arm objects in unit tests without a 7-DoF Chain
    sols: list[list[float]] = []

    def _add_seeds(seed_list):
        for sd in seed_list:
            q = arm.ik(*above, sd)
            if q is None or arm.margin(q) < float(floor_deg) or any(max_step(q, s) < distinct_deg for s in sols):
                continue
            sols.append(q)

    def _try_roomy(start_idx: int, info: dict, fine: dict):
        for i in range(start_idx, len(sols)):
            q = sols[i]
            if arm.margin(q) < float(min_margin_deg):
                continue
            info["tried"] += 1
            rough = chain_margin(arm, q, P, rise_m, step_m=0.02)
            if rough is not None and rough < float(min_margin_deg):
                continue
            fine[i] = m = chain_margin(arm, q, P, rise_m)
            if m is not None and m >= float(min_margin_deg):
                info.update(solutions=len(sols), margin=m, step_deg=max_step(q0, q), roomy=True)
                return q
        return None

    _add_seeds(det_seeds)
    sols.sort(key=lambda q: max_step(q0, q))
    info = dict(solutions=len(sols), tried=0, margin=None, step_deg=None, roomy=False)
    fine: dict[int, float | None] = {}
    hit = _try_roomy(0, info, fine)
    if hit is not None:
        return hit, info

    rand_seeds = [list(np.asarray(q0) + rng.normal(0.0, float(spread_deg), 7)) for _ in range(int(n_random))]
    if rand_seeds:
        prev_n = len(sols)
        _add_seeds(rand_seeds)
        if len(sols) > prev_n:
            tail = sorted(sols[prev_n:], key=lambda q: max_step(q0, q))
            sols[prev_n:] = tail
            info["solutions"] = len(sols)
            hit = _try_roomy(prev_n, info, fine)
            if hit is not None:
                return hit, info

    info["solutions"] = len(sols)
    best_m: float | None = None
    best_i: int | None = None
    for i, m in fine.items():
        if m is not None and (best_m is None or m > best_m):
            best_m, best_i = m, i
    order = sorted((i for i in range(len(sols)) if i not in fine), key=lambda i: arm.margin(sols[i]), reverse=True)
    for i in order:
        q = sols[i]
        ub = arm.margin(q)
        if best_m is not None and ub <= best_m:
            break
        if ub < float(floor_deg):
            break
        rough = chain_margin(arm, q, P, rise_m, step_m=0.02)
        if rough is None or (best_m is not None and rough <= best_m) or rough < float(floor_deg):
            continue
        m = chain_margin(arm, q, P, rise_m)
        fine[i] = m
        if m is not None and (best_m is None or m > best_m):
            best_m, best_i = m, i
    if best_m is None or best_i is None:
        return None, info
    info.update(margin=best_m, step_deg=max_step(q0, sols[best_i]))
    return (sols[best_i] if best_m >= float(floor_deg) else None), info


def _arm_shape_batched(arm, bk, above, P, rise_m: float, q0: list[float], det_seeds: list[list[float]],
                       min_margin_deg: float, floor_deg: float, n_random: int, spread_deg: float,
                       rng, distinct_deg: float) -> tuple[list[float] | None, dict]:
    """Vectorized batched implementation of arm_shape using BatchKinematics."""
    from rammp_feeding.config import cfg
    max_travel = float(cfg.get("motion.free_space.max_joint_travel_deg", 200.0) or 200.0) - 10.0
    T_wps = [above[0], P["pre"][0], P["inside_bottom"][0], P["inside_top"][0], P["lifted"][0]]
    R_wps = [above[1], P["pre"][1], P["inside_bottom"][1], P["inside_top"][1], P["lifted"][1]]
    info = dict(solutions=0, tried=0, margin=None, step_deg=None, roomy=False)
    sols: list[list[float]] = []

    def _dedup_add(q_arr: np.ndarray, ok_arr: np.ndarray) -> int:
        added = 0
        for idx in np.nonzero(ok_arr)[0]:
            q = [float(v) for v in q_arr[idx]]
            if arm.margin(q) < float(floor_deg) or any(max_step(q, s) < distinct_deg for s in sols):
                continue
            sols.append(q)
            added += 1
        return added

    def _check_roomy_batch(cand_indices: list[int]):
        """Batch-evaluate candidates >= min_margin_deg nearest q0 first (preferring <= max_travel)."""
        elig = [i for i in cand_indices if arm.margin(sols[i]) >= float(min_margin_deg)]
        if not elig:
            return None
        q_mat = np.array([sols[i] for i in elig], float)
        _, ok_r, m_r = bk.chain_batch(q_mat, T_wps, R_wps, step_m=0.02, floor_deg=float(min_margin_deg))
        info["tried"] += len(elig)
        surv = [elig[k] for k in range(len(elig)) if ok_r[k] and m_r[k] >= float(min_margin_deg)]
        within = [i for i in surv if max_step(q0, sols[i]) <= max_travel]
        for i in (within or surv):
            m = chain_margin(arm, sols[i], P, rise_m)
            if m is not None and m >= float(min_margin_deg):
                info.update(solutions=len(sols), margin=m, step_deg=max_step(q0, sols[i]), roomy=True)
                return sols[i]
        return None

    # 1. Fast batched deterministic seeds pass
    q_det, ok_det = bk.ik_batch(above[0], above[1], np.array(det_seeds, float))
    _dedup_add(q_det, ok_det)
    sols.sort(key=lambda q: max_step(q0, q))
    info["solutions"] = len(sols)
    hit = _check_roomy_batch(list(range(len(sols))))
    if hit is not None:
        return hit, info

    # 2. Batched random seeds fallback (all n_random seeds solved simultaneously in ONE call)
    if int(n_random) > 0:
        rand_mat = np.asarray(q0, float)[None, :] + rng.normal(0.0, float(spread_deg), (int(n_random), 7))
        q_rnd, ok_rnd = bk.ik_batch(above[0], above[1], rand_mat)
        prev_n = len(sols)
        _dedup_add(q_rnd, ok_rnd)
        if len(sols) > prev_n:
            tail = sorted(sols[prev_n:], key=lambda q: max_step(q0, q))
            sols[prev_n:] = tail
            info["solutions"] = len(sols)
            hit = _check_roomy_batch(list(range(prev_n, len(sols))))
            if hit is not None:
                return hit, info

    info["solutions"] = len(sols)
    if not sols:
        return None, info

    # 3. Batched fallback: stay within max_joint_travel_deg when possible, and prefer nearest within 2.5 deg of peak
    # margin so a 0.1 deg margin gain never triggers a 227 deg elbow flip that Arm.travel() rejects.
    q_all = np.array(sols, float)
    _, ok_r, m_r = bk.chain_batch(q_all, T_wps, R_wps, step_m=0.02, floor_deg=float(floor_deg))
    surv = [i for i in range(len(sols)) if ok_r[i] and m_r[i] >= float(floor_deg)]
    if not surv:
        return None, info
    within = [i for i in surv if max_step(q0, sols[i]) <= max_travel]
    pool = within if within else surv
    peak = max(float(m_r[i]) for i in pool)
    near_peak = sorted((i for i in pool if float(m_r[i]) >= peak - 2.5), key=lambda i: max_step(q0, sols[i]))
    rest = sorted((i for i in pool if float(m_r[i]) < peak - 2.5), key=lambda i: float(m_r[i]), reverse=True)
    for i in near_peak + rest:
        m = chain_margin(arm, sols[i], P, rise_m)
        if m is not None and m >= float(floor_deg):
            info.update(margin=m, step_deg=max_step(q0, sols[i]))
            return sols[i], info
    return None, info


# ------------------------------------------------------------------ centre_check
def _px(p, o, Rc, intr) -> tuple[float, float, float]:
    v = Rc.T @ (np.asarray(p, float) - o)
    return intr.fx * v[0] / v[2] + intr.cx, intr.fy * v[1] / v[2] + intr.cy, float(v[2])


def centre_error(rgb: np.ndarray, o, Rc, intr, h, T, R, hsv_min=(95, 120, 60), hsv_max=(125, 255, 255),
                 min_run_px: int = 4) -> tuple[float | None, dict]:
    """The closed fingers' offset across the handle's window, measured in the wrist camera's colour frame rgb (camera
    at o, R base <- optical Rc, colour intrinsics intr) with the tool at (T, R): the fingers' line (the tool's z) where
    it meets the handle's face, projected; on that image row the blue runs (hsv_min..hsv_max, OpenCV's 0-180 hue) --
    the outermost two are the posts, the window's middle between their inner edges. -> (metres the fingers are toward
    the handle's -y of that middle, as projected -- grasp.centre_check.camera_offset_m is this projection's own
    error; None where the posts are not both seen, {row, posts_px, middle_px, fingers_px, px_per_mm})."""
    import cv2
    o, Rc, T, R = (np.asarray(v, float) for v in (o, Rc, T, R))
    d_face = float((h.p - T) @ R[:, 2])                      # the handle's face this far ahead along the tool's z
    at_face = T + R[:, 2] * d_face
    fu, fv, depth = _px(at_face, o, Rc, intr)
    a = _px(at_face + 0.005 * h.R[:, 1], o, Rc, intr)[0]      # 10 mm across the face, the handle's +y to its -y
    b = _px(at_face - 0.005 * h.R[:, 1], o, Rc, intr)[0]
    pxmm = (b - a) / 10.0                                     # (signed: + where the handle's -y is image-right)
    H, W = rgb.shape[:2]
    row = int(round(fv))
    info = dict(row=row, fingers_px=round(fu, 1), px_per_mm=round(pxmm, 3), face_m=round(d_face, 4))
    if depth <= 0 or not 0 <= row < H or abs(pxmm) < 1e-6:
        info["why"] = "the fingers' line is not in the frame (row %d of %d)" % (row, H)
        return None, info
    hsv = cv2.cvtColor(np.ascontiguousarray(np.clip(rgb[..., :3], 0, 255).astype(np.uint8)), cv2.COLOR_RGB2HSV)
    lo, hi = np.asarray(hsv_min, np.uint8), np.asarray(hsv_max, np.uint8)
    blue = np.all((hsv[row] >= lo) & (hsv[row] <= hi), axis=1)
    c = np.where(blue)[0]
    runs = [r for r in (np.split(c, np.where(np.diff(c) > 1)[0] + 1) if len(c) else []) if len(r) >= min_run_px]
    info["runs_px"] = [(int(r[0]), int(r[-1])) for r in runs]
    if len(runs) < 2:
        info["why"] = "%d blue run(s) on row %d, not the handle's two posts" % (len(runs), row)
        return None, info
    # Pick the innermost blue runs straddling the projected fingers column `fu` so a background blue object
    # (e.g. the blue feeding bowl behind the cup handle) is never mistaken for an outer handle post.
    left_runs = [r for r in runs if int(r[-1]) < fu]
    right_runs = [r for r in runs if int(r[0]) > fu]
    if left_runs and right_runs:
        left, right = int(left_runs[-1][-1]), int(right_runs[0][0])
    else:
        left, right = int(runs[0][-1]), int(runs[-1][0])     # fallback when fingers are outside both posts
    mid = 0.5 * (left + right)
    info.update(posts_px=[left, right], middle_px=mid, window_mm=round(abs(right - left) / abs(pxmm), 1))
    return float((fu - mid) / pxmm) / 1000.0, info


# ------------------------------------------------------------------ seat
SEAT_WORDS = {
    "too_deep": "too deep: the mount block on the handle's ribs",
    "too_shallow": "too shallow: the fingertips short of the handle's posts",
    "flank": "on a flank of the handle, off its middle",
    "pushing": "pushing up on the handle",
}


def seat_verdict(at: float | None, push_n: float | None, S) -> tuple[bool, str, str]:
    """Where the opened fingers stopped (at, 0 open .. 1 closed) and their push up on the tool (push_n, N; None: not
    read), against drinking.grasp.seat: (seated?, kind, words). Kinds: seated (stop_min..stop_max and at most max_up_n
    up), pushing (in that band, more up), too_deep (at least deep_min), too_shallow (at least shallow_min), flank
    (between stop_max and shallow_min), missed (under stop_min: opened wider than the handle), unchecked (no position
    served). Snorlax 2026-12-07: 0.81-0.83 too deep, 0.74-0.78 too shallow, 0.58-0.70 on a flank, 0.49-0.545 seated."""
    if at is None:
        return True, "unchecked", "no gripper position served: the seat not checked"
    lo, hi = float(S.get("stop_min", 0.49)), float(S.get("stop_max", 0.545))
    deep, shallow = float(S.get("deep_min", 0.79)), float(S.get("shallow_min", 0.72))
    up = S.get("max_up_n", None)
    band = "seated is %.2f-%.3g" % (lo, hi)
    if lo <= at <= hi:
        if up is not None and push_n is not None and push_n > float(up):
            return False, "pushing", "the fingers stopped at %.2f (%s) but push %.1f N up on the handle (at most " \
                "%.1f): %s" % (at, band, push_n, float(up), SEAT_WORDS["pushing"])
        return True, "seated", "the fingers stopped at %.2f (%s)%s" % (
            at, band, "" if push_n is None else ", %+.1f N up" % push_n)
    if at < lo:
        return False, "missed", "the fingers opened to %.2f, wider than the handle (%s)" % (at, band)
    kind = "too_deep" if at >= deep else "too_shallow" if at >= shallow else "flank"
    return False, kind, "the fingers stopped at %.2f (%s): %s" % (at, band, SEAT_WORDS[kind])


# ------------------------------------------------------------------ open hold
def open_hold(at: float, df, S) -> tuple[bool, float | None, str]:
    """The fingers opened fully (at, within grasp.lock_margin of gripper_open) and the force on the tool's change from
    the closed fingers before they opened to now (df: [fx fy fz] N, the arm driver's /ee_state estimate at the same
    pose; None: not read) against drinking.grasp.open_hold: (held?, |df| or None, words). Held where open_hold.use and
    |df| >= min_n: the handle bearing on the opened fingers (the owner's rule, 2026-12-08: fully open AND the force);
    the lift's still weight check then decides (actions.pick_up runs it for such a hold even with lift_check off). The
    whole change, not only its up part: a finger bearing on a post pushes across. Snorlax 2026-12-08 (trial 21) never
    read it at a full opening (the miss raised first); its still-arm readings vary up to 1.0-1.2 N, the in-band seat
    read -1.0 N up, so min_n (2.0) sits over that noise -- a guess the lift's check backs, not a measured separation."""
    if df is None:
        return False, None, "no force read at the opening: not judged"
    n = float(np.linalg.norm(np.asarray(df, float)[:3]))
    if not bool(S.get("use", True)):
        return False, n, "%.1f N on them (drinking.grasp.open_hold off)" % n
    least = float(S.get("min_n", 2.0))
    if n >= least:
        return True, n, "%.1f N on them (at least %.1f): the handle bearing on the opened fingers" % (n, least)
    return False, n, "%.1f N on them (at least %.1f for the handle bearing on them): nothing between them" % (n, least)
