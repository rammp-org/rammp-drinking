"""Pick checks for drinking: continuous arm-shape selection above the handle, insert force guard, and fast-approach config.

Pure numpy: no ROS (the offline tests load it). actions.pick_up calls them.
"""

from __future__ import annotations

import logging

import numpy as np

from rammp_feeding.geometry import max_step

log = logging.getLogger("rammp")

DEFAULTS = {
    "arm_shape": dict(
        min_margin_deg=28.0,
        seeds=80,
        spread_deg=35.0,
        approach_yaws_deg=[-6.0, 6.0, -12.0, 12.0, -16.0, 16.0, -20.0, 20.0],
        yaw_fallback_margin_deg=4.0,
    ),
}
INSERT_GUARD_N = 2.5
FAST = dict(approach_fast_mps=0.04, slow_within_m=0.030, fingertip_m=0.048)


def setting(G, name: str) -> dict:
    """drinking.grasp.<name> over DEFAULTS[name]."""
    d = dict(DEFAULTS[name])
    for k, v in dict(G.get(name, None) or {}).items():
        d[k] = dict(d[k], **dict(v)) if isinstance(d.get(k), dict) and v is not None else v
    return d


def fast(G, key: str):
    """drinking.grasp.<key> of FAST (approach_fast_mps, slow_within_m, fingertip_m); approach_fast_mps null -> None."""
    v = G.get(key, FAST[key])
    return None if v is None else float(v)


def insert_guard_n(G) -> float | None:
    """drinking.grasp.insert_guard_n: absent -> INSERT_GUARD_N; null or <= 0 -> None."""
    v = G.get("insert_guard_n", INSERT_GUARD_N)
    return None if v is None or float(v) <= 0 else float(v)


# ------------------------------------------------------------------ arm_shape
def _clears_table(arm, qs: list) -> bool:
    """Whether every arm/forearm sphere over the table footprint stays above the table surface at the given joint
    states. Prevents arm_shape from picking an elbow-down random seed whose forearm dips through the table (which
    otherwise has a larger joint-limit margin than elbow-up seeds, then stalls or fails check_world at pre/insert).
    Returns True for mock arms without `kin` or when no table height is configured."""
    kin = getattr(arm, "kin", None)
    if kin is None or not hasattr(kin, "link_poses"):
        return True
    try:
        from rammp_drinking.mug import _arm_spheres_at, cup_table
        th, ext = cup_table()
    except Exception:  # noqa: BLE001
        return True
    if th is None or ext is None:
        return True
    tz = float(th)
    x0, x1 = float(ext["x"][0]), float(ext["x"][1])
    y0, y1 = float(ext["y"][0]), float(ext["y"][1])
    for q in qs:
        for p, r in _arm_spheres_at(kin, q):
            if (x0 - r <= p[0] <= x1 + r) and (y0 - r <= p[1] <= y1 + r) and (p[2] - r < tz):
                return False
    return True


def chain_margin(arm, q_above, P, step_m: float = 0.005) -> float | None:
    """Least joint-limit margin (deg) along the pick's straight moves from q_above: down to pre, into the handle
    (inside_bottom), up under its top (inside_top), and lifted. None if any segment has no continuous IK path or
    dips an arm link below the table surface."""
    q, m = list(q_above), arm.margin(q_above)
    key_qs = [q]
    for k in ("pre", "inside_bottom", "inside_top", "lifted"):
        path, _, _ = arm.line(q, *P[k], step_m)
        if path is None:
            return None
        m = min(m, min(arm.margin(p) for p in path))
        q = path[-1]
        key_qs.append(q)
    if not _clears_table(arm, key_qs):
        return None
    return float(m)


def arm_shape(arm, P, rise_m: float, q0, seeds_deg, min_margin_deg: float = 28.0, n_random: int = 80,
              spread_deg: float = 35.0, rng_seed: int = 1, distinct_deg: float = 5.0) -> tuple[list[float] | None, dict]:
    """Choose the arm shape grasp.rise_m above pre whose full straight chain (above -> pre -> inside_bottom ->
    inside_top -> lifted) is continuous within joint limits (0 deg hard floor). Prefers a shape keeping >=
    min_margin_deg nearest q0, else the roomiest continuous chain within max_joint_travel_deg.
    -> (joints or None, {margin, step_deg, tried, solutions, roomy})."""
    from rammp_drinking import batch_ik

    above = (P["pre"][0] + np.array([0.0, 0.0, float(rise_m)]), P["pre"][1])
    rng = np.random.default_rng(int(rng_seed))
    q0 = [float(v) for v in q0]
    det_seeds = [q0, *[list(map(float, s)) for s in seeds_deg]]
    bk = batch_ik.for_arm(arm)

    if bk is not None:
        return _arm_shape_batched(arm, bk, above, P, q0, det_seeds, min_margin_deg,
                                  n_random, spread_deg, rng, distinct_deg)

    # Serial fallback for mock/fake arm objects in unit tests without a 7-DoF Chain
    sols: list[list[float]] = []

    def _add_seeds(seed_list):
        for sd in seed_list:
            q = arm.ik(*above, sd)
            if q is None or arm.margin(q) < 0.0 or any(max_step(q, s) < distinct_deg for s in sols):
                continue
            sols.append(q)

    def _try_roomy(start_idx: int, info: dict, fine: dict):
        for i in range(start_idx, len(sols)):
            q = sols[i]
            if arm.margin(q) < float(min_margin_deg):
                continue
            info["tried"] += 1
            rough = chain_margin(arm, q, P, step_m=0.02)
            if rough is not None and rough < float(min_margin_deg):
                continue
            fine[i] = m = chain_margin(arm, q, P)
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
            sols[prev_n:] = sorted(sols[prev_n:], key=lambda q: max_step(q0, q))
            info["solutions"] = len(sols)
            hit = _try_roomy(prev_n, info, fine)
            if hit is not None:
                return hit, info

    info["solutions"] = len(sols)
    best_m: float | None = None
    best_i: int | None = None
    for i, m in fine.items():
        if m is not None and m >= 0.0 and (best_m is None or m > best_m):
            best_m, best_i = m, i
    order = sorted((i for i in range(len(sols)) if i not in fine), key=lambda i: arm.margin(sols[i]), reverse=True)
    for i in order:
        q = sols[i]
        ub = arm.margin(q)
        if (best_m is not None and ub <= best_m) or ub < 0.0:
            break
        rough = chain_margin(arm, q, P, step_m=0.02)
        if rough is None or (best_m is not None and rough <= best_m) or rough < 0.0:
            continue
        m = chain_margin(arm, q, P)
        fine[i] = m
        if m is not None and m >= 0.0 and (best_m is None or m > best_m):
            best_m, best_i = m, i
    if best_m is None or best_i is None:
        return None, info
    info.update(margin=best_m, step_deg=max_step(q0, sols[best_i]))
    return sols[best_i], info


def reachable(arm, P, rise_m: float, q0, seeds_deg, floor_deg: float = 0.0, n_random: int = 80,
              spread_deg: float = 35.0, rng_seed: int = 1, distinct_deg: float = 5.0,
              deadline: float | None = None) -> bool | None:
    """Whether any arm shape reaches P's full chain with margin >= floor_deg (stopping on the first hit, or None
    if deadline passed). Used by can.reach() to pick the first reachable approach turn."""
    import time as _time
    above = (P["pre"][0] + np.array([0.0, 0.0, float(rise_m)]), P["pre"][1])
    rng = np.random.default_rng(int(rng_seed))
    q0 = [float(v) for v in q0]
    seeds = [q0, *[list(map(float, s)) for s in seeds_deg]] + [
        list(np.asarray(q0) + rng.normal(0.0, float(spread_deg), 7)) for _ in range(int(n_random))
    ]
    seen: list[list[float]] = []
    for sd in seeds:
        if deadline is not None and _time.time() >= deadline:
            return None
        q = arm.ik(*above, sd)
        if q is None or arm.margin(q) < float(floor_deg) or any(max_step(q, s) < distinct_deg for s in seen):
            continue
        seen.append(q)
        m = chain_margin(arm, q, P)
        if m is not None and m >= float(floor_deg):
            return True
    return False


def _arm_shape_batched(arm, bk, above, P, q0: list[float], det_seeds: list[list[float]],
                       min_margin_deg: float, n_random: int, spread_deg: float,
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
            if arm.margin(q) < 0.0 or any(max_step(q, s) < distinct_deg for s in sols):
                continue
            sols.append(q)
            added += 1
        return added

    def _check_roomy_batch(cand_indices: list[int]):
        elig = [i for i in cand_indices if arm.margin(sols[i]) >= float(min_margin_deg)]
        if not elig:
            return None
        q_mat = np.array([sols[i] for i in elig], float)
        _, ok_r, m_r = bk.chain_batch(q_mat, T_wps, R_wps, step_m=0.02, floor_deg=float(min_margin_deg))
        info["tried"] += len(elig)
        surv = [elig[k] for k in range(len(elig)) if ok_r[k] and m_r[k] >= float(min_margin_deg)]
        within = [i for i in surv if max_step(q0, sols[i]) <= max_travel]
        for i in (within or surv):
            m = chain_margin(arm, sols[i], P)
            if m is not None and m >= float(min_margin_deg):
                info.update(solutions=len(sols), margin=m, step_deg=max_step(q0, sols[i]), roomy=True)
                return sols[i]
        return None

    q_det, ok_det = bk.ik_batch(above[0], above[1], np.array(det_seeds, float))
    _dedup_add(q_det, ok_det)
    sols.sort(key=lambda q: max_step(q0, q))
    info["solutions"] = len(sols)
    hit = _check_roomy_batch(list(range(len(sols))))
    if hit is not None:
        return hit, info

    if int(n_random) > 0:
        rand_mat = np.asarray(q0, float)[None, :] + rng.normal(0.0, float(spread_deg), (int(n_random), 7))
        q_rnd, ok_rnd = bk.ik_batch(above[0], above[1], rand_mat)
        prev_n = len(sols)
        _dedup_add(q_rnd, ok_rnd)
        if len(sols) > prev_n:
            sols[prev_n:] = sorted(sols[prev_n:], key=lambda q: max_step(q0, q))
            info["solutions"] = len(sols)
            hit = _check_roomy_batch(list(range(prev_n, len(sols))))
            if hit is not None:
                return hit, info

    info["solutions"] = len(sols)
    if not sols:
        return None, info

    # Fallback: pick the roomiest continuous chain within max_joint_travel_deg (preferring nearest within 2.5 deg of peak)
    q_all = np.array(sols, float)
    _, ok_r, m_r = bk.chain_batch(q_all, T_wps, R_wps, step_m=0.02, floor_deg=0.0)
    surv = [i for i in range(len(sols)) if ok_r[i] and m_r[i] >= 0.0]
    if not surv:
        return None, info
    within = [i for i in surv if max_step(q0, sols[i]) <= max_travel]
    pool = within if within else surv
    peak = max(float(m_r[i]) for i in pool)
    near_peak = sorted((i for i in pool if float(m_r[i]) >= peak - 2.5), key=lambda i: max_step(q0, sols[i]))
    rest = sorted((i for i in pool if float(m_r[i]) < peak - 2.5), key=lambda i: float(m_r[i]), reverse=True)
    for i in near_peak + rest:
        m = chain_margin(arm, sols[i], P)
        if m is not None and m >= 0.0:
            info.update(margin=m, step_deg=max_step(q0, sols[i]))
            return sols[i], info
    return None, info
