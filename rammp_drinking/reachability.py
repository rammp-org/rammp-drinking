"""Full-cycle drinking reachability map and live scene-camera overlay (rammp_drinking.reachability).

Computes a fast vectorized 2D reachability map on the cup's table plane in arm_mount frame using batch_ik:
  1. Gaze hover reachability (optical-axis wrist look at cup, above table, within joint margin)
  2. Full straight-line pick + lift chain (above_pre -> pre -> inside_bottom -> inside_top -> lifted) across standard
     front-facing handle turns ([0, -20, +20] deg, green) and turned handles (+-45 deg, amber)
  3. Full-cycle clearance against the cup's table (including lifted mug bottom) and static chair/person boxes

Cached per (table_z, grasp offsets, tool_from_flange) so computing takes ~0.8-1.2 s once and queries take < 1 ms.
ReachView renders the exact non-convex green reachable zone, ~9-12 representative sample markers, sweet-spot target,
and (on refusal) the tapped cup + yellow move arrow onto the live /scene_camera/color/image_raw feed (800x500) and
publishes through RunUI (/engine_overlay/image_raw) while the user repositions the chair or cup.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from rammp_drinking import batch_ik
from rammp_drinking.config import D, captured, cfg
from rammp_drinking.wrist_view import SIZE, image_msg

log = logging.getLogger("rammp")

# Diverse 7-DoF elbow seeds covering near/far +y (left) and -y (right) counter regions on Kinova Gen3 / flatbot
EXTRA_ELBOW_SEEDS: tuple[list[float], ...] = (
    [0.0, 40.0, 0.0, 110.0, 0.0, -60.0, 90.0],
    [0.0, 20.0, 180.0, -120.0, 0.0, 80.0, -90.0],
    [0.0, 30.0, 0.0, 100.0, 0.0, 50.0, 90.0],
    [90.0, -40.0, 90.0, -110.0, -25.0, 50.0, 70.0],
    [50.0, 10.0, 145.0, -135.0, 0.0, 85.0, 88.0],
    [138.0, -54.0, 108.0, -137.0, -174.0, -85.0, -170.0],
    [151.1, 69.3, -83.7, 88.2, -55.1, 71.4, 17.8],       # near/mid-right lobe (y=-0.35..-0.65)
    [123.4, 58.4, -75.9, 68.9, -68.5, 63.3, 17.3],       # far-right lobe (y=-0.50..-0.75)
    [-177.8, 66.0, 101.7, -116.8, 128.0, 85.0, 27.1],    # tight near-right (x=0.35..0.50)
    [8.2, -78.1, -91.7, 105.6, -135.5, -72.7, -16.4],    # near-left lobe (x=0.35..0.50, +y)
)

GREEN_FILL = np.array([40.0, 215.0, 80.0])
GREEN_EDGE = (40, 240, 85)
AMBER_FILL = np.array([255.0, 190.0, 35.0])
AMBER_DOT = (255, 195, 25)
RED_MARK = (240, 65, 65)
ARROW_COL = (255, 230, 50)
CYAN_MARK = (40, 225, 255)
BASE_MARK = (255, 70, 220)   # magenta robot-base center & forward centerline
ARM_AXIS = (225, 235, 245)   # subtle white arm-mount (y=0) centerline


def _static_boxes() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract static seat/person obstacle boxes (centre, half_extents, R) from config if configured."""
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    try:
        layers = cfg.get("world.static", None) or {}
        if not isinstance(layers, dict):
            return out
        for name, items in layers.items():
            if name not in ("seat", "person"):
                continue
            for b in (items or []):
                if not isinstance(b, dict):
                    continue
                pos = b.get("position") or b.get("pose", {}).get("position")
                dims = b.get("dims") or b.get("size")
                if pos is None or dims is None or len(pos) != 3 or len(dims) != 3:
                    continue
                rpy = b.get("rpy_deg") or [0.0, 0.0, 0.0]
                Rb = Rotation.from_euler("xyz", np.radians(np.asarray(rpy, float))).as_matrix()
                out.append((np.asarray(pos, float), 0.5 * np.asarray(dims, float), Rb))
    except Exception:  # noqa: BLE001
        return []
    return out


def diverse_seeds(arm, q0=None, cup_xy=None, yaw_deg=None) -> list[list[float]]:
    """Deterministic seed bank covering sim-mined teacher cup seeds (teacher_seeds.json, when present),
    drink_gaze, home, configured ik_seeds_deg, and +/-y elbow branches."""
    G = D().grasp
    raw: list[list[float]] = []
    if q0 is not None:
        raw.append([float(v) for v in q0])
    try:
        from rammp_feeding import seeds as teacher_seeds
        if cup_xy is not None:
            for phase in ("cup_pre", "cup_top_groove"):
                raw.extend(teacher_seeds.nearest_seeds("drink_cup_seeds", phase, cup_xy, yaw_deg=yaw_deg, k=4))
        else:
            bank = teacher_seeds.load_bank() or {}
            for entry in (bank.get("drink_cup_seeds") or [])[:12]:
                q_pre = (entry.get("seeds") or {}).get("cup_pre")
                if q_pre and len(q_pre) == 7:
                    raw.append([float(v) for v in q_pre])
    except Exception:  # noqa: BLE001
        pass
    for name in ("drink_gaze", "home"):
        try:
            raw.append([float(v) for v in captured(name)])
        except Exception:  # noqa: BLE001
            pass
    for s in (G.get("ik_seeds_deg", None) or []):
        raw.append([float(v) for v in s])
    for s in EXTRA_ELBOW_SEEDS:
        raw.append(list(s))
    # Deduplicate near-identical seeds
    uniq: list[list[float]] = []
    for s in raw:
        if len(s) != 7:
            continue
        if not any(float(np.max(np.abs(((np.array(s) - np.array(u) + 180.0) % 360.0) - 180.0))) < 5.0 for u in uniq):
            uniq.append(s)
    return uniq


@dataclass
class ReachMap:
    xs: np.ndarray                      # (Nx,) x coordinates in arm_mount frame (m)
    ys: np.ndarray                      # (Ny,) y coordinates in arm_mount frame (m)
    table_z: float                      # cup table height in arm_mount frame (m)
    std_margin: np.ndarray              # (Nx, Ny) best joint margin (deg) for standard turns; -1 if unreachable
    wide_margin: np.ndarray             # (Nx, Ny) best joint margin (deg) for +-45 deg turned handle; -1 if unreachable
    best_turn: np.ndarray               # (Nx, Ny) best handle turn (deg) at each cell
    floor_deg: float                    # in-limit joint margin floor (0.0 deg)
    home_tip_m: np.ndarray | None       # (3,) arm tool position at home pose
    sweet_xy: np.ndarray | None         # (2,) centroid of roomy green zone
    compute_s: float                    # wall time to compute (s)

    def green_mask(self, min_margin_deg: float | None = None) -> np.ndarray:
        thr = self.floor_deg if min_margin_deg is None else float(min_margin_deg)
        return self.std_margin >= thr

    def amber_mask(self) -> np.ndarray:
        return (self.std_margin < self.floor_deg) & (self.wide_margin >= self.floor_deg)

    def anchor_points(self) -> list[tuple[float, float, str, float, float]]:
        """Return ~9-12 evenly spaced representative points (x, y, status, best_turn_deg, margin_deg)."""
        nx, ny = len(self.xs), len(self.ys)
        ixs = np.unique(np.linspace(0, nx - 1, min(3, nx)).round().astype(int))
        iys = np.unique(np.linspace(0, ny - 1, min(4, ny)).round().astype(int))
        pts: list[tuple[float, float, str, float, float]] = []
        for ix in ixs:
            for iy in iys:
                sm = float(self.std_margin[ix, iy])
                wm = float(self.wide_margin[ix, iy])
                if sm >= self.floor_deg:
                    st, mg = "green", sm
                elif wm >= self.floor_deg:
                    st, mg = "amber", wm
                else:
                    st, mg = "red", -1.0
                pts.append((float(self.xs[ix]), float(self.ys[iy]), st, float(self.best_turn[ix, iy]), mg))
        return pts

    def check_point(self, xy) -> tuple[str, float, float]:
        """Nearest grid cell lookup: (status 'green'|'amber'|'red', margin_deg, best_turn_deg)."""
        x, y = float(xy[0]), float(xy[1])
        if x < self.xs[0] - 0.05 or x > self.xs[-1] + 0.05 or y < self.ys[0] - 0.05 or y > self.ys[-1] + 0.05:
            return "red", -1.0, 0.0
        ix = int(np.argmin(np.abs(self.xs - x)))
        iy = int(np.argmin(np.abs(self.ys - y)))
        sm = float(self.std_margin[ix, iy])
        wm = float(self.wide_margin[ix, iy])
        if sm >= self.floor_deg:
            return "green", sm, float(self.best_turn[ix, iy])
        if wm >= self.floor_deg:
            return "amber", wm, float(self.best_turn[ix, iy])
        return "red", -1.0, 0.0

    def nearest_green(self, xy, prefer_margin_deg: float = 14.0) -> tuple[np.ndarray | None, float]:
        """Return (nearest green (x, y), distance_m), preferring roomy cells (>= prefer_margin_deg) when available."""
        p = np.asarray(xy, float)[:2]
        mask = self.green_mask(prefer_margin_deg)
        if not np.any(mask):
            mask = self.green_mask(self.floor_deg)
        if not np.any(mask):
            return None, float("inf")
        ixs, iys = np.nonzero(mask)
        cand = np.stack([self.xs[ixs], self.ys[iys]], axis=1)
        dists = np.linalg.norm(cand - p[None, :], axis=1)
        k = int(np.argmin(dists))
        return cand[k].copy(), float(dists[k])


def nominal_handle(xy, turn_deg: float = 0.0):
    """Synthesize a nominal upright handle at cup xy facing straight back (-x), rotated by turn_deg about +z."""
    from rammp_drinking import gaze
    from rammp_drinking.handle import Handle
    from rammp_drinking import vessel
    from rammp_drinking.mug import cup_table
    M = vessel.M()
    tz = cup_table()[0]
    z = (0.0 if tz is None else float(tz)) + float(M.get("handle_centre_above_bottom_m", 0.075) or 0.075)
    R = gaze._rz(turn_deg) @ np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    v = M.handle_to_axis_m
    off = R @ np.asarray(v, float) if isinstance(v, (list, tuple)) else -R[:, 2] * float(v)
    return Handle(np.array([float(xy[0]), float(xy[1]), z]) - off, R)


def compute_reach_map(arm, nx: int = 8, ny: int = 13) -> ReachMap | None:
    """Compute a full-cycle 2D reachability map on the cup's table in ~1.5-2.5 s using batch_ik."""
    from rammp_drinking import gaze
    from rammp_drinking.handle import grasp_poses
    from rammp_drinking.mug import cup_table

    bk = batch_ik.for_arm(arm)
    if bk is None:
        return None

    from rammp_drinking import vessel
    t0 = time.time()
    G = vessel.G()
    M = vessel.M()
    can = vessel.is_can()
    floor_deg = 0.0
    tz, ext = cup_table()
    table_z = 0.0 if tz is None else float(tz)
    has_table_z = tz is not None
    x_lo, x_hi = (0.34, 0.90)
    y_lo, y_hi = (-0.72, 0.42)
    if isinstance(ext, dict):
        ex = ext.get("x")
        ey = ext.get("y")
        if ex and len(ex) == 2:
            x_lo, x_hi = max(0.32, float(ex[0]) - 0.06), min(0.92, float(ex[1]) - 0.05)
        if ey and len(ey) == 2:
            y_lo, y_hi = max(-0.74, float(ey[0]) + 0.02), min(0.45, float(ey[1]) - 0.02)
    if x_hi <= x_lo + 0.05:
        x_lo, x_hi = 0.34, 0.90
    if y_hi <= y_lo + 0.05:
        y_lo, y_hi = -0.72, 0.42

    xs = np.linspace(x_lo, x_hi, int(nx))
    ys = np.linspace(y_lo, y_hi, int(ny))
    pts_xy = np.array([(x, y) for x in xs for y in ys], float)
    N = len(pts_xy)

    # Radial bounds from gaze_from_selection.reach_m
    r_lo, r_hi = (float(v) for v in (D().gaze_from_selection.get("reach_m", None) or [0.30, 0.95]))
    rad = np.hypot(pts_xy[:, 0], pts_xy[:, 1])
    gaze_ok = (rad >= r_lo) & (rad <= r_hi)

    # 1. Batched gaze hover reachability (optical-axis look at cup; yaw-panning fallback matches gaze.joints)
    seeds_all = diverse_seeds(arm)
    gaze_seeds = seeds_all[:4]
    try:
        q_gaze = captured("drink_gaze")
        _, R_gaze = arm.tool(q_gaze)
        aim_z = table_z + float(M.get("handle_centre_above_bottom_m", 0.075) or 0.075)
        gaze_T, gaze_R, gaze_S, gaze_idx = [], [], [], []
        for i, (x, y) in enumerate(pts_xy):
            yaws = [0.0]
            if abs(float(y)) > 0.15:
                yaws.append(float(np.clip(np.degrees(np.arctan2(float(y), max(0.20, float(x)))), -45.0, 45.0)))
            for yd in yaws:
                Z = gaze._rz(yd)
                R_y = Z @ R_gaze
                T_lk = gaze._look_tool_pos(np.array([x, y, aim_z]), R_y, Z, 1.0)
                for sd in gaze_seeds:
                    gaze_T.append(T_lk)
                    gaze_R.append(R_y)
                    gaze_S.append(sd)
                    gaze_idx.append(i)
        qg_sol, qg_ok = bk.ik_batch(np.array(gaze_T), np.array(gaze_R), np.array(gaze_S), iters=40)
        qg_ok &= bk.margins(qg_sol) >= floor_deg
        ok_by_pt = np.zeros(N, dtype=bool)
        for k_g in np.nonzero(qg_ok)[0]:
            ok_by_pt[gaze_idx[k_g]] = True
        gaze_ok &= ok_by_pt
    except Exception as e:  # noqa: BLE001
        log.debug("reachability: gaze hover check skipped (%s)", e)

    # 2. Batched full pick + lift chain across standard & wide handle turns
    turns_std = [0.0, -20.0, 20.0]
    turns_wide = [-45.0, 45.0]
    if can:                                          # (a can: its own ways in about the base's bearing, all standard)
        turns_std = [float(v) for v in (vessel.C().get("approach_turns_deg", None) or [0.0])]
        turns_wide = []
    all_turns = turns_std + [t for t in turns_wide if all(abs(t - s) > 5.0 for s in turns_std)]
    n_std = len(turns_std)
    rise = np.array([0.0, 0.0, float(G.rise_m)])
    pick_seeds = seeds_all[:12]

    T_lists: list[list[np.ndarray]] = [[] for _ in range(5)]
    R_lists: list[list[np.ndarray]] = [[] for _ in range(5)]
    S_list: list[list[float]] = []
    meta: list[tuple[int, int]] = []
    # Check lifted mug bottom clearance above table_z when table height is known
    mug_drop = float(G.inside_top_m[0]) + float(M.get("handle_centre_above_bottom_m", 0.075) or 0.075)
    min_tcp_z = (table_z + float(D().get("min_tcp_above_table_m", 0.03) or 0.03)) if has_table_z else None

    for i, (x, y) in enumerate(pts_xy):
        if not gaze_ok[i]:
            continue
        for ti, td in enumerate(all_turns):
            P = grasp_poses(nominal_handle((x, y), turn_deg=td + (np.degrees(np.arctan2(y, x)) if can else 0.0)))
            if has_table_z and float(P["pre"][0][2]) < float(min_tcp_z):
                continue
            if has_table_z and float(P["lifted"][0][2]) - mug_drop < table_z + 0.02:
                continue
            pT = [P["pre"][0] + rise, P["pre"][0], P["inside_bottom"][0], P["inside_top"][0], P["lifted"][0]]
            pR = [P["pre"][1], P["pre"][1], P["inside_bottom"][1], P["inside_top"][1], P["lifted"][1]]
            for sd in pick_seeds:
                for k in range(5):
                    T_lists[k].append(pT[k])
                    R_lists[k].append(pR[k])
                S_list.append(sd)
                meta.append((i, ti))

    std_m = np.full(N, -1.0)
    wide_m = np.full(N, -1.0)
    best_turn = np.zeros(N, float)

    if meta:
        T_arrs = [np.array(a, float) for a in T_lists]
        R_arrs = [np.array(a, float) for a in R_lists]
        S_arr = np.array(S_list, float)
        q_above, ok = bk.ik_batch(T_arrs[0], R_arrs[0], S_arr, iters=45)
        ok &= bk.margins(q_above) >= floor_deg
        # Full-cycle straight chain: above_pre -> pre -> inside_bottom -> inside_top -> lifted (3 cm coarse steps)
        idx_live = np.nonzero(ok)[0]
        if len(idx_live):
            q_end, ok_c, m_c = bk.chain_batch(
                q_above[idx_live],
                [a[idx_live] for a in T_arrs],
                [a[idx_live] for a in R_arrs],
                step_m=0.035,
                floor_deg=floor_deg,
                max_jump_deg=30.0,
                iters=22,
            )
            # Static obstacle clearance at start (above_pre) and end (lifted) for full-cycle cuRobo feasibility
            boxes = _static_boxes()
            surv = np.nonzero(ok_c)[0]
            if len(surv):
                clr_tz = table_z if has_table_z else None
                clr_start = bk.link_clear(q_above[idx_live[surv]], boxes, table_z=clr_tz, min_tool_z=min_tcp_z)
                clr_end = bk.link_clear(q_end[surv], boxes, table_z=clr_tz, min_tool_z=min_tcp_z)
                ok_c[surv] &= clr_start & clr_end
            for k_live, is_ok in enumerate(ok_c):
                if not is_ok:
                    continue
                gi = idx_live[k_live]
                pt_i, ti = meta[gi]
                mg = float(m_c[k_live])
                if ti < n_std:
                    if mg > std_m[pt_i]:
                        std_m[pt_i] = mg
                        best_turn[pt_i] = all_turns[ti] + (np.degrees(np.arctan2(*pts_xy[pt_i][::-1])) if can else 0.0)
                else:
                    if mg > wide_m[pt_i]:
                        wide_m[pt_i] = mg
                        if std_m[pt_i] < floor_deg:
                            best_turn[pt_i] = all_turns[ti]

    std_grid = std_m.reshape(len(xs), len(ys))
    wide_grid = wide_m.reshape(len(xs), len(ys))
    turn_grid = best_turn.reshape(len(xs), len(ys))

    # Home tip reference
    home_tip = None
    try:
        home_tip = np.asarray(arm.tool(captured("home"))[0], float)
    except Exception:  # noqa: BLE001
        pass

    # Sweet-spot centroid (weighted by margin among green cells)
    sweet_xy = None
    gm = std_grid >= floor_deg
    if np.any(gm):
        ixs, iys = np.nonzero(gm)
        weights = np.maximum(1.0, std_grid[ixs, iys] - floor_deg + 1.0)
        sx = float(np.average(xs[ixs], weights=weights))
        sy = float(np.average(ys[iys], weights=weights))
        sweet_xy = np.array([sx, sy], float)

    rmap = ReachMap(
        xs=xs,
        ys=ys,
        table_z=table_z,
        std_margin=std_grid,
        wide_margin=wide_grid,
        best_turn=turn_grid,
        floor_deg=floor_deg,
        home_tip_m=home_tip,
        sweet_xy=sweet_xy,
        compute_s=time.time() - t0,
    )
    log.info("  reachability map: %d/%d green (+%d turned) in %.2f s (sweet spot %s)",
             int(gm.sum()), int(gm.size), int(rmap.amber_mask().sum()), rmap.compute_s,
             "none" if sweet_xy is None else "(%.2f, %+.2f)" % tuple(sweet_xy))
    return rmap


# ------------------------------------------------------------------ process-wide cache
_MAP_LOCK = threading.Lock()
_COMPUTE_LOCK = threading.Lock()
_MAP_CACHE: tuple[tuple, ReachMap] | None = None


def _cache_key(arm) -> tuple:
    from rammp_drinking import vessel
    from rammp_drinking.mug import cup_table
    G = vessel.G()
    tz, ext = cup_table()
    tff = tuple(np.round(arm.kin.tool_from_flange_m, 4).tolist()) if getattr(arm, "kin", None) is not None else ()
    ex_k = None if not isinstance(ext, dict) else (tuple(ext.get("x") or ()), tuple(ext.get("y") or ()))
    return (
        tff,
        None if tz is None else round(float(tz), 3),
        ex_k,
        tuple(float(v) for v in G.pre_m),
        tuple(float(v) for v in G.inside_top_m),
        tuple(float(v) for v in G.lifted_m),
        float(G.rise_m),
        vessel.kind(),
        float(vessel.M().get("handle_centre_above_bottom_m", 0.0) or 0.0),
        tuple(float(v) for v in ((vessel.C().get("approach_turns_deg", None) or ()) if vessel.is_can() else ())),
    )


def get_reach_map(arm, force: bool = False) -> ReachMap | None:
    """Return cached full-cycle ReachMap for this arm & config, computing once in ~1 s (deduped across threads)."""
    global _MAP_CACHE
    key = _cache_key(arm)
    with _MAP_LOCK:
        if not force and _MAP_CACHE is not None and _MAP_CACHE[0] == key:
            return _MAP_CACHE[1]
    with _COMPUTE_LOCK:
        with _MAP_LOCK:
            if not force and _MAP_CACHE is not None and _MAP_CACHE[0] == key:
                return _MAP_CACHE[1]
        rmap = compute_reach_map(arm)
        if rmap is not None:
            with _MAP_LOCK:
                _MAP_CACHE = (key, rmap)
        return rmap


def invalidate_cache() -> None:
    global _MAP_CACHE
    with _MAP_LOCK:
        _MAP_CACHE = None


# ------------------------------------------------------------------ rendering on scene camera
def render_overlay(
    rgb: np.ndarray,
    rmap: ReachMap,
    T_sc_arm: np.ndarray,
    intr,
    tapped_xy=None,
    base_xy=None,
) -> np.ndarray:
    """Render an 800x500 RGB reachability overlay onto a scene-camera frame.

    Shows:
      - Exact non-convex green shaded zone on the cup table plane (quad-by-quad, never bridging dead zones)
      - ~9-12 clean anchor dots (green = full-cycle reachable facing you, amber = turned handle, red x = unreachable)
      - Robot base centerline + base-center crosshair (magenta, from base_link TF) & arm mount axis (y=0, thin white)
      - Cyan sweet-spot target (+ arm home-tip marker if visible in frame)
      - Red ring on tapped_xy + bold yellow arrow to the nearest green spot (when tapped_xy is provided)
    """
    H, W = rgb.shape[:2]
    im = np.array(rgb, np.float32, copy=True)
    R_sc = T_sc_arm[:3, :3]
    t_sc = T_sc_arm[:3, 3]
    fx, fy, cx, cy = float(intr.fx), float(intr.fy), float(intr.cx), float(intr.cy)

    def proj(pts_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_sc = (R_sc @ pts_arm.T).T + t_sc
        valid = p_sc[:, 2] > 0.05
        z = np.where(valid, p_sc[:, 2], 1.0)
        u = fx * p_sc[:, 0] / z + cx
        v = fy * p_sc[:, 1] / z + cy
        return np.stack([u, v], axis=1), valid

    # Build projected grid corners (Nx, Ny, 2) on the table plane
    nx, ny = len(rmap.xs), len(rmap.ys)
    xx, yy = np.meshgrid(rmap.xs, rmap.ys, indexing="ij")
    grid3 = np.stack([xx, yy, np.full_like(xx, rmap.table_z)], axis=-1).reshape(-1, 3)
    uv_flat, val_flat = proj(grid3)
    uv_grid = uv_flat.reshape(nx, ny, 2)
    val_grid = val_flat.reshape(nx, ny)
    green = rmap.green_mask()
    amber = rmap.amber_mask()
    any_ok = green | amber

    # Exact non-convex green (Left/Right straight-on) and amber (Center angled-handle) masks per quad cell
    mask_g_im = Image.new("L", (W, H), 0)
    mask_a_im = Image.new("L", (W, H), 0)
    mg_draw = ImageDraw.Draw(mask_g_im)
    ma_draw = ImageDraw.Draw(mask_a_im)
    edge_g: list[tuple[tuple[float, float], tuple[float, float]]] = []
    edge_a: list[tuple[tuple[float, float], tuple[float, float]]] = []
    cell_green = np.zeros((nx - 1, ny - 1), dtype=bool)
    cell_amber = np.zeros((nx - 1, ny - 1), dtype=bool)
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            if not (val_grid[ix, iy] and val_grid[ix + 1, iy] and val_grid[ix + 1, iy + 1] and val_grid[ix, iy + 1]):
                continue
            quad = [
                tuple(uv_grid[ix, iy]),
                tuple(uv_grid[ix + 1, iy]),
                tuple(uv_grid[ix + 1, iy + 1]),
                tuple(uv_grid[ix, iy + 1]),
            ]
            cnt_g = int(green[ix, iy]) + int(green[ix + 1, iy]) + int(green[ix + 1, iy + 1]) + int(green[ix, iy + 1])
            cnt_any = int(any_ok[ix, iy]) + int(any_ok[ix + 1, iy]) + int(any_ok[ix + 1, iy + 1]) + int(any_ok[ix, iy + 1])
            if cnt_g >= 3:
                cell_green[ix, iy] = True
                mg_draw.polygon(quad, fill=255)
            elif cnt_any >= 3:
                cell_amber[ix, iy] = True
                ma_draw.polygon(quad, fill=255)

    # Perimeter edges of green and amber zones
    def _edges(grid_bool: np.ndarray, out_segs: list):
        for ix in range(nx - 1):
            for iy in range(ny - 1):
                if not grid_bool[ix, iy]:
                    continue
                if ix == 0 or not grid_bool[ix - 1, iy]:
                    out_segs.append((tuple(uv_grid[ix, iy]), tuple(uv_grid[ix, iy + 1])))
                if ix == nx - 2 or not grid_bool[ix + 1, iy]:
                    out_segs.append((tuple(uv_grid[ix + 1, iy]), tuple(uv_grid[ix + 1, iy + 1])))
                if iy == 0 or not grid_bool[ix, iy - 1]:
                    out_segs.append((tuple(uv_grid[ix, iy]), tuple(uv_grid[ix + 1, iy])))
                if iy == ny - 2 or not grid_bool[ix, iy + 1]:
                    out_segs.append((tuple(uv_grid[ix, iy + 1]), tuple(uv_grid[ix + 1, iy + 1])))

    _edges(cell_green, edge_g)
    _edges(cell_amber, edge_a)

    mask_a_np = (np.asarray(mask_a_im) > 0) & ~(np.asarray(mask_g_im) > 0)
    mask_g_np = np.asarray(mask_g_im) > 0
    if np.any(mask_a_np):
        im[mask_a_np] = 0.76 * im[mask_a_np] + 0.24 * AMBER_FILL
    if np.any(mask_g_np):
        im[mask_g_np] = 0.72 * im[mask_g_np] + 0.28 * GREEN_FILL

    out = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).resize(SIZE, Image.BILINEAR)
    sx, sy = SIZE[0] / float(W), SIZE[1] / float(H)
    draw = ImageDraw.Draw(out)

    def sc(pt):
        return (float(pt[0]) * sx, float(pt[1]) * sy)

    # Crisp borders: amber center zone first, then bright green Left/Right zones on top
    for a, b in edge_a:
        draw.line([sc(a), sc(b)], fill=AMBER_DOT, width=2)
    for a, b in edge_g:
        draw.line([sc(a), sc(b)], fill=GREEN_EDGE, width=3)

    # Clean Left / Center / Right region badges at each zone's centroid
    def _badge_at(mask2d: np.ndarray, text: str, fg, bg=(18, 22, 26)):
        if not np.any(mask2d):
            return
        ixs, iys = np.nonzero(mask2d)
        cx_m = float(np.mean(rmap.xs[ixs]))
        cy_m = float(np.mean(rmap.ys[iys]))
        uv_l, val_l = proj(np.array([[cx_m, cy_m, rmap.table_z]], float))
        if not val_l[0]:
            return
        px, py = sc(uv_l[0])
        if not (25 <= px <= SIZE[0] - 25 and 20 <= py <= SIZE[1] - 20):
            return
        _draw_pill(draw, (px, py), text, fg=fg, bg=bg)

    y_col = rmap.ys[None, :]
    _badge_at(green & (y_col > 0.04), "LEFT", GREEN_EDGE)
    _badge_at(amber & (y_col >= -0.30) & (y_col <= 0.08), "CENTER (turn)", AMBER_DOT)
    _badge_at(green & (y_col < -0.20), "RIGHT", GREEN_EDGE)

    # Arm-mount forward axis (y=0, subtle white dashed line showing shoulder centerline)
    x_start, x_end = float(rmap.xs[0]), float(rmap.xs[-1])
    _draw_dashed_ray(draw, proj, sc, y_m=0.0, x0=max(0.25, x_start), x1=x_end,
                     z_m=rmap.table_z, color=ARM_AXIS, width=2, dashes=9)
    uv_ar, val_ar = proj(np.array([[max(x_start + 0.14, 0.50), 0.0, rmap.table_z]], float))
    if val_ar[0]:
        pa = sc(uv_ar[0])
        if 10 <= pa[0] <= SIZE[0] - 10 and 10 <= pa[1] <= SIZE[1] - 10:
            _draw_pill(draw, pa, "ARM", fg=ARM_AXIS)

    # Robot base center & forward centerline (from base_link TF, magenta bullseye + dashed line)
    if base_xy is not None:
        bx, by = float(base_xy[0]), float(base_xy[1])
        _draw_dashed_ray(draw, proj, sc, y_m=by, x0=max(0.25, x_start), x1=x_end,
                         z_m=rmap.table_z, color=BASE_MARK, width=3, dashes=10)
        # Draw forward tip arrow on the robot base centerline
        uv_a0, v_a0 = proj(np.array([[x_end - 0.12, by, rmap.table_z]], float))
        uv_a1, v_a1 = proj(np.array([[x_end, by, rmap.table_z]], float))
        if v_a0[0] and v_a1[0]:
            _draw_arrow(draw, sc(uv_a0[0]), sc(uv_a1[0]), BASE_MARK, width=3)
        # Draw robot base center marker (either actual base_link projection if in frame, or near-table base center)
        uv_b0, v_b0 = proj(np.array([[bx, by, rmap.table_z]], float))
        if v_b0[0]:
            px, py = sc(uv_b0[0])
            in_view = 12 <= px <= SIZE[0] - 12 and 12 <= py <= SIZE[1] - 12
        else:
            in_view = False
        if not in_view:
            # Project robot base centerline anchor on the near table edge (x = 0.50 m, y = by)
            uv_b0, v_b0 = proj(np.array([[max(x_start + 0.12, 0.50), by, rmap.table_z]], float))
            if v_b0[0]:
                px, py = sc(uv_b0[0])
                in_view = -10 <= px <= SIZE[0] + 10 and -10 <= py <= SIZE[1] + 10
        if in_view:
            r_out, r_in = 12.0, 5.0
            draw.ellipse([px - r_out, py - r_out, px + r_out, py + r_out],
                         outline=(255, 255, 255), width=4)
            draw.ellipse([px - r_out, py - r_out, px + r_out, py + r_out],
                         outline=BASE_MARK, width=2)
            draw.ellipse([px - r_in, py - r_in, px + r_in, py + r_in],
                         fill=BASE_MARK, outline=(255, 255, 255), width=1)
            draw.line([(px - r_out - 5, py), (px + r_out + 5, py)], fill=BASE_MARK, width=2)
            draw.line([(px, py - r_out - 5), (px, py + r_out + 5)], fill=BASE_MARK, width=2)
            _draw_pill(draw, (px, py + r_out + 14), "CHAIR", fg=BASE_MARK)

    # ~9-12 representative sample dots + short orientation ticks for green points
    for x, y, st, turn_deg, _mg in rmap.anchor_points():
        uv, val = proj(np.array([[x, y, rmap.table_z]], float))
        if not val[0]:
            continue
        px, py = sc(uv[0])
        if not (-10 <= px <= SIZE[0] + 10 and -10 <= py <= SIZE[1] + 10):
            continue
        if st == "green":
            r = 6.0
            draw.ellipse([px - r, py - r, px + r, py + r], fill=GREEN_EDGE, outline=(255, 255, 255), width=2)
            # Short tick pointing toward the chair/arm (-x turned by turn_deg) showing ideal handle direction
            rad_t = math.radians(turn_deg)
            tip3 = np.array([[x - 0.045 * math.cos(rad_t), y - 0.045 * math.sin(rad_t), rmap.table_z]], float)
            uv_t, val_t = proj(tip3)
            if val_t[0]:
                draw.line([(px, py), sc(uv_t[0])], fill=(255, 255, 255), width=2)
        elif st == "amber":
            r = 5.0
            draw.ellipse([px - r, py - r, px + r, py + r], fill=AMBER_DOT, outline=(40, 30, 0), width=1)
        else:
            r = 5.0
            draw.line([(px - r, py - r), (px + r, py + r)], fill=RED_MARK, width=2)
            draw.line([(px - r, py + r), (px + r, py - r)], fill=RED_MARK, width=2)

    # Sweet-spot cyan target crosshair (where to roughly place cup / align chair)
    if rmap.sweet_xy is not None:
        uv_s, val_s = proj(np.array([[rmap.sweet_xy[0], rmap.sweet_xy[1], rmap.table_z]], float))
        if val_s[0]:
            px, py = sc(uv_s[0])
            r = 11.0
            draw.ellipse([px - r, py - r, px + r, py + r], outline=CYAN_MARK, width=2)
            draw.line([(px - r - 4, py), (px + r + 4, py)], fill=CYAN_MARK, width=2)
            draw.line([(px, py - r - 4), (px, py + r + 4)], fill=CYAN_MARK, width=2)

    # Arm home tip marker (if within scene camera FOV)
    if rmap.home_tip_m is not None:
        uv_h, val_h = proj(np.array([rmap.home_tip_m], float))
        if val_h[0]:
            px, py = sc(uv_h[0])
            if 0 <= px <= SIZE[0] and 0 <= py <= SIZE[1]:
                r = 9.0
                draw.polygon([(px, py - r), (px + r, py), (px, py + r), (px - r, py)], outline=CYAN_MARK, width=2)

    # Tapped cup ring + yellow move arrow to nearest green spot
    if tapped_xy is not None:
        tx, ty = float(tapped_xy[0]), float(tapped_xy[1])
        st_tap, _, _ = rmap.check_point((tx, ty))
        uv_cup, val_cup = proj(np.array([[tx, ty, rmap.table_z + 0.05]], float))
        if val_cup[0]:
            p0 = sc(uv_cup[0])
            ring_col = GREEN_EDGE if st_tap == "green" else RED_MARK
            r = 16.0
            draw.ellipse([p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r], outline=ring_col, width=4)
            if st_tap != "green":
                near_xy, _ = rmap.nearest_green((tx, ty))
                if near_xy is not None:
                    uv_n, val_n = proj(np.array([[near_xy[0], near_xy[1], rmap.table_z + 0.05]], float))
                    if val_n[0]:
                        p1 = sc(uv_n[0])
                        _draw_arrow(draw, p0, p1, ARROW_COL, width=4)
                        r2 = 10.0
                        draw.ellipse([p1[0] - r2, p1[1] - r2, p1[0] + r2, p1[1] + r2], outline=ARROW_COL, width=3)

    return np.asarray(out)


def _draw_pill(draw: ImageDraw.ImageDraw, center: tuple[float, float], text: str, fg, bg=(18, 22, 26)):
    """Draw a compact, readable pill label centered at `center`."""
    px, py = float(center[0]), float(center[1])
    try:
        bb = draw.textbbox((0, 0), text)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
    except Exception:  # noqa: BLE001
        tw, th = 6 * len(text), 10
    pad_x, pad_y = 5, 3
    x0, y0 = px - tw / 2 - pad_x, py - th / 2 - pad_y
    x1, y1 = px + tw / 2 + pad_x, py + th / 2 + pad_y
    draw.rounded_rectangle([x0, y0, x1, y1], radius=4, fill=bg, outline=fg, width=2)
    draw.text((px - tw / 2, py - th / 2 - 1), text, fill=fg)


def _draw_dashed_ray(draw: ImageDraw.ImageDraw, proj, sc, y_m: float, x0: float, x1: float, z_m: float,
                     color, width: int = 2, dashes: int = 8):
    """Draw a dashed world-space ray along +x at (y_m, z_m) projected onto the overlay."""
    xs = np.linspace(float(x0), float(x1), int(dashes) * 2 + 1)
    pts = np.stack([xs, np.full_like(xs, float(y_m)), np.full_like(xs, float(z_m))], axis=1)
    uv, val = proj(pts)
    for k in range(0, len(xs) - 1, 2):
        if val[k] and val[k + 1]:
            draw.line([sc(uv[k]), sc(uv[k + 1])], fill=color, width=width)


def _draw_arrow(draw: ImageDraw.ImageDraw, p0: tuple[float, float], p1: tuple[float, float], color, width: int = 4):
    draw.line([p0, p1], fill=color, width=width)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 8.0:
        return
    ux, uy = dx / L, dy / L
    head = min(18.0, 0.35 * L)
    ang = math.radians(28.0)
    ca, sa = math.cos(ang), math.sin(ang)
    left = (p1[0] - head * (ux * ca - uy * sa), p1[1] - head * (ux * sa + uy * ca))
    right = (p1[0] - head * (ux * ca + uy * sa), p1[1] - head * (-ux * sa + uy * ca))
    draw.polygon([p1, left, right], fill=color)


# ------------------------------------------------------------------ live ROS2 scene-camera feed
def _lookup_tf(edges: dict[tuple[str, str], np.ndarray], src: str, dst: str) -> np.ndarray | None:
    adj: dict[str, list[tuple[str, np.ndarray]]] = {}
    for (a, b), T in edges.items():
        adj.setdefault(a, []).append((b, T))
        adj.setdefault(b, []).append((a, np.linalg.inv(T)))
    q = deque([(src, np.eye(4))])
    seen = {src}
    while q:
        u, Tu = q.popleft()
        if u == dst:
            return Tu
        for v, Tuv in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                q.append((v, Tu @ Tuv))
    return None


class ReachView:
    """Live scene-camera reachability overlay published via RunUI (/engine_overlay/image_raw).

    Subscribes temporarily to /scene_camera/color/image_raw, /scene_camera/color/camera_info, and /tf_static
    on the engine's ROS node (fails soft if scene_camera or TF is absent). Updates at ~3 Hz while open so the
    user sees the live counter and green zone while moving the chair or cup.
    """

    def __init__(self, ui, node, arm, tapped_xy=None, rate_hz: float = 3.0):
        self.ui = ui
        self.node = node
        self.arm = arm
        self.period = 1.0 / max(0.5, float(rate_hz))
        self._lock = threading.Lock()
        self._tapped_xy = None if tapped_xy is None else np.asarray(tapped_xy, float)[:2]
        self._rgb: np.ndarray | None = None
        self._intr = None
        self._frame_id: str | None = None
        self._tf_edges: dict[tuple[str, str], np.ndarray] = {}
        self._T_sc_arm: np.ndarray | None = None
        self._rmap: ReachMap | None = None
        self._subs = []
        self._quit = threading.Event()
        self._is_shown = False
        self._failed = False
        self.frames = 0
        self._thread: threading.Thread | None = None

    def set_target(self, tapped_xy) -> None:
        with self._lock:
            self._tapped_xy = None if tapped_xy is None else np.asarray(tapped_xy, float)[:2]

    def start(self) -> None:
        try:
            self._rmap = get_reach_map(self.arm)
            if self._rmap is None or self.node is None:
                return
            self._subscribe()
            self._thread = threading.Thread(target=self._run, name="drink_reach_view", daemon=True)
            self._thread.start()
        except Exception as e:  # noqa: BLE001
            log.warning("  reach overlay: start failed (%s: %s) -- continuing without overlay", type(e).__name__, e)

    def _subscribe(self) -> None:
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import CameraInfo, Image as ImageMsg
        from tf2_msgs.msg import TFMessage

        cbg = ReentrantCallbackGroup()
        sc = cfg.get("scene_camera.streams", None) or {}
        img_topic = str(sc.get("colour_topic", "/scene_camera/color/image_raw"))
        info_topic = str(sc.get("colour_info_topic", "/scene_camera/color/camera_info"))
        tf_qos = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        def on_img(m):
            arr = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            rgb = arr[:, :, ::-1].copy() if m.encoding == "bgr8" else arr.copy()
            with self._lock:
                self._rgb = rgb

        def on_info(m):
            from rammp_feeding.camera import Intrinsics
            with self._lock:
                self._intr = Intrinsics.from_camera_info(m)
                self._frame_id = m.header.frame_id

        def on_tf(m):
            with self._lock:
                for tr in m.transforms:
                    t = tr.transform.translation
                    r = tr.transform.rotation
                    T = np.eye(4)
                    T[:3, :3] = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
                    T[:3, 3] = [t.x, t.y, t.z]
                    self._tf_edges[(tr.header.frame_id, tr.child_frame_id)] = T
                self._T_sc_arm = None

        self._subs.append(self.node.create_subscription(ImageMsg, img_topic, on_img, 1, callback_group=cbg))
        self._subs.append(self.node.create_subscription(CameraInfo, info_topic, on_info, 1, callback_group=cbg))
        self._subs.append(self.node.create_subscription(TFMessage, "/tf_static", on_tf, tf_qos, callback_group=cbg))

    def _run(self) -> None:
        while not self._quit.is_set():
            t0 = time.time()
            try:
                rgb, intr, T_sc_arm, base_xy, tapped_xy = self._snapshot()
                if rgb is not None and intr is not None and T_sc_arm is not None and self._rmap is not None:
                    frame = render_overlay(rgb, self._rmap, T_sc_arm, intr,
                                           tapped_xy=tapped_xy, base_xy=base_xy)
                    if self.ui.publish_overlay_image(image_msg(frame)):
                        self.frames += 1
                        if not self._is_shown:
                            self.ui.show_overlay()
                            self._is_shown = True
                            log.info("  reach overlay: shown on screen (green reachable zone on scene camera)")
            except Exception as e:  # noqa: BLE001
                if not self._failed:
                    log.warning("  reach overlay: frame failed (%s: %s) -- stopping overlay", type(e).__name__, e)
                    self._failed = True
                break
            self._quit.wait(max(0.05, self.period - (time.time() - t0)))

    def _snapshot(self):
        with self._lock:
            rgb = None if self._rgb is None else self._rgb.copy()
            intr = self._intr
            fid = self._frame_id
            T_sc_arm = self._T_sc_arm
            base_xy = None
            base = getattr(getattr(self.arm, "kin", None), "base", "arm_mount")
            if T_sc_arm is None and fid and self._tf_edges:
                T_arm_sc = _lookup_tf(self._tf_edges, base, fid)
                if T_arm_sc is not None:
                    T_sc_arm = np.linalg.inv(T_arm_sc)
                    self._T_sc_arm = T_sc_arm
            if self._tf_edges:
                T_arm_base = _lookup_tf(self._tf_edges, base, "base_link")
                if T_arm_base is not None:
                    base_xy = T_arm_base[:2, 3].copy()
            tapped_xy = None if self._tapped_xy is None else self._tapped_xy.copy()
        return rgb, intr, T_sc_arm, base_xy, tapped_xy

    def close(self) -> None:
        self._quit.set()
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)
        for s in self._subs:
            try:
                self.node.destroy_subscription(s)
            except Exception:  # noqa: BLE001
                pass
        self._subs.clear()
        if self._is_shown:
            try:
                self.ui.hide_overlay()
                log.info("  reach overlay: hidden (%d frames sent)", self.frames)
            except Exception:  # noqa: BLE001
                pass
            self._is_shown = False


class LiveTopicOverlay:
    """Lazy 1-Hz publisher on /drinking/reachability_overlay (sensor_msgs/Image, rgb8 800x500).

    Costs zero CPU/bandwidth until a viewer (Foxglove / web UI) subscribes, and stays alive even between actions so
    operators can position the wheelchair and cup into the green zone before tapping Drink.
    """

    def __init__(self, node, topic: str = "/drinking/reachability_overlay", rate_hz: float = 1.0):
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import CameraInfo, Image as ImageMsg
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage

        self.node = node
        self.pub = node.create_publisher(ImageMsg, topic, 1)
        self._lock = threading.Lock()
        self._rgb: np.ndarray | None = None
        self._intr = None
        self._frame_id: str | None = None
        self._tf_edges: dict[tuple[str, str], np.ndarray] = {}
        self._T_sc_arm: np.ndarray | None = None
        self._urdf: str | None = None
        self._arm_stub = None
        self._busy = False

        cbg = ReentrantCallbackGroup()
        sc = cfg.get("scene_camera.streams", None) or {}
        img_topic = str(sc.get("colour_topic", "/scene_camera/color/image_raw"))
        info_topic = str(sc.get("colour_info_topic", "/scene_camera/color/camera_info"))
        urdf_topic = str(cfg.get("ros.robot_description", "/arm/robot_description"))
        tl_qos = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        def on_img(m):
            if self.pub.get_subscription_count() == 0:
                return
            arr = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            rgb = arr[:, :, ::-1].copy() if m.encoding == "bgr8" else arr.copy()
            with self._lock:
                self._rgb = rgb

        def on_info(m):
            from rammp_feeding.camera import Intrinsics
            with self._lock:
                self._intr = Intrinsics.from_camera_info(m)
                self._frame_id = m.header.frame_id

        def on_tf(m):
            with self._lock:
                for tr in m.transforms:
                    t = tr.transform.translation
                    r = tr.transform.rotation
                    T = np.eye(4)
                    T[:3, :3] = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
                    T[:3, 3] = [t.x, t.y, t.z]
                    self._tf_edges[(tr.header.frame_id, tr.child_frame_id)] = T
                self._T_sc_arm = None

        def on_urdf(m):
            start_warm = False
            with self._lock:
                if m.data and self._urdf is None:
                    self._urdf = m.data
                    start_warm = True
            if start_warm:
                threading.Thread(target=self._warm_once, name="drink_reach_boot_warm", daemon=True).start()

        self._cbg = cbg
        self._img_topic = img_topic
        self._info_topic = info_topic
        self._img_cls = ImageMsg
        self._info_cls = CameraInfo
        self._on_img = on_img
        self._on_info = on_info
        self._cam_subs: list = []
        # Only subscribe to latched metadata at boot; high-bandwidth 30 Hz scene camera image/info subscriptions are
        # created lazily in _sync_camera_subs() only while a viewer subscribes to /drinking/reachability_overlay.
        self._subs = [
            node.create_subscription(TFMessage, "/tf_static", on_tf, tl_qos, callback_group=cbg),
            node.create_subscription(String, urdf_topic, on_urdf, tl_qos, callback_group=cbg),
        ]
        self._timer = node.create_timer(1.0 / max(0.2, float(rate_hz)), self._tick, callback_group=cbg)

    def _sync_camera_subs(self, want: bool) -> None:
        """Create scene-camera image/info subscriptions only when a viewer is subscribed, and destroy them as soon as
        the last viewer disconnects so CycloneDDS/rclpy does not deserialize 30 Hz RGB frames while idle."""
        if want and not self._cam_subs:
            self._cam_subs = [
                self.node.create_subscription(self._img_cls, self._img_topic, self._on_img, 1, callback_group=self._cbg),
                self.node.create_subscription(self._info_cls, self._info_topic, self._on_info, 1, callback_group=self._cbg),
            ]
        elif not want and self._cam_subs:
            subs, self._cam_subs = self._cam_subs, []
            for s in subs:
                try:
                    self.node.destroy_subscription(s)
                except Exception:  # noqa: BLE001
                    pass
            with self._lock:
                self._rgb = None

    def close(self) -> None:
        self._sync_camera_subs(False)
        for s in self._subs:
            try:
                self.node.destroy_subscription(s)
            except Exception:  # noqa: BLE001
                pass
        self._subs = []
        try:
            self.node.destroy_timer(self._timer)
        except Exception:  # noqa: BLE001
            pass

    def _ensure_arm(self):
        if self._arm_stub is not None:
            return self._arm_stub
        with self._lock:
            urdf = self._urdf
        if not urdf:
            return None
        from types import SimpleNamespace
        from rammp_feeding.kinematics import Chain
        kin = Chain(urdf, cfg.arm.get("tool_from_flange_m", None))
        self._arm_stub = SimpleNamespace(kin=kin, tool=kin.fk)
        return self._arm_stub

    def _warm_once(self) -> None:
        try:
            arm = self._ensure_arm()
            if arm is not None:
                get_reach_map(arm)
        except Exception as e:  # noqa: BLE001
            log.debug("reach boot warm skipped: %s", e)

    def _tick(self) -> None:
        has_viewer = self.pub.get_subscription_count() > 0
        self._sync_camera_subs(has_viewer)
        if self._busy or not has_viewer:
            return
        self._busy = True
        try:
            arm = self._ensure_arm()
            if arm is None:
                return
            rmap = get_reach_map(arm)
            if rmap is None:
                return
            with self._lock:
                rgb = None if self._rgb is None else self._rgb.copy()
                intr = self._intr
                fid = self._frame_id
                T_sc_arm = self._T_sc_arm
                base_xy = None
                base = getattr(getattr(arm, "kin", None), "base", "arm_mount")
                if T_sc_arm is None and fid and self._tf_edges:
                    T_arm_sc = _lookup_tf(self._tf_edges, base, fid)
                    if T_arm_sc is not None:
                        T_sc_arm = np.linalg.inv(T_arm_sc)
                        self._T_sc_arm = T_sc_arm
                if self._tf_edges:
                    T_arm_base = _lookup_tf(self._tf_edges, base, "base_link")
                    if T_arm_base is not None:
                        base_xy = T_arm_base[:2, 3].copy()
            if rgb is None or intr is None or T_sc_arm is None:
                return
            from rammp_drinking import gaze
            frame = render_overlay(rgb, rmap, T_sc_arm, intr, tapped_xy=gaze.last_cup_xy(), base_xy=base_xy)
            self.pub.publish(image_msg(frame))
        except Exception as e:  # noqa: BLE001
            log.debug("reach topic overlay tick skipped: %s", e)
        finally:
            self._busy = False


def guide_alignment(node, arm, ui, ctx, read_xy, initial_xy, budget_s: float = 120.0) -> str:
    """Pre-start wheelchair alignment for drinking (mirrors rammp_feeding.align.guide_alignment).
    Only called when the tracked cup is RED (unreachable). Shows live ReachView + plain-English direction +
    Start (when green/amber) or Start anyway (escape hatch if tracker is noisy) + Stop."""
    from rammp_feeding import reach
    rmap = get_reach_map(arm)
    if rmap is None or getattr(ui, "connected", None) is False:
        return "start"
    start_btn = {"button_id": "start", "label": "Start", "default": True}
    anyway_btn = {"button_id": "start_anyway", "label": "Start anyway"}
    view = ReachView(ui, node, arm, tapped_xy=initial_xy)
    view.start()
    end = time.monotonic() + max(15.0, float(budget_s))
    cur_xy = tuple(float(v) for v in initial_xy[:2])
    axis = None
    last_msg = ""
    try:
        while True:
            ctx.checkpoint()
            st, _, _ = rmap.check_point(cur_xy)
            ready = st in ("green", "amber")
            if ready:
                msg = "Good position. Ready to pick up the cup?"
            else:
                tgt, _ = rmap.nearest_green(cur_xy)
                if tgt is None:
                    msg = "The arm cannot reach the cup from here"
                else:
                    word, metres, axis = reach.instruction((float(tgt[0] - cur_xy[0]), float(tgt[1] - cur_xy[1])), axis)
                    msg = reach.words(word, metres)
            if msg != last_msg:
                log.info("  drink align: (%s at %.3f, %.3f) -> %s", st, cur_xy[0], cur_xy[1], msg)
                last_msg = msg
            ctx.progress("align", 0.02, msg, pausable=False)
            tapped = ui.ask(msg, [start_btn] if ready else [anyway_btn], timeout_s=1.2)
            if tapped in ("start", "start_anyway"):
                log.info("  drink align: user tapped %s (cup %s at %.3f, %.3f) -- proceeding", tapped, st, cur_xy[0], cur_xy[1])
                return tapped
            if getattr(ui, "connected", None) is False or time.monotonic() >= end:
                return "start_anyway"
            fresh = read_xy()
            if fresh is not None:
                cur_xy = (float(fresh[0]), float(fresh[1]))
                view.set_target(cur_xy)
    finally:
        view.close()

