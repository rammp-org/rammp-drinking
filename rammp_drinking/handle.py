"""The cup's handle, from the wrist camera at drink_gaze, and the grasp's tool poses from it (the old system's grasp).

find       one colour frame and a depth median from frames after the arm stopped; SAM3 (the platform's detector) on
           drinking.handle.prompts; the best-scored mask with enough depth under it; its points in the base frame, those
           within inlier_m of their median kept; a plane through them (its normal toward the camera: the frame's z); x
           the base frame's up laid into that plane (the cup stands on the table: the handle runs up it); y = z x x;
           the origin the centre of the points' smallest enclosing rectangle in the plane, or, where the mask's
           outline encloses an opening (its convex hull less the mask: a ring or a C against the cup's wall), the
           opening's centre on that plane -- where the fingers go. With handle.window_m (the window's measured size):
           the plane upright through the front face's layer of points (front_face), the centre from the window's
           edges on the camera's side and its size (window), and no such window in the mask a refusal, not a guess
grasp     a tool pose per drinking.grasp offset, in the handle's frame turned by grasp.rpy_deg, then levelled: roll
           level_roll_deg, pitch 0, and the yaw that gives (the old system's poses, exactly)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rammp_drinking.config import D
from rammp_drinking.ui_text import at as raised_by  # (a failure's source: the failure panel's Source line)
from rammp_feeding import record

log = logging.getLogger("rammp")


@dataclass
class Handle:
    p: np.ndarray                   # its centre, base frame
    R: np.ndarray                   # base <- handle: x up the handle, y right to left, z out of its face to the camera
    points: int = 0
    score: float = 0.0
    size_m: list = field(default_factory=list)    # its rectangle in the plane: along x, along y

    def matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.p
        return T

    def to_json(self) -> dict:
        return dict(p=[float(v) for v in self.p], R=np.asarray(self.R, float).round(6).tolist(), points=int(self.points),
                    score=round(float(self.score), 3), size_m=[round(float(v), 4) for v in self.size_m])

    @classmethod
    def from_json(cls, d: dict) -> "Handle":
        return cls(np.array(d["p"], float), np.array(d["R"], float), d.get("points", 0), d.get("score", 0.0),
                   d.get("size_m", []))


def frame_from_points(pts: np.ndarray, camera_at: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """(centre, R, rectangle size) of a flat handle from its base-frame points, the camera at camera_at."""
    import cv2
    c = pts.mean(0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][2]
    if n @ (camera_at - c) < 0:                          # its face toward the camera
        n = -n
    up = np.array([0.0, 0.0, 1.0])
    x = up - (up @ n) * n
    if np.linalg.norm(x) < 1e-3:
        raise raised_by("camera", ValueError)("the handle's face is level -- not a cup standing on the table")
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    uv = np.stack([(pts - c) @ x, (pts - c) @ y], 1).astype(np.float32)
    (cu, cv), (w, h), ang = cv2.minAreaRect(uv)
    a = np.radians(ang)                                  # the rectangle's sides, in the plane: its size along x and y
    e1, e2 = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    sx = abs(e1[0]) * w + abs(e2[0]) * h
    sy = abs(e1[1]) * w + abs(e2[1]) * h
    return c + cu * x + cv * y, np.stack([x, y, n], 1), [float(sx), float(sy)]


def _holes(mask: np.ndarray):
    """The pieces (4-connected) of the mask's convex hull less the mask: cv2's (count, labels, stats, centroids), or
    None for an empty mask."""
    import cv2
    m = np.asarray(mask, np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    hull = np.zeros_like(m)
    cv2.fillConvexPoly(hull, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
    return cv2.connectedComponentsWithStats(((hull > 0) & (m == 0)).astype(np.uint8), connectivity=4)


FACE_SWEEP_DEG = 60.0     # front_face: the face's normal this far either way (seen from above) from the camera's direction


def front_face(pts: np.ndarray, camera_at: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(a point on it, base <- handle R, its layer) of the handle's front face, the cup standing: the plane upright (x
    straight up) whose densest 6 mm layer of the points is densest, turned up to FACE_SWEEP_DEG either way from the
    camera's direction (seen from above, from the points' median) -- the top faces seen from above, the posts' sides
    and a fat mask's background are other layers -- then refit through that layer (its line seen from above), twice.
    The sweep is centred on the camera, not on the plane through all the points: flying pixels past a post's edge (on
    the camera's rays, between the face and the table behind) turn that plane 30-40 deg off the face from drink_gaze,
    more the further the cup stands, out of a narrower sweep round it (a face 8-9 mm off at x 0.65). The layer: its
    points, and their spread along the normal (std, 5-95% width, mm)."""
    look = np.asarray(camera_at, float) - np.median(pts, 0)
    if np.linalg.norm(look[:2]) < 1e-3:
        raise raised_by("camera", ValueError)("the camera straight above the handle -- its face not seen")
    yaw0 = np.arctan2(look[1], look[0])
    best = None
    for yaw in yaw0 + np.radians(np.arange(-FACE_SWEEP_DEG, FACE_SWEEP_DEG + 0.25, 0.5)):
        m = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        s = pts @ m
        hist, edges = np.histogram(s, bins=np.arange(s.min(), s.max() + 0.004, 0.002))
        dense = np.convolve(hist, np.ones(3), "same")
        k = int(np.argmax(dense))
        if best is None or dense[k] > best[0]:
            best = (dense[k], m, 0.5 * (edges[k] + edges[k + 1]))
    _, n, s0 = best
    for _ in range(2):
        layer = pts[np.abs(pts @ n - s0) < 0.005]
        c = layer.mean(0)
        u = np.linalg.svd(layer[:, :2] - c[:2], full_matrices=False)[2][0]
        n = np.array([-u[1], u[0], 0.0])
        s0 = float(c @ n)
    if n @ (camera_at - c) < 0:
        n = -n
    d = 1000.0 * (pts[np.abs(pts @ n - c @ n) < 0.005] - c) @ n
    lo, hi = np.percentile(d, [5, 95])
    x = np.array([0.0, 0.0, 1.0])
    return c, np.stack([x, np.cross(n, x), n], 1), dict(points=int(len(d)), of=int(len(pts)),
                                                       std_mm=round(float(d.std()), 2), width_mm=round(float(hi - lo), 2))


def window(mask: np.ndarray, arm, q, p: np.ndarray, R: np.ndarray, size_m,
           opening_mask: np.ndarray | None = None) -> np.ndarray:
    """The centre of the handle's window (size_m: its [height, width], a ruler) on the handle's plane (p, R).

    Uses a learned `opening_mask` first when provided (which cleanly bridges straws crossing the opening), else the
    opening inside the mask's outline (_holes, largest first, at least handle.min_opening_px). Vertically, anchors from
    the camera's side (the top bar's underside, which is always a solid blue bar, since the sill's top hides the bottom
    from above). Horizontally, on head-on/mild views (< 20 deg oblique), measures the true inner gap directly between
    the left & right blue posts of `mask` across 2 mm vertical slices (immune to Velcro-strap gaps, outside convex-hull
    slivers, and grip notches, landing within ~1 mm of the physical centre); at steeper oblique angles where the cup
    body occludes the cup-side wall, anchors from the un-occluded outer post using per-slice median edges. ValueError
    without a matching opening: fingers are never sent to a guess."""
    from rammp_feeding import scene
    hh, ww = (float(v) for v in size_m)
    o, Rc = scene.camera_pose(arm, q)
    if abs(float(Rc[:, 2] @ R[:, 2])) < 0.3:
        raise raised_by("camera", ValueError)("the handle's face is nearly edge-on to the camera")
    c = arm.cam.colour
    min_px = int(D().handle.min_opening_px)
    regions: list[tuple[np.ndarray, np.ndarray, float]] = []
    if opening_mask is not None:
        om = np.asarray(opening_mask, bool)
        if int(om.sum()) >= min_px:
            v, u = np.nonzero(om)
            regions.append((v, u, 1.25))
    holes = _holes(mask)
    if holes is not None:
        order = [int(i) for i in 1 + np.argsort(-holes[2][1:, 4]) if holes[2][i, 4] >= min_px]
        sub_min = max(80, min_px // 4)
        pieces = [int(i) for i in 1 + np.argsort(-holes[2][1:, 4]) if holes[2][i, 4] >= sub_min]
        if len(pieces) >= 2 and int(holes[2][pieces[0], 4] + holes[2][pieces[1], 4]) >= min_px:
            # A straw crossing the opening splits the convex-hull hole into two pieces; if the largest single piece
            # is clipped below 75% of window_m on either axis, test the union of the top two pieces first (with a
            # tighter 1.18 upper ceiling so stray concavities outside the opening are never merged).
            v0, u0 = np.nonzero(holes[1] == pieces[0])
            d0 = np.stack([(u0 - c.cx) / c.fx, (v0 - c.cy) / c.fy, np.ones(len(u0))], 1) @ Rc.T
            a0 = (o + d0 * (float((p - o) @ R[:, 2]) / (d0 @ R[:, 2]))[:, None] - p) @ R[:, :2]
            sp0 = a0.max(0) - a0.min(0)
            if float(sp0[0]) < 0.75 * hh or float(sp0[1]) < 0.75 * ww:
                vu = np.nonzero((holes[1] == pieces[0]) | (holes[1] == pieces[1]))
                regions.append((vu[0], vu[1], 1.18))
        for i in order:
            vi, ui = np.nonzero(holes[1] == i)
            regions.append((vi, ui, 1.25))
    seen = []
    for v, u, max_frac in regions:
        d = np.stack([(u - c.cx) / c.fx, (v - c.cy) / c.fy, np.ones(len(u))], 1) @ Rc.T
        a = (o + d * (float((p - o) @ R[:, 2]) / (d @ R[:, 2]))[:, None] - p) @ R[:, :2]   # on the plane: up, across
        lo, hi = a.min(0), a.max(0)
        span_h, span_w = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        seen.append("%.0f x %.0f" % (1000 * span_h, 1000 * span_w))
        if not (0.5 * hh <= span_h <= max_frac * hh and 0.5 * ww <= span_w <= max_frac * ww):
            continue
        rel_o = (o - p) @ R
        side = np.where(rel_o[:2] >= 0, 1.0, -1.0)    # the camera's side of the plane's centre, each way
        edge = np.where(side > 0, hi, lo)
        ctr = edge - side * np.array([hh, ww]) / 2
        oblique_deg = float(np.degrees(np.arctan2(abs(float(rel_o[1])), max(1e-6, float(rel_o[2])))))

        # Horizontally:
        # 1) On head-on/mild views (< 20 deg oblique), scan horizontal inner-wall gaps directly on `mask` in 2 mm
        #    vertical slices across the middle 18%-82% of handle height. Rows where a Velcro strap breaks the right
        #    post have only one blue run (skipped), outside convex-hull slivers never enter, and vertical straws
        #    inside the window are bridged by taking [first gap's left wall .. last gap's right wall].
        used_inner_wall = False
        if oblique_deg < 25.0:
            vh, uh = np.nonzero(np.asarray(mask, bool))
            if len(uh) >= 40:
                dh = np.stack([(uh - c.cx) / c.fx, (vh - c.cy) / c.fy, np.ones(len(uh))], 1) @ Rc.T
                ah = (o + dh * (float((p - o) @ R[:, 2]) / (dh @ R[:, 2]))[:, None] - p) @ R[:, :2]
                h_lo, h_hi = ah.min(0), ah.max(0)
                h_span = float(h_hi[0] - h_lo[0])
                h_bins = np.floor((ah[:, 0] - h_lo[0]) / 0.002).astype(int)
                b0 = int(np.floor(0.18 * h_span / 0.002))
                b1 = int(np.floor(0.82 * h_span / 0.002))
                g_lo, g_hi = [], []
                for b in range(b0, b1 + 1):
                    ys = np.sort(ah[h_bins == b, 1])
                    if len(ys) < 4:
                        continue
                    diffs = np.diff(ys)
                    gaps = np.where(diffs > 0.010)[0]
                    if len(gaps):
                        gl, gh = float(ys[gaps[0]]), float(ys[gaps[-1] + 1])
                        if 0.5 * ww <= (gh - gl) <= 1.25 * ww:
                            g_lo.append(gl)
                            g_hi.append(gh)
                if len(g_lo) >= 8:
                    ctr[1] = 0.5 * (float(np.median(g_lo)) + float(np.median(g_hi)))
                    used_inner_wall = True

        # 2) Fallback / oblique view: per-2mm-slice median of opening edges, anchored from the un-occluded outer post
        #    when viewing obliquely from the cup's side (where the cup body clips the cup-side wall).
        if not used_inner_wall:
            o_bins = np.floor((a[:, 0] - lo[0]) / 0.002).astype(int)
            s_lo, s_hi = [], []
            for b in np.unique(o_bins):
                ys = a[o_bins == b, 1]
                if len(ys) >= 4:
                    s_lo.append(float(ys.min()))
                    s_hi.append(float(ys.max()))
            lo_y = float(np.median(s_lo)) if s_lo else float(lo[1])
            hi_y = float(np.median(s_hi)) if s_hi else float(hi[1])
            cup_y = float(D().mug.handle_to_axis_m[1]) if isinstance(D().mug.handle_to_axis_m, (list, tuple)) else 0.0
            if cup_y < 0.0 and rel_o[1] < 0.0:
                ctr[1] = hi_y - 0.5 * ww
            elif cup_y > 0.0 and rel_o[1] > 0.0:
                ctr[1] = lo_y + 0.5 * ww
            else:
                ctr[1] = 0.5 * (lo_y + hi_y)
        ctr[1] = float(np.clip(ctr[1], lo[1] + 0.30 * span_w, hi[1] - 0.30 * span_w))
        return p + R[:, :2] @ ctr
    raise raised_by("camera", ValueError)("no opening like the handle's %.0f x %.0f mm window in its mask (%s) -- the mask took the window "
                     "in, or the handle is hidden" % (1000 * hh, 1000 * ww, ", ".join(seen) or "none"))


def opening(mask: np.ndarray, arm, q, p: np.ndarray, R: np.ndarray):
    """The opening the handle's mask outlines -- its convex hull less the mask, the largest piece (4-connected) of at
    least handle.min_opening_px -- as (its centre on the handle's plane, [its height, its width] there); None without
    one, seen nearly edge-on, or narrower either way than handle.min_opening_m (the closed fingers)."""
    import cv2
    from rammp_feeding import scene
    holes = _holes(mask)
    if holes is None:
        return None
    n, lab, stats, cent = holes
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < int(D().handle.min_opening_px):
        return None
    o, Rc = scene.camera_pose(arm, q)
    c = arm.cam.colour

    def on_plane(u, v):                                  # a colour pixel's ray met with the handle's plane
        d = Rc @ np.array([(u - c.cx) / c.fx, (v - c.cy) / c.fy, 1.0])
        return o + d * float((p - o) @ R[:, 2]) / float(d @ R[:, 2])
    if abs(float((Rc[:, 2]) @ R[:, 2])) < 0.3:           # (its face nearly edge-on to the camera)
        return None
    x, y, w, h = (int(v) for v in stats[i, :4])
    corners = np.array([on_plane(x, y), on_plane(x + w, y + h)])
    span = np.abs((corners[1] - corners[0]) @ R[:, :2])
    if span.min() < float(D().handle.min_opening_m):
        return None
    return on_plane(*cent[i]), [float(span[0]), float(span[1])]


def fork_stand_xy() -> np.ndarray | None:
    """Where rammp_feeding's fork stand is on the table (utensil_state.json: the pick's opening, or the seat the fork
    went back to), [x, y]; None where it is not known."""
    try:
        from rammp_feeding import fork
        s = fork.state()
        known = s.get("hole") or s.get("stand")
        c = None if not known else np.asarray(known["centre"], float)
    except Exception:  # noqa: BLE001  (no state, an older file: not known)
        return None
    return None if c is None or c.shape != (3,) or not np.all(np.isfinite(c)) else c[:2]


def not_the_handle(pts: np.ndarray, label: str = "") -> str:
    """Why a mask's points are not the cup's handle ("" where they may be): reject a blue mask sitting on
    rammp_feeding's fork stand (within handle.reject_stand_m), unless the mask is actually closer to the
    freshly tapped cup (gaze.last_cup_xy) than to the stand record."""
    from rammp_drinking import gaze
    r = D().handle.get("reject_stand_m", None)
    st = fork_stand_xy() if r else None
    if st is None:
        return ""
    med_xy = np.median(pts, 0)[:2]
    d_stand = float(np.linalg.norm(med_xy - st))
    if d_stand < float(r):
        cup_xy = gaze.last_cup_xy()
        if cup_xy is not None and float(np.linalg.norm(med_xy - np.asarray(cup_xy, float))) <= d_stand:
            return ""
        return ("SAM3 %r is %.0f mm from the fork's stand (handle.reject_stand_m %.0f mm): the stand, not the handle"
                % (label, 1000 * d_stand, 1000 * float(r)))
    return ""


def _evaluate_dets(dets, W, uv, o, arm, q, rgb, H, cup_xy, fixed_R: np.ndarray | None = None):
    """Score and geometrically fit a list of handle detections -> (best_Handle_or_None, why, face, whys)."""
    from types import SimpleNamespace
    from rammp_feeding.perception import _in
    cands = []
    for d in dets:
        pts = W[_in(d.mask, uv)]
        if len(pts):
            pts = pts[np.linalg.norm(pts - np.median(pts, 0), axis=1) < float(H.inlier_m)]
        key = (float(np.linalg.norm(np.median(pts, 0)[:2] - np.asarray(cup_xy, float)))
               if (cup_xy is not None and len(pts)) else 0.0, -float(d.score))
        cands.append((key, d, pts))
    cands.sort(key=lambda t: t[0])
    best, why, face = None, "", None
    whys: list[tuple[bool, str]] = []
    for _, d, pts in cands:
        if why and whys and whys[-1][1] is None:
            whys[-1] = (whys[-1][0], why)
        whys.append((len(pts) >= int(H.min_points), None))
        tag = "%s %r %.2f" % ("model" if d.label == "handle_model" else "SAM3", d.label, d.score)
        if len(pts) < int(H.min_points):
            why = "the handle's mask has %d depth points (at least %d; %s)" % (len(pts), int(H.min_points), tag)
            continue
        not_it = not_the_handle(pts, d.label)
        if not_it:
            why = not_it
            log.info("  not the handle: %s", not_it)
            continue
        try:
            p, R, size = frame_from_points(pts, o)
        except ValueError as e:
            why = "%s (%s %r)" % (e, "model" if d.label == "handle_model" else "SAM3", d.label)
            continue
        op_mask = getattr(d, "opening_mask", None)
        if H.get("window_m", None) is not None:
            try:
                p, R, face = front_face(pts, o)
                if fixed_R is not None:
                    R = np.asarray(fixed_R, float).copy()
                log.info("  the handle's front face: %d of its %d points in its 10 mm layer, spread %.1f mm std, %.1f mm "
                         "5-95%%, its normal %.0f deg round from the camera's%s", face["points"], face["of"],
                         face["std_mm"], face["width_mm"], np.degrees(np.arccos(np.clip(
                             R[:2, 2] @ (o - p)[:2] / max(1e-9, np.linalg.norm((o - p)[:2])), -1.0, 1.0))),
                         " (yaw locked)" if fixed_R is not None else "")
                p = window(d.mask, arm, q, p, R, H.window_m, opening_mask=op_mask)
            except ValueError as e:
                why = "%s (%s)" % (e, tag)
                continue
            log.info("  the handle's window placed from %s (%.0f x %.0f mm)",
                     "learned opening + top bar" if op_mask is not None else "its top bar and opening",
                     *(1000 * float(v) for v in H.window_m))
        elif (hole := opening(d.mask, arm, q, p, R)) is not None:
            log.info("  the handle's opening %.0f x %.0f mm (high x across), %.0f mm from its outline's centre",
                     1000 * hole[1][0], 1000 * hole[1][1], 1000 * np.linalg.norm(hole[0] - p))
            p = hole[0]
        if fixed_R is not None:
            R = np.asarray(fixed_R, float).copy()
        best = Handle(p, R, len(pts), float(d.score), size)
        H_im, W_im = rgb.shape[:2]
        bx = d.box if d.box is not None and len(d.box) == 4 else None
        clipped = bool(bx is not None and (bx[0] <= 18 or bx[1] <= 18 or bx[2] >= W_im - 18 or bx[3] >= H_im - 18))
        cam_dist_m = float(np.linalg.norm(p - o))
        rel_o = (o - p) @ R
        oblique_deg = float(np.degrees(np.arctan2(abs(float(rel_o[1])), max(1e-6, float(rel_o[2])))))
        best._view = SimpleNamespace(mask=d.mask, q=q, window_m=H.get("window_m", None), box=bx, clipped=clipped,
                                     cam_dist_m=cam_dist_m, oblique_deg=oblique_deg, opening_mask=op_mask)
        break
    if whys and whys[-1][1] is None:
        whys[-1] = (whys[-1][0], why)
    return best, why, face, whys


def find(robot, arm, out: Path | None = None, depth_frames: int | None = None,
         fixed_R: np.ndarray | None = None, finder_override: str | None = None) -> Handle:
    """The handle as the wrist camera sees it from here (the arm still). Uses fast local handle_seg.onnx first
    when `drinking.handle.finder` starts with 'model', or SAM3 first when it starts with 'sam3' (e.g. 'sam3_model'
    for close-up PRE recalibration), falling back automatically to the other finder."""
    from rammp_drinking import gaze, handle_model
    from rammp_feeding import scene
    from rammp_feeding.perception import world_points
    H = D().handle
    q = arm.q()
    cam = robot.cameras["camera"]
    since = time.time()
    _, rgb = cam.frame(after=since)
    n_dep = int(H.depth_frames if depth_frames is None else depth_frames)
    Dm = cam.depth_median(n_dep, since, wait_s=float(H.depth_wait_s))
    record.save_image(out, "colour.jpg", rgb, quality=95)
    record.save_npy(out, "depth.npy", Dm)
    W, uv, _ = world_points(arm.cam, arm, Dm, q)
    o, _ = scene.camera_pose(arm, q)
    cup_xy = gaze.last_cup_xy()

    finder = str(finder_override if finder_override is not None else (H.get("finder", "model_sam3") or "sam3")).lower()
    order = [tok for tok in finder.split("_") if tok in ("model", "sam3")] or ["sam3"]
    dets, best, face, whys = [], None, None, []
    why = "SAM3 found no handle (%s)" % ", ".join(H.prompts)
    finder_used = None

    for idx, src in enumerate(order):
        if best is not None:
            break
        has_next = idx + 1 < len(order)
        if src == "model" and handle_model.available():
            try:
                m_dets, m_said = handle_model.detect(rgb, conf=float(H.get("model_conf", 0.35)))
                log.info("  handle model: %s", m_said)
                if m_dets:
                    best, m_why, face, m_whys = _evaluate_dets(m_dets, W, uv, o, arm, q, rgb, H, cup_xy, fixed_R=fixed_R)
                    dets.extend(m_dets)
                    whys.extend(m_whys)
                    if best is not None:
                        finder_used = "model"
                    elif m_why:
                        why = m_why
                        log.info("  handle model candidate rejected (%s)%s", m_why,
                                 ": falling back to SAM3" if has_next else "")
            except Exception as e:  # noqa: BLE001
                log.warning("  handle model failed (%s: %s)%s", type(e).__name__, e,
                            ": falling back to SAM3" if has_next else "")
        elif src == "sam3":
            try:
                s_dets = robot.detect("camera", [str(p) for p in H.prompts], float(H.score_threshold))
                if s_dets:
                    best, s_why, face, s_whys = _evaluate_dets(s_dets, W, uv, o, arm, q, rgb, H, cup_xy, fixed_R=fixed_R)
                    dets.extend(s_dets)
                    whys.extend(s_whys)
                    if best is not None:
                        finder_used = "sam3"
                    elif s_why:
                        why = s_why
                        if has_next:
                            log.info("  SAM3 handle candidate rejected (%s): falling back to handle model", s_why)
                elif not whys:
                    why = "SAM3 found no handle (%s)" % ", ".join(H.prompts)
            except Exception as e:  # noqa: BLE001
                if not has_next:
                    raise
                log.warning("  SAM3 failed (%s: %s): falling back to handle model", type(e).__name__, e)

    if best is None and len(whys) > 1:                   # (the best-scored mask with depth: its reason, not the last
        first = next((w for ok, w in whys if ok), whys[0][1])   # mask's -- 2026-12-08: "2 depth points" hid a
        kind_s = "SAM3 " if any(d.label != "handle_model" for d in dets) else ""
        why = "%s (the first of %d %smasks; the others: %s)" % (  # 1839-point mask's failed window)
            first, len(whys), kind_s, "; ".join(w for _, w in whys if w != first))
    if out is not None and dets:                         # (the masks, packed: what the finder saw, for the record)
        record.save_npy(out, "masks.npy", np.packbits(np.stack([np.asarray(d.mask, bool) for d in dets]), axis=-1))
    record.save_json(out, "handle.json", dict(handle=None if best is None else best.to_json(), why=None if best else why,
                                              finder=finder_used,
                                              front_face=face if best is not None else None,
                                              detections=[dict(label=d.label, score=d.score, box=d.box) for d in dets]))
    if best is None:
        raise raised_by("camera", RuntimeError)(why)
    log.info("  the handle at (%.3f %.3f %.3f), its face %.0f deg off level toward the camera; %d points, %s %.2f",
             *best.p, np.degrees(np.arcsin(abs(best.R[2, 2]))), best.points,
             "model" if finder_used == "model" else "SAM3", best.score)
    if bool(H.get("z_from_table", False)):
        from rammp_drinking.mug import cup_table
        th = cup_table()[0]
        expected_z = None if th is None else float(th) + float(D().mug.handle_centre_above_bottom_m)
        if expected_z is None or abs(expected_z - float(best.p[2])) <= 0.03:
            best = on_table(best)
        else:
            log.info("  the handle at z %.3f is %+.0f mm off the nominal table (%.3f): keeping measured 3D height",
                     best.p[2], 1000 * (float(best.p[2]) - expected_z), float(th))
    return best


def on_table(h: Handle) -> Handle:
    """drinking.handle.z_from_table: h moved along its own x (up the handle: across and its turn as found) to the cup's
    table + mug.handle_centre_above_bottom_m. RuntimeError without the table's height or with the handle lying down."""
    from rammp_drinking.mug import cup_table
    th = cup_table()[0]
    if th is None:
        raise raised_by("site_config", RuntimeError)("drinking.handle.z_from_table needs the table's height (drinking.table.height_m, else "
                           "workspace.table_height_m: rammp kit calc touch-off)")
    x = h.R[:, 0]
    if abs(x[2]) < 0.5:
        raise raised_by("camera", RuntimeError)("drinking.handle.z_from_table: the handle's up %.0f deg off vertical -- the cup not standing?"
                           % np.degrees(np.arccos(min(1.0, abs(x[2])))))
    dz = float(th) + float(D().mug.handle_centre_above_bottom_m) - float(h.p[2])
    log.info("  the handle's height from the table: moved %+.0f mm up its face", 1000 * dz / x[2])
    record.event("handle_z_from_table", found_z=float(h.p[2]), moved_m=dz / float(x[2]))
    out = Handle(h.p + x * dz / x[2], h.R, h.points, h.score, h.size_m)
    if hasattr(h, "_view"):
        out._view = h._view
    return out


def _level(R: np.ndarray) -> np.ndarray:
    """R with its roll and pitch replaced (xyz Euler, the old system's): roll level_roll_deg, pitch 0, its yaw kept."""
    from scipy.spatial.transform import Rotation
    from rammp_drinking import vessel
    yaw = Rotation.from_matrix(R).as_euler("xyz")[2]
    return Rotation.from_euler("xyz", [np.radians(float(vessel.G().level_roll_deg)), 0.0, yaw]).as_matrix()


def grasp_pose(h: Handle, offset_m) -> tuple[np.ndarray, np.ndarray]:
    """A tool pose (position, R) in the base frame: offset_m in the handle's frame, its orientation levelled."""
    from scipy.spatial.transform import Rotation
    from rammp_drinking import vessel
    G = vessel.G()
    R0 = h.R @ Rotation.from_euler("xyz", np.radians(np.asarray(G.rpy_deg, float))).as_matrix()
    return h.p + h.R @ np.asarray(offset_m, float), _level(R0)


def grasp_poses(h: Handle) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    from rammp_drinking import vessel
    G = vessel.G()
    return {k: grasp_pose(h, G[k + "_m"]) for k in ("pre", "inside_bottom", "inside_top", "lifted")}


def nominal() -> Handle:
    """A handle standing upright at the origin, its face toward the arm's base (-x): where the cup sits in the gripper
    when no handle was seen (its place relative to the tool does not depend on where the cup stood)."""
    return Handle(np.zeros(3), np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]).T)


def handle_in_tool(h: Handle) -> np.ndarray:
    """4 x 4 tool <- handle at the grasp (inside_top): where the cup sits in the gripper."""
    from rammp_drinking import vessel
    T, R = grasp_pose(h, vessel.G().inside_top_m)
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = R, T
    return np.linalg.inv(G) @ h.matrix()

