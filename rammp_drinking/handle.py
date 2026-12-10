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


def window(mask: np.ndarray, arm, q, p: np.ndarray, R: np.ndarray, size_m) -> np.ndarray:
    """The centre of the handle's window (size_m: its [height, width], a ruler) on the handle's plane (p, R): an
    opening inside the mask's outline (_holes, largest first, at least handle.min_opening_px) between half and 1.2
    times the window's size both ways, placed from its edges on the camera's side -- the top bar's underside and the
    nearer post, whose inner faces the camera cannot see (from above, the sill's top face hides the window's bottom;
    from one side, the far post's inner face hides that side) -- and the window's size. ValueError without one (a mask
    that took the window in, seen edge-on): the fingers are not sent to a guess."""
    from rammp_feeding import scene
    hh, ww = (float(v) for v in size_m)
    o, Rc = scene.camera_pose(arm, q)
    if abs(float(Rc[:, 2] @ R[:, 2])) < 0.3:
        raise raised_by("camera", ValueError)("the handle's face is nearly edge-on to the camera")
    holes = _holes(mask)
    c = arm.cam.colour
    seen = []
    for i in (1 + np.argsort(-holes[2][1:, 4]) if holes is not None else []):
        if holes[2][i, 4] < int(D().handle.min_opening_px):
            break
        v, u = np.nonzero(holes[1] == i)
        d = np.stack([(u - c.cx) / c.fx, (v - c.cy) / c.fy, np.ones(len(u))], 1) @ Rc.T
        a = (o + d * (float((p - o) @ R[:, 2]) / (d @ R[:, 2]))[:, None] - p) @ R[:, :2]   # on the plane: up, across
        lo, hi = a.min(0), a.max(0)
        seen.append("%.0f x %.0f" % tuple(1000 * (hi - lo)))
        if not (0.5 * hh <= hi[0] - lo[0] <= 1.2 * hh and 0.5 * ww <= hi[1] - lo[1] <= 1.2 * ww):
            continue
        rel_o = (o - p) @ R
        lat_deg = float(np.degrees(np.arctan2(abs(float(rel_o[1])), max(1e-6, float(rel_o[2])))))
        side = np.where(rel_o[:2] >= 0, 1.0, -1.0)    # the camera's side of the plane's centre, each way
        edge = np.where(side > 0, hi, lo)
        ctr = edge - side * np.array([hh, ww]) / 2
        # Straight-on view (< 15 deg horizontal obliqueness): both inner posts are symmetrically visible with no
        # 3D post-wall occlusion, so the measured horizontal midpoint centers the fingers cleanly inside the opening.
        if lat_deg < 15.0 and 0.65 * ww <= hi[1] - lo[1] <= 1.15 * ww:
            ctr[1] = 0.5 * (lo[1] + hi[1])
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


def find(robot, arm, out: Path | None = None) -> Handle:
    """The handle as the wrist camera sees it from here (the arm still)."""
    from rammp_drinking import gaze
    from rammp_feeding import scene
    from rammp_feeding.perception import _in, world_points
    H = D().handle
    q = arm.q()
    cam = robot.cameras["camera"]
    since = time.time()
    _, rgb = cam.frame(after=since)
    Dm = cam.depth_median(int(H.depth_frames), since, wait_s=float(H.depth_wait_s))
    record.save_image(out, "colour.jpg", rgb, quality=95)
    record.save_npy(out, "depth.npy", Dm)
    dets = robot.detect("camera", [str(p) for p in H.prompts], float(H.score_threshold))
    W, uv, _ = world_points(arm.cam, arm, Dm, q)
    o, _ = scene.camera_pose(arm, q)
    cup_xy = gaze.last_cup_xy()
    cands = []
    for d in dets:
        pts = W[_in(d.mask, uv)]
        if len(pts):
            pts = pts[np.linalg.norm(pts - np.median(pts, 0), axis=1) < float(H.inlier_m)]
        key = (float(np.linalg.norm(np.median(pts, 0)[:2] - np.asarray(cup_xy, float)))
               if (cup_xy is not None and len(pts)) else 0.0, -float(d.score))
        cands.append((key, d, pts))
    cands.sort(key=lambda t: t[0])
    best, why, face = None, "SAM3 found no handle (%s)" % ", ".join(H.prompts), None
    whys: list[tuple[bool, str]] = []                    # (enough depth, why) per mask tried, best-scored first
    for _, d, pts in cands:
        if why and whys and whys[-1][1] is None:
            whys[-1] = (whys[-1][0], why)
        whys.append((len(pts) >= int(H.min_points), None))
        tag = "SAM3 %r %.2f" % (d.label, d.score)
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
        except ValueError as e:                          # (a level face: the holder's top, a lid -- the next mask)
            why = "%s (SAM3 %r)" % (e, d.label)
            continue
        if H.get("window_m", None) is not None:        # the window's measured size: its front face and its window
            try:
                p, R, face = front_face(pts, o)
                log.info("  the handle's front face: %d of its %d points in its 10 mm layer, spread %.1f mm std, %.1f mm "
                         "5-95%%, its normal %.0f deg round from the camera's", face["points"], face["of"],
                         face["std_mm"], face["width_mm"], np.degrees(np.arccos(np.clip(
                             R[:2, 2] @ (o - p)[:2] / max(1e-9, np.linalg.norm((o - p)[:2])), -1.0, 1.0))))
                p = window(d.mask, arm, q, p, R, H.window_m)
            except ValueError as e:
                why = "%s (%s)" % (e, tag)
                continue
            log.info("  the handle's window placed from its top bar and nearer post (%.0f x %.0f mm)",
                     *(1000 * float(v) for v in H.window_m))
        elif (hole := opening(d.mask, arm, q, p, R)) is not None:
            log.info("  the handle's opening %.0f x %.0f mm (high x across), %.0f mm from its outline's centre",
                     1000 * hole[1][0], 1000 * hole[1][1], 1000 * np.linalg.norm(hole[0] - p))
            p = hole[0]
        best = Handle(p, R, len(pts), float(d.score), size)
        from types import SimpleNamespace
        H_im, W_im = rgb.shape[:2]
        bx = d.box if d.box is not None and len(d.box) == 4 else None
        clipped = bool(bx is not None and (bx[0] <= 18 or bx[1] <= 18 or bx[2] >= W_im - 18 or bx[3] >= H_im - 18))
        cam_dist_m = float(np.linalg.norm(p - o))
        rel_o = (o - p) @ R
        oblique_deg = float(np.degrees(np.arctan2(abs(float(rel_o[1])), max(1e-6, float(rel_o[2])))))
        best._view = SimpleNamespace(mask=d.mask, q=q, window_m=H.get("window_m", None), box=bx, clipped=clipped,
                                     cam_dist_m=cam_dist_m, oblique_deg=oblique_deg)
        break
    if whys and whys[-1][1] is None:
        whys[-1] = (whys[-1][0], why)
    if best is None and len(whys) > 1:                   # (the best-scored mask with depth: its reason, not the last
        first = next((w for ok, w in whys if ok), whys[0][1])   # mask's -- 2026-12-08: "2 depth points" hid a
        why = "%s (the first of %d SAM3 masks; the others: %s)" % (    # 1839-point mask's failed window)
            first, len(whys), "; ".join(w for _, w in whys if w != first))
    if out is not None and dets:                         # (the masks, packed: what SAM3 saw, for the record)
        record.save_npy(out, "masks.npy", np.packbits(np.stack([np.asarray(d.mask, bool) for d in dets]), axis=-1))
    record.save_json(out, "handle.json", dict(handle=None if best is None else best.to_json(), why=None if best else why,
                                              front_face=face if best is not None else None,
                                              detections=[dict(label=d.label, score=d.score, box=d.box) for d in dets]))
    if best is None:
        raise raised_by("camera", RuntimeError)(why)
    log.info("  the handle at (%.3f %.3f %.3f), its face %.0f deg off level toward the camera; %d points, SAM3 %.2f",
             *best.p, np.degrees(np.arcsin(abs(best.R[2, 2]))), best.points, best.score)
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
    yaw = Rotation.from_matrix(R).as_euler("xyz")[2]
    return Rotation.from_euler("xyz", [np.radians(float(D().grasp.level_roll_deg)), 0.0, yaw]).as_matrix()


def grasp_pose(h: Handle, offset_m) -> tuple[np.ndarray, np.ndarray]:
    """A tool pose (position, R) in the base frame: offset_m in the handle's frame, its orientation levelled."""
    from scipy.spatial.transform import Rotation
    G = D().grasp
    R0 = h.R @ Rotation.from_euler("xyz", np.radians(np.asarray(G.rpy_deg, float))).as_matrix()
    return h.p + h.R @ np.asarray(offset_m, float), _level(R0)


def grasp_poses(h: Handle) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    G = D().grasp
    return {k: grasp_pose(h, G[k + "_m"]) for k in ("pre", "inside_bottom", "inside_top", "lifted")}


def nominal() -> Handle:
    """A handle standing upright at the origin, its face toward the arm's base (-x): where the cup sits in the gripper
    when no handle was seen (its place relative to the tool does not depend on where the cup stood)."""
    return Handle(np.zeros(3), np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]).T)


def handle_in_tool(h: Handle) -> np.ndarray:
    """4 x 4 tool <- handle at the grasp (inside_top): where the cup sits in the gripper."""
    T, R = grasp_pose(h, D().grasp.inside_top_m)
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = R, T
    return np.linalg.inv(G) @ h.matrix()

