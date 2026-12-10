"""The soda can (drinking.vessel: can; drinking.can): found by the wrist camera, gripped round its side with the fingers
CLOSING, let go of by OPENING them. Its grip is a Handle-shaped frame (vessel.py): the can's axis at grip_from_top_frac under its
height above the table, x up, z level toward where the gripper comes in -- so the grasp's poses, the carried cylinder,
the lift, the carry, the held check and the set-down are the mug's code on the can's numbers.

find      SAM3 on can.prompts in the wrist camera; each mask's outline fitted (round_fit) with the can's radius: its
          axis from the outline's angle and its bisector, so it does not lean on the depth (the OAK-D Pro reads a can
          0.3 m away ~25% too far); from afar, its width and height from the depth checked against the can's; its grip
          height from the table (grip_from_top_frac under its top); the way in the first of can.approach_turns_deg (about the bearing
          from the arm's base) with an arm shape all the way down, in and up (pick_checks.arm_shape)
centre    at pre, the can measured once more from right in front of it (can.centre_check) and the grip moved there
squeeze   the fingers commanded to can.grip.squeeze_to under can.grip.force: where they stop is the hold (no miss
          verdict; the hold's checks from the lift on watch for a slip)
"""

from __future__ import annotations

import logging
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
    """The squeeze's position (can.grip.squeeze_to, 0 open .. 1 closed): the fingers stop on the can before it, under
    can.grip.force. Refused (a site error) where the pads would be at least the can's width apart there (no squeeze) or
    under 30 mm (through it)."""
    g, c = C().grip, C()
    pos = float(g.squeeze_to)
    gap = gap_at(pos)
    if not 0.030 <= gap < 2 * float(c.radius_m):
        raise raised_by("site_config", ValueError)("drinking.can.grip.squeeze_to %.2f: the pads %.0f mm apart there, "
                                                   "between 30 mm and the can's %.0f mm wanted" % (
                                                       pos, 1000 * gap, 2000 * float(c.radius_m)))
    return pos


# ------------------------------------------------------------------ the grip frame
def frame(turn_deg: float) -> np.ndarray:
    """base <- grip frame: x up, z level facing the chair (-x) turned turn_deg anticlockwise from above, y = z x x."""
    a = np.radians(float(turn_deg))
    z = np.array([-np.cos(a), -np.sin(a), 0.0])
    x = np.array([0.0, 0.0, 1.0])
    return np.stack([x, np.cross(z, x), z], 1)


def grip_at(xy, tz: float, turn_deg: float = 0.0, gh: float | None = None) -> Handle:
    """The grip frame of a can at xy on the table tz: gh over the table (None: grip_height())."""
    return Handle(np.array([float(xy[0]), float(xy[1]), float(tz) + (grip_height() if gh is None else float(gh))]),
                  frame(turn_deg))


def _fingertips_px():
    """The wrist camera's pixels the fingertips cover ([u0, v0, u1, v1]: utensil.image_region_px, the site's), or None:
    outline rows whose edge falls there are not the can's."""
    from rammp_feeding.config import cfg
    v = cfg.get("utensil.image_region_px", None)
    return None if v is None else [float(x) for x in v]


def _on_table(xy, ext, r: float) -> bool:
    """xy on the cup's table (its extent {x: [near, far], y: [right, left]}, the radius over its edges); no extent:
    True."""
    try:
        (x0, x1), (y0, y1) = ([float(v) for v in ext["x"]], [float(v) for v in ext["y"]])
    except (TypeError, KeyError, ValueError):
        return True
    return x0 - r <= float(xy[0]) <= x1 + r and y0 - r <= float(xy[1]) <= y1 + r


def _pack_cand(k: dict, tz: float, q, n_others: int) -> dict:
    """Convert one fitted candidate dict into measure()'s output dict."""
    f, d = k["f"], k["d"]
    return dict(xy=[float(v) for v in f.xy], tz=tz, points=f.n_rows, score=float(d.score),
                size_m=[float(f.height_m), float(k["dia"])], label=d.label, mask=d.mask, q=q,
                how="its outline's %s" % k["how"],
                measured=dict(height_m=round(float(f.height_m), 4), radius_m=round(0.5 * f.widest(), 4))
                if k["far"] else None,
                depth=dict(range_m=round(f.range_m, 3), spread_m=round(f.spread_m, 4), rows=f.n_rows,
                           view_table_z=round(f.table_z, 4), from_depth=bool(k["far"]),
                           others=n_others))


def _capture_view(robot, arm, out: Path | None = None, name: str = "can") -> dict:
    """Capture one still wrist-camera colour + median depth frame and joint state (no SAM3 call yet)."""
    H = D().handle
    q = arm.q()
    cam = robot.cameras["camera"]
    since = time.time()
    _, rgb = cam.frame(after=since)
    Dm = cam.depth_median(int(H.depth_frames), since, wait_s=float(H.depth_wait_s))
    record.save_image(out, "%s_colour.jpg" % name, rgb, quality=95)
    record.save_npy(out, "%s_depth.npy" % name, Dm)
    return dict(rgb=np.asarray(rgb, np.uint8), Dm=Dm, q=q, name=name)


def _fit_view_dets(dets, arm, Dm, q, out: Path | None = None, near_xy=None, near_m: float | None = None,
                   name: str = "can") -> tuple[list[dict], str | None]:
    """Fit all valid round-vessel candidates from SAM3 detections on one view's native depth + joint pose."""
    from rammp_drinking import round_fit
    from rammp_drinking.mug import cup_table
    from rammp_feeding import scene
    from rammp_feeding.perception import world_points
    c = C()
    F = c.fit
    tz, ext = cup_table()
    if tz is None:
        raise raised_by("site_config", RuntimeError)("the can's table height is not set (drinking.table.height_m, else "
                                                      "workspace.table_height_m): the can's grip height comes from it")
    tz = float(tz)
    r, ht = float(c.radius_m), float(c.height_m)
    fresh = name == "can" or name.startswith("can_scan")
    gh = grip_height(ht) if fresh else grip_height()         # (fresh find/scan: nominal can; can_pre: this vessel's)
    lo, hi = (float(v) for v in c.size_tol)
    W, uv, _ = world_points(arm.cam, arm, Dm, q)
    o, Ro = scene.camera_pose(arm, q)
    skip = _fingertips_px()
    why, seen, cands, G = "SAM3 found no can (%s)" % ", ".join(str(p) for p in c.prompts), [], [], None
    for d in sorted(dets, key=lambda d: -d.score):
        m = np.asarray(d.mask, bool)
        if not m.any():
            continue
        if G is None or G.shape[:2] != m.shape:
            G = round_fit.grid(W, uv, m.shape)
        tag = "SAM3 %r %.2f" % (d.label, d.score)
        f, how = round_fit.fit(m, G, o, Ro, arm.cam.colour, tz, table_tol_m=float(F.table_tol_m), skip_px=skip,
                               min_rows=int(F.min_rows))
        far = f is not None and f.range_m >= float(F.depth_from_m)
        if not far:                                          # (near: placed from its outline at the grip's height)
            f, how = round_fit.fit(m, G, o, Ro, arm.cam.colour, tz, radius_m=r, radius_at_m=gh,
                                   band_m=float(F.band_m), skip_px=skip, min_rows=int(F.min_rows))
        if f is None:
            seen.append("%s: %s" % (tag, how))
            continue
        if any(np.linalg.norm(f.xy - k["xy"]) < r for k in cands):
            continue                                         # (the same thing, another prompt's mask)
        if not _on_table(f.xy, ext, r):
            seen.append("%s at (%.3f, %.3f) is off the table (drinking.table.extent_m)" % (tag, *f.xy))
            continue
        dia_h = min(gh, float(f.rows[:, 0].max())) if far and len(f.rows) else gh
        dia = f.diameter_at(dia_h, float(F.band_m)) or 0.0
        if far and not (lo * 2 * r <= dia <= hi * 2 * r and lo * ht <= f.height_m <= hi * ht):
            seen.append("%s is %.0f mm across %.0f mm up, %.0f mm high: not %.0f mm across there, about %.0f mm high "
                        "(drinking.can.size_tol %.2f-%.2f)" % (tag, 1000 * dia, 1000 * gh, 1000 * f.height_m,
                                                              2000 * r, 1000 * ht, lo, hi))
            continue
        not_it = not_the_handle(np.r_[f.xy, tz][None, :], d.label)
        if not_it:
            seen.append(not_it.replace("the handle", "the can"))
            continue
        off = None if near_xy is None else float(np.linalg.norm(f.xy - np.asarray(near_xy, float)[:2]))
        if off is not None and near_m is not None and off > float(near_m) + r:
            seen.append("%s is %.0f mm from where the can was (at most %.0f)" % (tag, 1000 * off,
                                                                               1000 * (float(near_m) + r)))
            continue
        cands.append(dict(xy=f.xy, off=off, d=d, f=f, how=how, dia=dia, far=far))
    if near_xy is not None:
        cands.sort(key=lambda k: k["off"])
    items = [_pack_cand(k, tz, q, len(cands) - 1) for k in cands]
    best, k = (items[0], cands[0]) if items else (None, None)
    if items:
        for k2 in cands[1:]:
            seen.append("SAM3 %r %.2f, another can at (%.3f, %.3f)" % (k2["d"].label, k2["d"].score, *k2["xy"]))
    elif seen:
        why = seen[0] if len(seen) == 1 else "%s (and %d more)" % (seen[0], len(seen) - 1)
    for line in seen:
        log.info("    not the can: %s", line)
    record.save_json(out, "%s.json" % name, dict(
        can=None if best is None else {kk: v for kk, v in best.items() if kk not in ("mask", "q")},
        profile=None if k is None else k["f"].summary(),
        why=None if best else why, rejected=seen,
        detections=[dict(label=d.label, score=d.score, box=d.box) for d in dets]))
    return items, (None if items else why)


def _measure_view(robot, arm, out: Path | None = None, near_xy=None, near_m: float | None = None,
                  name: str = "can") -> tuple[list[dict], np.ndarray | None, str | None]:
    """Capture one wrist-camera view, run SAM3, and return ALL valid fitted can candidates in robot base frame:
    (items sorted by priority, rgb frame, failure_why_if_empty)."""
    c = C()
    cap = _capture_view(robot, arm, out, name=name)
    dets = robot.detect("camera", [str(p) for p in c.prompts], float(c.score_threshold))
    items, why = _fit_view_dets(dets, arm, cap["Dm"], cap["q"], out, near_xy=near_xy, near_m=near_m, name=name)
    return items, cap["rgb"], why


def _slice_vertical_detections(all_dets, H: int, W: int, n_views: int) -> list[list]:
    """Slice masks returned from a vertically stacked (n_views*H x W) SAM3 call back into per-view H x W masks."""
    from types import SimpleNamespace
    per_view: list[list] = [[] for _ in range(n_views)]
    for d in all_dets:
        m = np.asarray(d.mask, bool)
        if m.shape[0] != H * n_views or m.shape[1] != W:
            continue
        for i in range(n_views):
            sub = m[i * H:(i + 1) * H, :]
            if int(sub.sum()) < 20:
                continue
            ys, xs = np.nonzero(sub)
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            per_view[i].append(SimpleNamespace(label=d.label, score=d.score, box=box, mask=sub))
    return per_view


def _detect_joined_vertical(robot, rgbs: list[np.ndarray], prompts: list[str], threshold: float):
    """Stack equal-sized RGB views vertically (e.g. 2 x 640x400 -> 640x800: near-square inside SAM3's 1008x1008
    vision encoder -> ~2x faster than separate calls with 0.1-0.4 mm 3D accuracy) and run ONE SAM3 call on a
    temporary ROS 2 image topic, slicing masks back to each view's native H x W. Returns None if robot lacks a live
    ROS 2 SAM3 client (e.g. offline tests -> caller falls back to per-view detect)."""
    if len(rgbs) < 2 or not (hasattr(robot, "node") and hasattr(robot, "_detect") and hasattr(robot, "_types")):
        return None
    shapes = {r.shape[:2] for r in rgbs}
    if len(shapes) != 1:
        return None
    import threading
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image as RosImage
    from rammp_feeding.ros import detections as decode_detections

    H, W = rgbs[0].shape[:2]
    comp = np.ascontiguousarray(np.concatenate([np.asarray(r, np.uint8) for r in rgbs], axis=0))
    topic = "/drinking/scan_merged"
    msg = RosImage()
    msg.height, msg.width = int(comp.shape[0]), int(comp.shape[1])
    msg.encoding = "rgb8"
    msg.step = int(comp.shape[1] * 3)
    msg.data = comp.tobytes()

    pub = robot.node.create_publisher(RosImage, topic, qos_profile_sensor_data)
    stop = threading.Event()

    def _pump():
        while not stop.is_set():
            msg.header.stamp = robot.node.get_clock().now().to_msg()
            pub.publish(msg)
            stop.wait(0.08)

    th = threading.Thread(target=_pump, daemon=True)
    th.start()
    try:
        if not robot._detect.wait_for_service(timeout_sec=3.0):
            return None
        Req = robot._types["Detect"].Request
        r = robot._wait(robot._detect.call_async(
            Req(prompts=list(prompts), image_topic=topic, score_threshold=float(threshold))),
            30.0, "SAM3 did not answer")
        if not r.success:
            log.info("    joined SAM3 failed (%s): falling back to per-view detect", r.message)
            return None
        all_dets = decode_detections(r.detections)
    except Exception as e:  # noqa: BLE001
        log.info("    joined SAM3 error (%s): falling back to per-view detect", e)
        return None
    finally:
        stop.set()
        th.join(timeout=1.0)
        try:
            robot.node.destroy_publisher(pub)
        except Exception:  # noqa: BLE001
            pass

    return _slice_vertical_detections(all_dets, H, W, len(rgbs))


def measure(robot, arm, out: Path | None = None, near_xy=None, near_m: float | None = None, name: str = "can"):
    """The can (or a cup as wide at the grip's height) as the wrist camera sees it from here (the arm still) ->
    (dict(xy, tz, points, score, size_m, label, mask, q, how, measured, depth), None) or (None, why)."""
    items, _, why = _measure_view(robot, arm, out, near_xy=near_xy, near_m=near_m, name=name)
    return (items[0], None) if items else (None, why)


def merge_candidates(all_items: list[dict], radius_m: float, near_xy=None, prefer_closest: bool = True) -> list[dict]:
    """Merge base-frame can detections across multiple scan views: deduplicate detections within 1.5 * radius_m
    (keeping the tighter spread / richer outline fit), then order by distance to near_xy (if given), else closest
    to the robot base (prefer_closest), else highest SAM3 score."""
    merge_d = 1.5 * float(radius_m)

    def _quality(it: dict) -> tuple:
        d = it.get("depth") or {}
        return (float(d.get("spread_m", 1.0)), -int(it.get("points", 0)), -float(it.get("score", 0.0)))

    merged: list[dict] = []
    for it in all_items:
        xy = np.asarray(it["xy"], float)
        match = next((i for i, m in enumerate(merged)
                      if float(np.linalg.norm(xy - np.asarray(m["xy"], float))) < merge_d), None)
        if match is None:
            merged.append(it)
        elif _quality(it) < _quality(merged[match]):
            merged[match] = it
    if near_xy is not None:
        ref = np.asarray(near_xy, float)[:2]
        merged.sort(key=lambda it: float(np.linalg.norm(np.asarray(it["xy"], float) - ref)))
    elif prefer_closest:
        merged.sort(key=lambda it: float(np.hypot(it["xy"][0], it["xy"][1])))
    else:
        merged.sort(key=lambda it: -float(it.get("score", 0.0)))
    return merged


def _save_scan_merged(out: Path | None, views: list[tuple[float, np.ndarray | None, list[dict]]],
                      chosen_xy=None) -> None:
    """Save a side-by-side stitched debug image (leftmost scan view on the left -> center on the right) with
    detected can masks and robot-base distances drawn."""
    if out is None or not views:
        return
    try:
        import cv2
        tiles = []
        for dy, rgb, items in sorted(views, key=lambda v: -v[0]):   # leftmost (+y) on left, center (0) on right
            if rgb is None:
                continue
            img = np.asarray(rgb, np.uint8).copy()
            for it in items:
                m = it.get("mask")
                if m is None:
                    continue
                mb = np.asarray(m, bool)
                is_pick = chosen_xy is not None and float(np.linalg.norm(
                    np.asarray(it["xy"], float) - np.asarray(chosen_xy, float))) < 0.05
                col = (255, 220, 0) if is_pick else (0, 220, 80)
                img[mb] = (0.65 * img[mb] + 0.35 * np.array(col)).astype(np.uint8)
                ys, xs = np.nonzero(mb)
                if len(xs):
                    r_base = float(np.hypot(it["xy"][0], it["xy"][1]))
                    txt = "%s %.2fm" % ("PICK" if is_pick else "can", r_base)
                    cv2.putText(img, txt, (int(xs.min()), max(18, int(ys.min()) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            lbl = "center" if abs(dy) < 1e-3 else "left +%.0fcm" % (100 * dy)
            cv2.putText(img, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(img)
        if tiles:
            record.save_image(out, "scan_merged.jpg", np.concatenate(tiles, axis=1), quality=92)
    except Exception:  # noqa: BLE001
        pass


def turns_for(xy) -> list[float]:
    """The ways in to try for a can at xy, in order (deg from facing the chair): can.approach_turns_deg about the
    bearing from the arm's base to it -- a can is round, so straight out from the base first, wherever it stands."""
    b = float(np.degrees(np.arctan2(float(xy[1]), float(xy[0]))))
    return [b + float(v) for v in (C().get("approach_turns_deg", None) or [0.0])]


def _rect_dist(p: np.ndarray, box: dict) -> float:
    """Seen from above, how far p is from a box (mug.stand_obstacles': position, dims, rpy_deg) -- 0 inside it."""
    c = np.asarray(box["position"], float)[:2]
    yaw = np.radians(float((box.get("rpy_deg") or [0.0, 0.0, 0.0])[2]))
    d = np.asarray(p, float)[:2] - c
    u = np.array([np.cos(yaw) * d[0] + np.sin(yaw) * d[1], -np.sin(yaw) * d[0] + np.cos(yaw) * d[1]])
    e = np.maximum(np.abs(u) - 0.5 * np.asarray(box["dims"], float)[:2], 0.0)
    return float(np.hypot(*e))


def clear_of_stand(xy, turn_deg: float) -> tuple[bool, str]:
    """The way in at turn_deg clear of the fork's stand (mug.stand_obstacles: its box, the fork standing in it): seen
    from above, the corridor the open fingers and the wrist behind them sweep from above pre down and in to the grip --
    the can's axis back along the way in past pre by can.stand.back_m, can.stand.half_width_m either side -- meets
    neither. No stand known: clear."""
    from rammp_drinking.mug import stand_obstacles
    boxes = stand_obstacles()
    if not boxes:
        return True, "no stand known"
    S = C().get("stand", None) or {}
    w, back = float(S.get("half_width_m", 0.055)), float(S.get("back_m", 0.20))
    g = G()
    z = frame(turn_deg)[:, 2]
    length = float(np.asarray(g.pre_m, float)[2]) + back
    pts = np.asarray(xy, float)[:2] + np.outer(np.linspace(0.0, length, max(2, int(length / 0.005))), z[:2])
    near = min((min(_rect_dist(p, b) for p in pts), b["name"]) for b in boxes)
    if near[0] < w:
        return False, "the way in turned %+.0f deg passes %.0f mm from the %s (at least %.0f)" % (
            turn_deg, 1000 * near[0], near[1].replace("_", " "), 1000 * w)
    return True, "%.0f mm from the %s" % (1000 * near[0], near[1].replace("_", " "))


def chain_clear(arm, xy, tz: float, turn_deg: float, q0, gh: float | None = None) -> tuple[bool, str, list | None]:
    """The pick's own straight lines at this way in, checked as arm.straight checks them while the can is handled (our
    boxes -- the fork's stand, the user -- and the gripper's and the wrist's own links): from the arm shape the pick
    takes above it (pick_checks.arm_shape with actions._arm_shape_for_handle's seeds) down to pre, in round the can,
    and the lift with it. -> (clear, why, the arm shape above it: the pick's own, kept for it)."""
    from rammp_drinking import pick_checks, reachability
    from rammp_drinking.mug import Gripper, Mug
    g = G()
    A = pick_checks.setting(g, "arm_shape")
    h = grip_at(xy, tz, turn_deg, gh)
    P = grasp_poses(h)
    seeds = reachability.diverse_seeds(arm, q0=q0, cup_xy=np.asarray(xy, float)[:2],
                                       yaw_deg=float(np.degrees(np.arctan2(-h.R[1, 2], -h.R[0, 2]))))
    q, _ = pick_checks.arm_shape(arm, P, float(g.rise_m), list(q0), seeds, float(A["min_margin_deg"]),
                                 n_random=int(A["seeds"]), spread_deg=float(A["spread_deg"]))
    if q is None:
        return False, "no arm shape above it", None
    above = [float(v) for v in q]
    was = arm.held
    try:
        arm.hold(Gripper(tz, h))
        for name, key, inside in (("down in front of the can", "pre", ("cup",)), ("in round the can", "inside_bottom",
                                                                                  ("cup",))):
            path, err, _ = arm.line(q, *P[key], 0.005)
            if path is None:
                return False, "%s: no straight line (%s)" % (name, err), None
            arm.check_world(path, name, inside=inside, links=True)
            q = path[-1]
        arm.hold(Mug(h, tz, kin=arm.kin))
        path, err, _ = arm.line(q, *P["lifted"], 0.005)
        if path is None:
            return False, "the lift: no straight line (%s)" % err, None
        arm.check_world(path, "lift the can", inside=("table",), carrying=True, links=True)
    except MoveError as e:
        return False, str(e), None
    finally:
        arm.hold(was)
    return True, "down, in and the lift clear", above


_ABOVE: dict = {}                                        # (xy, tz, turn) -> the arm shape above it reach found


def _key(xy, z: float, turn: float) -> tuple:
    return (round(float(xy[0]), 3), round(float(xy[1]), 3), round(float(z), 3), round(float(turn), 1))


def above_for(h: Handle, tz: float) -> list | None:
    """The arm shape above the grip h that reach found with its way in (None: not found there, or h moved since)."""
    turn = float(np.degrees(np.arctan2(-h.R[1, 2], -h.R[0, 2])))
    return _ABOVE.get(_key(h.p[:2], h.p[2], turn))


def reach(arm, xy, tz: float, q0=None, deadline: float | None = None,
          gh: float | None = None) -> tuple[float | None, bool | None, str]:
    """The way in to a can standing at xy: the first of can.approach_turns_deg (turns_for) clear of the fork's stand
    seen from above (clear_of_stand, cheap) whose arm shape above it reaches down, in and up, its straight lines passing
    as arm.straight will check them (chain_clear: the pick's own arm shape and checks, the gripper and the wrist beside
    the stand) -- that arm shape kept for the pick (above_for). -> (turn, True, how), (None, False, why): none of the
    turns -- the pick would refuse --, or (None, None, why): the deadline (time.time()) passed first, not decided. q0:
    the arm's joints there (the look's; None: the arm's now)."""
    turns = turns_for(xy)
    q0 = list(arm.q() if q0 is None else q0)
    blocked = {}
    t0 = time.time()
    for k, t in enumerate(turns):
        if deadline is not None and time.time() >= deadline:
            return None, None, "not decided in %.1f s (%d of %d ways in tried)" % (time.time() - t0, k, len(turns))
        ok, why = clear_of_stand(xy, t)
        if not ok:
            blocked[t] = why
            continue
        ok, why, q = chain_clear(arm, xy, tz, t, q0, gh)
        k_ab = _key(xy, tz + (grip_height() if gh is None else float(gh)), t)
        if ok:
            _ABOVE[k_ab] = q
            return t, True, "the way in turned %+.0f deg from facing the chair (%s; %d tried, %.1f s)" % (
                t, why, k + 1, time.time() - t0)
        _ABOVE.pop(k_ab, None)
        blocked[t] = "turned %+.0f deg: %s" % (t, why)
    why = "; ".join(list(dict.fromkeys(blocked.values()))[:4])
    if all("fork" in w for w in blocked.values()):
        return None, False, "every way in to the can passes the fork's stand (%s; %.1f s)" % (why, time.time() - t0)
    return None, False, "no way in reaches the can clear of the fork's stand (%s; %.1f s)" % (why, time.time() - t0)


def choose_turn(arm, xy, tz: float, gh: float | None = None) -> tuple[float, str]:
    """The way in (reach, from where the arm is; gh: the grip's height); none: the first turn -- the pick's own check
    then refuses."""
    t, ok, how = reach(arm, xy, tz, gh=gh)
    if ok:
        return t, how
    return turns_for(xy)[0], how + ": the first"


def _build_handle(arm, got: dict, turn: float, how: str, gh: float) -> Handle:
    """Build a Handle from a fitted can dict and log/record can_found."""
    if got.get("measured"):
        got["measured"]["grip_h_m"] = round(float(gh), 4)
    h = grip_at(got["xy"], got["tz"], turn, gh)
    h.points, h.score, h.size_m = got["points"], got["score"], got["size_m"]
    h.measured = got.get("measured")                     # (its own height and widest, seen from afar: vessel.M())
    from types import SimpleNamespace
    h._view = SimpleNamespace(mask=got["mask"], q=got["q"], window_m=None)
    log.info("  the can at (%.3f %.3f), its grip %.0f mm over the table (z %.3f): SAM3 %r %.2f, %d outline rows, seen "
             "%.0f high x %.0f across from %.2f m; %s; %s", *got["xy"], 1000 * gh, h.p[2], got["label"],
             got["score"], got["points"], 1000 * got["size_m"][0], 1000 * got["size_m"][1], got["depth"]["range_m"],
             got["how"], how)
    record.event("can_found", xy=got["xy"], grip=[float(v) for v in h.p], turn_deg=turn, score=got["score"],
                 points=got["points"], size_m=got["size_m"], how=got["how"], **got["depth"])
    return h


def _scan_left_stops(robot, arm, out: Path | None, near_xy, near_m, scan_travel, step) -> tuple[list[dict], list, str]:
    """Capture center (current drink_scan pose) + configurable horizontal-left (+y) scan stops, returning all
    per-view base-frame can detections, visual tiles, and the first refusal reason if none seen.
    When join_images is enabled on a live ROS 2 robot, all captured scan frames are vertically stacked (640x800
    for 2 views) into ONE SAM3 call (~2x faster, 0.1-0.4 mm 3D accuracy) and fitted against each view's native
    depth and joint pose."""
    import math
    from rammp_feeding.arm import PlanError
    from rammp_feeding.geometry import rot
    c = C()
    sc = c.get("scan", None) or {}
    left_m = float(sc.get("left_m", 0.0) or 0.0)
    steps = int(sc.get("steps", 0) or 0)
    yaw_scale = float(sc.get("yaw_scale", 1.0) or 0.0)
    can_join = bool(sc.get("join_images", True)) and hasattr(robot, "node") and hasattr(robot, "_detect") and hasattr(robot, "_types")
    T0, R0 = arm.tool()
    all_items: list[dict] = []
    views: list[tuple[float, np.ndarray | None, list[dict]]] = []
    whys: list[str] = []

    if can_join:
        caps: list[tuple[float, dict]] = [(0.0, _capture_view(robot, arm, out, name="can_scan_0"))]
        for i in range(1, steps + 1):
            dy = left_m * i / steps
            yaw_deg = math.degrees(math.atan2(dy, 0.65)) * yaw_scale
            T_i = np.asarray(T0, float) + np.array([0.0, dy, 0.0])
            R_i = rot("z", yaw_deg) @ R0 if abs(yaw_deg) > 1e-3 else R0
            q_i = arm.ik(T_i, R_i, arm.q())
            if q_i is None and abs(yaw_deg) > 1e-3:
                q_i = arm.ik(T_i, R0, arm.q())
            if q_i is None:
                log.info("    left scan +%.0f cm: no IK solution, skipped", 100 * dy)
                continue
            label = "to scan left (%.0f cm)" % (100 * dy)
            if step is not None:
                step("find", 0.16, "Scanning left for the drink")
            try:
                scan_travel(arm, q_i, label)
            except PlanError as e:
                log.info("    left scan +%.0f cm refused by planner (%s): skipped", 100 * dy, e)
                continue
            caps.append((dy, _capture_view(robot, arm, out, name="can_scan_%d" % i)))
        prompts = [str(p) for p in c.prompts]
        thresh = float(c.score_threshold)
        if len(caps) >= 2:
            per_view_dets = _detect_joined_vertical(robot, [cap["rgb"] for _, cap in caps], prompts, thresh)
        else:
            per_view_dets = [robot.detect("camera", prompts, thresh)]
        if per_view_dets is None:
            # Joined call failed; at least run SAM3 on the current (last) live view
            per_view_dets = [[] for _ in caps[:-1]] + [robot.detect("camera", prompts, thresh)]
        for (dy, cap), dets_i in zip(caps, per_view_dets):
            items, why = _fit_view_dets(dets_i, arm, cap["Dm"], cap["q"], out,
                                        near_xy=near_xy, near_m=near_m, name=cap["name"])
            all_items.extend(items)
            views.append((dy, cap["rgb"], items))
            if why:
                whys.append(why)
        return all_items, views, (whys[0] if whys else "SAM3 found no can across scan views")

    items, rgb, why = _measure_view(robot, arm, out, near_xy=near_xy, near_m=near_m, name="can_scan_0")
    all_items.extend(items)
    views.append((0.0, rgb, items))
    if why:
        whys.append(why)

    for i in range(1, steps + 1):
        dy = left_m * i / steps
        yaw_deg = math.degrees(math.atan2(dy, 0.65)) * yaw_scale
        T_i = np.asarray(T0, float) + np.array([0.0, dy, 0.0])
        R_i = rot("z", yaw_deg) @ R0 if abs(yaw_deg) > 1e-3 else R0
        q_i = arm.ik(T_i, R_i, arm.q())
        if q_i is None and abs(yaw_deg) > 1e-3:
            q_i = arm.ik(T_i, R0, arm.q())
        if q_i is None:
            log.info("    left scan +%.0f cm: no IK solution, skipped", 100 * dy)
            continue
        label = "to scan left (%.0f cm)" % (100 * dy)
        if step is not None:
            step("find", 0.16, "Scanning left for the drink")
        try:
            scan_travel(arm, q_i, label)
        except PlanError as e:
            log.info("    left scan +%.0f cm refused by planner (%s): skipped", 100 * dy, e)
            continue
        items, rgb, why = _measure_view(robot, arm, out, near_xy=near_xy, near_m=near_m, name="can_scan_%d" % i)
        all_items.extend(items)
        views.append((dy, rgb, items))
        if why:
            whys.append(why)
    return all_items, views, (whys[0] if whys else "SAM3 found no can across scan views")


def find(robot, arm, out: Path | None = None, near_xy=None, near_m: float | None = None,
         scan_travel=None, step=None) -> Handle:
    """The can's grip frame (a Handle: module docstring) from the wrist camera where the arm is (or across a
    configurable horizontal-left sweep when scan_travel is given and drinking.can.scan.left_m > 0 & steps > 0).
    Selects the candidate nearest near_xy when tapped, else the closest reachable can to the robot base."""
    sc = C().get("scan", None) or {}
    do_sweep = scan_travel is not None and int(sc.get("steps", 0) or 0) > 0 and float(sc.get("left_m", 0.0) or 0.0) > 0.0
    if not do_sweep:
        got, why = measure(robot, arm, out, near_xy=near_xy, near_m=near_m)
        if got is None:
            raise raised_by("camera", RuntimeError)(why)
        mh = (got.get("measured") or {}).get("height_m")
        gh = grip_height(mh) if mh else grip_height()
        turn, how = choose_turn(arm, got["xy"], got["tz"], gh)
        return _build_handle(arm, got, turn, how, gh)

    all_items, views, fallback_why = _scan_left_stops(robot, arm, out, near_xy, near_m, scan_travel, step)
    prefer_closest = bool(sc.get("prefer_closest", True))
    merged = merge_candidates(all_items, float(C().radius_m), near_xy=near_xy, prefer_closest=prefer_closest)
    if not merged:
        _save_scan_merged(out, views, None)
        raise raised_by("camera", RuntimeError)(fallback_why)

    # Pick the highest-priority merged candidate (nearest tap, else closest to robot base) with a reachable way in
    chosen, chosen_turn, chosen_how, chosen_gh = None, None, None, None
    first_fallback = None
    for cand in merged:
        mh = (cand.get("measured") or {}).get("height_m")
        gh = grip_height(mh) if mh else grip_height()
        t, ok, how = reach(arm, cand["xy"], cand["tz"], gh=gh)
        if first_fallback is None:
            first_fallback = (cand, turns_for(cand["xy"])[0], how + ": the first", gh)
        if ok:
            chosen, chosen_turn, chosen_how, chosen_gh = cand, t, how, gh
            break
    if chosen is None:
        chosen, chosen_turn, chosen_how, chosen_gh = first_fallback

    _save_scan_merged(out, views, chosen["xy"])
    record.save_json(out, "can_scan_merged.json", dict(
        views=len(views),
        candidates=[dict(xy=it["xy"], base_dist_m=round(float(np.hypot(*it["xy"])), 4), score=it["score"],
                         spread_m=(it.get("depth") or {}).get("spread_m")) for it in merged],
        chosen=dict(xy=chosen["xy"], base_dist_m=round(float(np.hypot(*chosen["xy"])), 4)),
    ))
    log.info("  horizontal scan (%d views -> %d unique can(s)): picked %s at (%.3f, %.3f) (%.2f m from arm base)",
             len(views), len(merged), "nearest tapped" if near_xy is not None else "closest to base",
             *chosen["xy"], float(np.hypot(*chosen["xy"])))
    record.event("can_scan_merged", views=len(views), unique=len(merged),
                 chosen_xy=chosen["xy"], base_dist_m=round(float(np.hypot(*chosen["xy"])), 4))
    return _build_handle(arm, chosen, chosen_turn, chosen_how, chosen_gh)


def centre(robot, arm, h: Handle, s: dict, out: Path | None = None, step=None) -> Handle:
    """can.centre_check, the arm at pre: the can measured once more from right in front of it -- placed from its
    outline at the grip's height, the surest look there is -- and the grip moved there. The thing nearest where the
    find placed it; more than max_m from there (another thing, or it moved): up out of the way, refused. Not seen
    (required: refused): the find's place kept. An event can_centre with the fit's numbers. -> the grip (h itself
    where it did not move)."""
    K = C().centre_check
    g = G()

    def up_and_refuse(words: str):
        T, R = arm.tool()
        arm.straight(np.asarray(T) + np.array([0.0, 0.0, float(g.rise_m)]), R, float(g.lift_mps),
                     "up from the can", inside=("cup",), links=True)
        raise raised_by("camera", MoveError)("the can not lined up from in front of it: %s -- not gone in; the arm moved "
                                             "up out of the way" % words)

    got, why = measure(robot, arm, out, near_xy=h.p[:2], name="can_pre")
    if got is None:
        record.event("can_centre", seen=False, why=why)
        if bool(K.get("required", False)):
            up_and_refuse("not seen from there (%s)" % why)
        log.info("    the can not seen from in front of it (%s): the find's place kept", why)
        return h
    n = float(np.linalg.norm(np.asarray(got["xy"], float) - h.p[:2]))
    record.event("can_centre", seen=True, off_m=n, xy=got["xy"], how=got["how"], **got["depth"])
    log.info("    the can from in front of it at (%.3f %.3f), %.1f mm from the find's place; %s", *got["xy"], 1000 * n,
             got["how"])
    if n > float(K.max_m):
        up_and_refuse("%.0f mm from where it was found (at most %.0f)" % (1000 * n, 1000 * float(K.max_m)))
    if n < 0.0005:
        return h
    nxt = Handle(np.array([got["xy"][0], got["xy"][1], h.p[2]]), h.R, h.points, h.score, h.size_m)
    if hasattr(h, "_view"):
        nxt._view = h._view
    if hasattr(h, "measured"):
        nxt.measured = h.measured
    try:
        arm.straight(*grasp_poses(nxt)["pre"], float(g.approach_mps), "across in front of the can", inside=("cup",),
                     links=True)
    except MoveError as e:                                   # (refused before moving: up from here, not gone in)
        up_and_refuse("the move across in front of it refused (%s)" % e)
    s["found_handle"] = s.get("found_handle") or h.to_json()
    return nxt


# ------------------------------------------------------------------ the squeeze
def squeeze(robot, arm, h: Handle, grip) -> tuple[float | None, bool]:
    """The fingers closed on the can to can.grip.squeeze_to under can.grip.force; where they stop is the hold -- no
    verdict on it here (the gap model and the close's trace judged a can held at 0.297 a miss, Snorlax 2026-12-10).
    The hold's own checks (actions.check_held: the fingers moved off where they stopped) watch it from the lift on.
    -> (where they stopped, at squeeze_to)."""
    g = C().grip
    tgt = target()
    at = grip(tgt, float(g.speed), float(g.force))
    HS, now = G().get("hold_settle", None), getattr(grip, "position", None)
    if at is not None and now is not None and HS is not None and float(HS.window_s) > 0:
        from rammp_feeding.fork import settled_fingers
        settled, _ = settled_fingers(now, float(HS.window_s), float(HS.band), float(HS.timeout_s))
        at = at if settled is None else settled
    at_limit = at is not None and at >= tgt - float(g.limit_band)
    record.event("can_squeeze", ok=True, verdict="held", at=at, target=round(tgt, 4), force=float(g.force),
                 gap_mm=None if at is None else round(1000 * gap_at(at), 1))
    log.info("    held: the fingers %s (squeeze_to %.2f, force %.2f)", "not served" if at is None else
             "stopped at %.3f" % at, tgt, float(g.force))
    return at, at_limit
