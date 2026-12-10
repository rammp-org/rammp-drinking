"""What the gripper holds, as rammp_feeding's arm checks it (arm.Held), and the planner's world for drinking.

  Gripper  nothing held: its tip the tool frame (between the fingers); its planned paths keep the fingers
           min_tcp_above_table_m above the table; any tilt
  Mug      the cup, held as picked up: its tip drinking.mug.tip_in_tool_m (what goes to the mouth); its axis kept within
           max_tilt_deg of vertical; its shape spheres along its axis (where the handle puts it in the gripper), kept out
           of the table and the user on every planned path
  world    RAMMP-CuRobo's world (arm.base_frame): the pedestal, the table (once the cup's handle has placed it: its top at
           the cup's bottom), raised for the planner by what hangs below the tool (the planner knows the arm, not what
           it holds), the cup where it stands when it is not held, and the user round their measured mouth
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import yaml

from rammp_drinking import vessel
from rammp_drinking.config import D, cfg
from rammp_drinking.handle import Handle, handle_in_tool, nominal
from rammp_feeding.arm import Held
from rammp_feeding.geometry import rpy_matrix

log = logging.getLogger("rammp")


def cup_table() -> tuple[float | None, dict]:
    """The cup's table: (its top z or None, its extent {x: [near, far], y: [right, left]}) -- drinking.table where set
    (the cup on its own table), else the site's one table (workspace, shared with rammp_feeding)."""
    T, W = D().table, cfg.workspace
    if T.get("height_m", None) is None:
        return W.get("table_height_m", None), W.table_extent_m
    if T.get("extent_m", None) is None:
        raise ValueError("drinking.table.height_m is set without drinking.table.extent_m (local.yaml)")
    return float(T.height_m), T.extent_m


def tables(top: float | None) -> list[tuple[float, dict]]:
    """Every table the arm keeps clear of, (top z, extent): the cup's at `top` (None: not known yet) and, when the cup
    has a table of its own, the site's too."""
    out = [] if top is None else [(float(top), cup_table()[1])]
    W = cfg.workspace
    if D().table.get("height_m", None) is not None and W.get("table_height_m", None) is not None:
        out.append((float(W.table_height_m), W.table_extent_m))
    return out


def _table_boxes(top: float | None, raise_m: float, every: bool = True, clear_base: bool = False) -> list[dict]:
    """The tables (tables(top); every=False: the cup's only) as boxes, their tops raised by raise_m."""
    min_x = float(cfg.motion.free_space.table_clear_of_base_m) if clear_base else -math.inf
    out = []
    for i, (z, ext) in enumerate(tables(top)[:None if every else 1]):
        tx = [max(float(ext.x[0]), min_x), float(ext.x[1])]
        ty = [float(v) for v in ext.y]
        out.append(dict(name="table" if i == 0 else "table_%d" % (i + 1), position=[sum(tx) / 2, sum(ty) / 2,
                        z + raise_m - 0.025], dims=[tx[1] - tx[0], ty[1] - ty[0], 0.05]))
    return out


def table_z(h: Handle) -> float:
    """The support surface directly under the cup, measured from its detected handle."""
    th = cup_table()[0]
    return float(h.p[2]) - float(vessel.M().handle_centre_above_bottom_m) if th is None else float(th)


def cup_axis(h: Handle) -> tuple[np.ndarray, np.ndarray]:
    """(the cup's bottom centre, its up axis) in the handle's frame's parent, from its handle."""
    M = vessel.M()
    v = M.handle_to_axis_m                                      # behind its face (a number), or [x, y, z] in its frame
    a = h.p + h.R @ np.asarray(v, float) if isinstance(v, (list, tuple)) else h.p - h.R[:, 2] * float(v)
    up = h.R[:, 0]
    return a - up * float(M.handle_centre_above_bottom_m), up


def _boxes(obstacles: list[dict]):
    return (np.array([o["position"] for o in obstacles]).reshape(-1, 3),
            np.array([rpy_matrix(*np.radians(o.get("rpy_deg", [0.0, 0.0, 0.0]))) for o in obstacles]).reshape(-1, 3, 3),
            np.array([np.asarray(o["dims"]) / 2 for o in obstacles]).reshape(-1, 3), [o["name"] for o in obstacles])


def user_boxes() -> list[dict]:
    """rammp_feeding's user boxes round the measured mouth (scene.measured_mouth), turned along the way it was approached
    (its axis, where one was given; else rammp_feeding's default, -x); none before a mouth is known."""
    from rammp_feeding import scene
    m = scene.user_mouth()
    return [] if m is None else scene.user_obstacles(m, scene._MOUTH.get("axis"))


def _arm_spheres_at(kin, q, world_pad: float = 0.0) -> list[tuple[np.ndarray, float]]:
    """Arm link collision spheres (cfg.planner.arm_spheres, excluding the fork's `tool` block) at joints q in
    arm_mount frame, optionally expanded by world_pad."""
    if kin is None or q is None:
        return []
    pad = float(world_pad)
    poses = kin.link_poses(q)
    names = list(poses)
    out: list[tuple[np.ndarray, float]] = []
    for key, sp in dict(cfg.get("planner.arm_spheres", {}) or {}).items():
        if not sp or key == "tool":
            continue
        name = next((n for n in names if n == key or n.endswith("_" + key)), None)
        if name is None:
            continue
        arr = np.asarray(sp, float).reshape(-1, 4)
        R, t = poses[name][:3, :3], poses[name][:3, 3]
        centres = arr[:, :3] @ R.T + t
        for c, r in zip(centres, arr[:, 3]):
            out.append((c, float(r) + pad))
    return out


def holder_box(h, box, table_z: float | None, pad: float) -> dict:
    """The fork's holder with the Fjork in it, as one box about its opening h (fork.Hole): along_m each way along the
    opening's long side, across_m each way across it, from the table up to height_m over it -- the holder's body
    (95 x 60 mm, 130 mm high) and the fork's thin handle rising to 190 mm at one end of it, both inside -- grown by pad
    all round."""
    a = np.array([float(h.long_axis[0]), float(h.long_axis[1]), 0.0])
    a /= np.linalg.norm(a)
    c = np.asarray(h.centre, float)
    bottom = float(table_z) if table_z is not None else c[2] - float(box.get("rim_above_table_m", 0.12))
    top = bottom + float(box["height_m"]) + pad
    return dict(name="fork_stand", position=[float(c[0]), float(c[1]), float((top + bottom) / 2)],
                dims=[2 * (float(box["along_m"]) + pad), 2 * (float(box["across_m"]) + pad), float(top - bottom)],
                rpy_deg=[0.0, 0.0, float(np.degrees(np.arctan2(a[1], a[0])))])


def stand_obstacles() -> list[dict]:
    """rammp_feeding's fork stand where its utensil_state.json places it (the last fork pick or put-back's; none there:
    drinking.stand.default_centre_m, where it usually stands, if set), as boxes: the holder (holder_box, from
    drinking.stand.outline_m; null: rammp_feeding's stand_outline and, where fork_above_rim_m is over 0 and the fork
    is not in the gripper, a column over the opening for a fork standing upright in it) -- padded by
    drinking.stand.padding_m. Where drinking.stand.use (or, picking the can,
    drinking.can.stand.in_world)."""
    S = D().get("stand", None) or {}
    can = vessel.is_can() and bool((vessel.C().get("stand", None) or {}).get("in_world", True))
    if not (bool(S.get("use", True)) or can):              # (the can's ways in pass near it: always in, for the can)
        return []
    from rammp_feeding import fork, scene
    try:
        s = fork.state()
        known = s.get("hole") or s.get("stand")
        h = fork.Hole.from_json(known) if known else None
    except (OSError, ValueError, KeyError, TypeError):
        s, h = {}, None
    outline = S.get("outline_m", None)
    d = S.get("default_centre_m", None)
    if h is None and d is not None:                          # (no feeding run has placed it: where it usually stands)
        tz = cup_table()[0]
        up = float((outline or {}).get("rim_above_table_m", 0.12))
        a = [float(v) for v in (S.get("default_long_axis", None) or [0.0, 1.0])]
        h = fork.Hole(np.array([float(d[0]), float(d[1]), (float(tz) if tz is not None else 0.0) + up]),
                      np.array([a[0], a[1], 0.0]), (0.03, 0.056))
    if h is None:
        return []
    pad = float(S.get("padding_m", 0.01))
    if outline is not None:
        out = [holder_box(h, outline, cup_table()[0], pad)]
    else:
        box = scene.stand_outline(h)
        box["dims"] = [float(box["dims"][0]) + 2 * pad, float(box["dims"][1]) + 2 * pad, float(box["dims"][2]) + pad]
        box["position"] = [float(box["position"][0]), float(box["position"][1]), float(box["position"][2]) + pad / 2]
        out = [box]
    up = float(S.get("fork_above_rim_m", 0.0) or 0.0)
    if outline is None and up > 0 and not bool(s.get("holding")):  # (outline_m's box holds the Fjork's handle: no column)
        r = float(S.get("fork_radius_m", 0.03)) + pad
        c = np.asarray(h.centre, float)
        out.append(dict(name="fork_standing", position=[float(c[0]), float(c[1]), float(c[2]) + up / 2],
                        dims=[2 * r, 2 * r, up], rpy_deg=[0.0, 0.0, 0.0]))
    return out


def world(table: float | None, cup: Handle | None, raise_m: float) -> dict:
    """The planner's world: the cup's table (raised by raise_m), the cup standing at its handle `cup` (None when held
    or unseen), the user once their mouth is measured, and the fork's stand."""
    obs = [dict(name="pedestal", position=[0.0, 0.0, -0.05], dims=[0.14, 0.14, 0.04])]
    obs += _table_boxes(table, raise_m, every=False, clear_base=True)
    if cup is not None:
        M = vessel.M()
        b, up = cup_axis(cup)
        r, h = float(M.radius_m), float(M.height_m)
        obs.append(dict(name="cup", position=[float(v) for v in b + up * h / 2], dims=[2 * r, 2 * r, h]))
    obs += user_boxes()
    obs += stand_obstacles()
    for o in obs:
        o["position"], o["dims"] = [float(v) for v in o["position"]], [float(v) for v in o["dims"]]
        o["rpy_deg"] = [float(v) for v in o.get("rpy_deg", [0.0, 0.0, 0.0])]
    w = dict(base_frame=str(cfg.arm.base_frame), obstacles=obs, objects=[], targets=[])
    layers = [str(v) for v in (cfg.get("planner.base_layers", None) or [])]
    if layers:
        w["layers"] = layers
    return w


def push(robot, w: dict) -> None:
    """Our world into the shared planner (rammp_feeding's planner.world_via; the planner's own back when the command
    ends: rammp_feeding.scene.restore_world). file: a YAML file both containers see, then set_world. update_scene: its
    boxes over the planner's UpdateScene (rammp_feeding.scene.planner_boxes, named planner.update_scene.prefix,
    drinking_, but the pedestal), the whole pool each push, beside the planner's boot world (its floor: what
    base_layers lists again in the file); world_pushed set before the call, so a refused one is still reset."""
    from rammp_feeding.scene import planner_boxes, world_via
    if world_via() == "update_scene":
        robot.world_pushed = True
        robot.set_obstacles(planner_boxes(w["obstacles"]))
        return
    p = Path(str(cfg.planner.world_file)).expanduser()
    text = yaml.safe_dump(w)
    if not p.exists() or p.read_text() != text:                # (written only when it changes)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    robot.set_world(str(cfg.planner.world_file_in_planner or p))
    robot.world_pushed = True


def straw_spheres(b: np.ndarray, up: np.ndarray, tip: np.ndarray, r: float, pad: float) -> list[list[float]]:
    """The straw's part outside the cup's cylinder, as spheres (tool frame): from the cup's axis at the tip's height
    (the straw rises inside the cylinder: height_m covers it) out to the tip (drinking.mug.tip_in_tool_m), every
    straw_radius_m or less, each straw_radius_m + pad. None where the tip is inside the cylinder, or
    drinking.mug.straw_radius_m is null. (2026-12-07: the site's tip is 0.123 m from the cup's axis, a bent straw
    toward the user, 0.07 m outside the cylinder the planner and our checks saw.)"""
    sr = vessel.M().get("straw_radius_m", None)
    if sr is None:
        return []
    sr = float(sr)
    foot = b + up * float((tip - b) @ up)
    out = tip - foot
    L = float(np.linalg.norm(out))
    if L <= r:
        return []
    n = max(1, int(math.ceil((L - r) / max(sr, 1e-3))))
    return [[*(foot + out * (r + k * (L - r) / n) / L), sr + pad] for k in range(n + 1)]


class Gripper(Held):
    """The gripper with nothing in it."""
    name = "the gripper"
    tip_in_tool = np.zeros(3)
    max_tilt_deg = 180.0

    def __init__(self, table: float | None = None, cup: Handle | None = None, camera: bool = True):
        self.table = cup_table()[0] if table is None else table     # the table's top (None: not known yet) ...
        self.cup = cup                                          # ... and the cup standing there (None: unseen)
        self.camera = camera                                    # (False: an arm built without the wrist camera's model)

    def floor(self, x: float, y: float) -> float:
        tops = [z for z, e in tables(self.table) if e.x[0] <= x <= e.x[1] and e.y[0] <= y <= e.y[1]]
        return max(tops) + float(D().min_tcp_above_table_m) if tops else -math.inf

    def push_world(self, robot) -> None:
        push(robot, world(self.table, self.cup, float(D().min_tcp_above_table_m)))

    def exempt(self, inside) -> tuple[list[tuple[float, float, float]], tuple[str, ...]]:
        """Contact-zone exemptions for Arm.check_world: 'cup' around the handle/cup, 'user' around the mouth."""
        cols = []
        if "cup" in inside and self.cup is not None:
            M = vessel.M()
            b, _ = cup_axis(self.cup)
            pre = float(np.linalg.norm(vessel.G().pre_m))
            cols.append((float(b[0]), float(b[1]), float(M.radius_m) + pre + 0.05))
            cols.append((float(self.cup.p[0]), float(self.cup.p[1]), pre + 0.05))
        skip = tuple({"cup": "cup", "user": "user_"}[k] for k in inside if k in ("cup", "user"))
        return cols, skip


class Mug(Held):
    """The cup in the gripper, picked up by its handle h (None: as the grasp holds an upright cup)."""
    name = "the drink"

    def __init__(self, h: Handle | None, table: float | None, kin=None):
        M = vessel.M()
        self.table = table
        self.h, self.kin = h, kin
        self.tip_in_tool = np.asarray(M.tip_in_tool_m, float)
        X = handle_in_tool(nominal() if h is None else h)        # tool <- handle at the grasp
        b, up = cup_axis(Handle(X[:3, 3], X[:3, :3]))            # the cup's bottom and axis, tool frame
        self.tilt_axis_in_tool, self.tilt_ref = up, np.array([0.0, 0.0, 1.0])
        self.max_tilt_deg = float(M.max_tilt_deg)
        r, ht, pad = float(M.radius_m), float(M.height_m), float(M.padding_m)
        n = max(2, int(math.ceil(ht / max(r, 1e-3))))
        self._spheres = [[*(b + up * (r + k * max(ht - 2 * r, 0.0) / (n - 1))), r + pad] for k in range(n)]
        self._spheres += straw_spheres(b, up, self.tip_in_tool, r, pad)

    def spheres(self, arm, carrying: bool) -> list[list[float]]:
        return [[float(v) for v in s] for s in self._spheres]

    def boxes(self):
        return _boxes(_table_boxes(self.table, 0.0) + user_boxes() + stand_obstacles())

    def push_world(self, robot, goal=None) -> None:
        push(robot, world(self.table, None, self.hang_m()))

    def exempt(self, inside) -> tuple[list[tuple[float, float, float]], tuple[str, ...]]:
        """Contact-zone exemptions for Arm.check_world: 'table' during lift/set-down, 'user' during presentation."""
        skip = tuple({"table": "table", "user": "user_"}[k] for k in inside if k in ("table", "user"))
        return [], skip

    def hang_m(self) -> float:
        """How far the cup (padded) hangs below the tool frame's origin, upright: the planner's table rises by this."""
        up = self.tilt_axis_in_tool
        return float(max(0.0, -min(np.asarray(s[:3]) @ up - s[3] for s in self._spheres)))
