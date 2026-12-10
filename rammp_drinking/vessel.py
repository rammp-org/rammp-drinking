"""Which vessel the drinking task handles (drinking.vessel: can | mug), and its settings as the rest of the module reads
them.

  mug   the cup with a handle: the closed fingers go into the handle's loop and OPEN to hold it (handle.py, the grasp in
        actions.py) -- M() is drinking.mug, G() drinking.grasp, exactly as before
  can   a soda can standing on the table: the open fingers come level round its side and CLOSE on it (can.py). Its grip
        is kept as a Handle-shaped frame -- the can's axis at the grip height (grip_frac of its height above the table),
        x up, y right to left, z level out toward the gripper -- so the grasp's poses (handle.grasp_poses), the carried
        model (mug.Mug: a cylinder), the planner's world, the lift's check, the carry, the held check and the put-down's
        set-down are the mug's own code on the can's numbers:
          M()  drinking.mug's keys from drinking.can: radius, height (up to the mouth point where a straw rises above
               the lid), the grip's height above the bottom as handle_centre_above_bottom_m, 0 from the axis as
               handle_to_axis_m, the mouth point (mouth_above_top_m, mouth_off_axis_m) as tip_in_tool_m
          G()  drinking.grasp with drinking.can.grasp over it (the site's mug offsets in local.yaml never reach the can):
               pre_m / inside_*_m / lifted_m from inside_m, pre_out_m and lift_m
"""

from __future__ import annotations

import contextlib
import contextvars
import copy

import numpy as np

from rammp_drinking.config import D, cfg
from rammp_feeding.config import Cfg

VESSELS = ("can", "mug")
_ACTIVE: contextvars.ContextVar[str | None] = contextvars.ContextVar("rammp_drinking_vessel", default=None)


@contextlib.contextmanager
def using(v: str | None):
    """Temporarily select the active vessel ('can' or 'mug') for the current action without mutating global config."""
    if v is None:
        yield
        return
    val = str(v).strip().lower()
    if val not in VESSELS:
        raise ValueError("vessel is %r: one of %s" % (val, ", ".join(VESSELS)))
    tok = _ACTIVE.set(val)
    try:
        yield
    finally:
        _ACTIVE.reset(tok)


def kind() -> str:
    v = _ACTIVE.get()
    if v is None:
        v = str(cfg.get("drinking.vessel", "mug") or "mug").strip().lower()
    if v not in VESSELS:
        raise ValueError("drinking.vessel is %r: one of %s" % (v, ", ".join(VESSELS)))
    return v


def is_can() -> bool:
    return kind() == "can"


def word() -> str:
    """What the user hears it called."""
    return "can" if is_can() else "cup"


def C():
    """drinking.can."""
    return cfg.drinking.can


def grip_height() -> float:
    """The can's grip above its bottom (the table): grip_frac x its height -- just under the shoulder's taper."""
    c = C()
    return float(c.grip_frac) * float(c.height_m)


def G():
    """The grasp's settings: drinking.grasp (mug), or it with drinking.can.grasp over it (can)."""
    if not is_can():
        return D().grasp
    g = copy.deepcopy(dict(D().grasp))
    cg = dict(C().grasp)
    inside = [float(v) for v in cg.pop("inside_m")]
    pre_out, lift = float(cg.pop("pre_out_m")), float(cg.pop("lift_m"))
    for k, v in cg.items():                              # (a section -- arm_shape -- merged key by key)
        g[k] = dict(copy.deepcopy(dict(g.get(k) or {})), **copy.deepcopy(dict(v))) if isinstance(v, dict) else \
            copy.deepcopy(v)
    g["inside_bottom_m"] = list(inside)
    g["inside_top_m"] = list(inside)
    g["pre_m"] = [inside[0], inside[1], inside[2] + pre_out]
    g["lifted_m"] = [inside[0] + lift, inside[1], inside[2]]
    if "align_check" not in cg:
        g["align_check"] = dict(copy.deepcopy(dict(g.get("align_check") or {})), use=False)
    return Cfg(g)


def mouth_in_grip() -> np.ndarray:
    """The can's mouth point (what goes to the mouth) in its grip frame: the centre of its top, mouth_above_top_m higher
    (a straw's tip above the lid), mouth_off_axis_m [across, out toward the gripper] off the axis."""
    c = C()
    off = [float(v) for v in (c.get("mouth_off_axis_m", None) or [0.0, 0.0])]
    up = float(c.height_m) + float(c.get("mouth_above_top_m", 0.0) or 0.0) - grip_height()
    return np.array([up, off[0], off[1]])


def M():
    """The vessel's body as drinking.mug's keys: drinking.mug itself, or the can's (module docstring)."""
    if not is_can():
        return D().mug
    from rammp_drinking.handle import handle_in_tool, nominal
    c = C()
    X = handle_in_tool(nominal())
    tip = X[:3, :3] @ mouth_in_grip() + X[:3, 3]
    top = float(c.height_m) + max(0.0, float(c.get("mouth_above_top_m", 0.0) or 0.0))
    return Cfg(dict(radius_m=float(c.radius_m), height_m=top, handle_centre_above_bottom_m=grip_height(),
                    handle_to_axis_m=0.0, tip_in_tool_m=[float(v) for v in tip], weight_n=c.get("weight_n", None),
                    max_tilt_deg=float(c.get("max_tilt_deg", 15.0)), padding_m=float(c.get("padding_m", 0.01)),
                    straw_radius_m=None))


def face_m() -> float:
    """How far the near face is in front of the grip frame's origin, along its z: 0 for a handle (its face), the
    radius for a can (its origin on the axis)."""
    return float(C().radius_m) if is_can() else 0.0


def find(robot, arm, out=None, **kw):
    """The vessel's grip frame from the wrist camera where the arm is: the handle (handle.find) or the can (can.find)."""
    if is_can():
        from rammp_drinking import can
        return can.find(robot, arm, out)
    from rammp_drinking.handle import find as find_handle
    return find_handle(robot, arm, out, **kw)


def body_prompts() -> list[str]:
    """SAM3's words for the vessel's body (gaze's re-centring on more looks round the tracked object)."""
    if is_can():
        return [str(p) for p in C().prompts]
    return None


def release_position() -> float:
    """Where the fingers go to let go of it: closed (out of the handle's loop, gripper_closed) or open (off the can's
    side, can.grip.open)."""
    return float(C().grip.open) if is_can() else float(D().grasp.gripper_closed)
