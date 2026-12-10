"""tests/cup_robot.py's fake robot with a soda can on the table instead of the cup (drinking.vessel can): an upright
cylinder (its side and its lid) the depth reads and SAM3's can mask covers, and a fake 2F-85 that closes on it --
stopped by the can (a full one), pushed through to the target (an empty one that yields), or closing on nothing -- with
/gripper_state's position and current sampled through the close (grip.state) as the arm node serves them."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from rammp_drinking.config import cfg  # noqa: I001  (first: rammp_feeding loads with drinking's defaults)
from cup_robot import TABLE_Z, CupRobot, CupScene
from fake_robot import INTR
from rammp_feeding.ros import Detection


@dataclass
class CanScene(CupScene):
    can_xy: tuple = (0.80, -0.05)
    can_r: float = float(cfg.drinking.can.radius_m)
    can_h: float = float(cfg.drinking.can.height_m)
    can_here: bool = True               # False: the can taken away (SAM3 sees none, the fingers close on air)
    handle_p: tuple = (5.0, 5.0, TABLE_Z + 0.05)   # (the cup's handle plate: far out of view)
    posts: bool = False


class CanRobot(CupRobot):
    def _can_hit(self):
        """(the pixels whose ray meets the can -- its side or its lid --, the depth there along the ray)."""
        sc = self.sc
        o, d = self._rays()
        c = np.asarray(sc.can_xy, float)
        if not sc.can_here:
            return np.zeros(d.shape[:2], bool), np.zeros(d.shape[:2])
        ox, oy = o[0] - c[0], o[1] - c[1]
        a = d[..., 0] ** 2 + d[..., 1] ** 2
        b = 2 * (ox * d[..., 0] + oy * d[..., 1])
        cc = ox * ox + oy * oy - sc.can_r ** 2
        disc = b * b - 4 * a * cc
        with np.errstate(invalid="ignore", divide="ignore"):
            t_side = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
        z = o[2] + t_side * d[..., 2]
        side = (disc >= 0) & (t_side > 0) & (z >= sc.table_z) & (z <= sc.table_z + sc.can_h)
        top_z = sc.table_z + sc.can_h
        with np.errstate(invalid="ignore", divide="ignore"):
            t_top = (top_z - o[2]) / d[..., 2]
        p = o + t_top[..., None] * d
        top = (np.hypot(p[..., 0] - c[0], p[..., 1] - c[1]) <= sc.can_r) & (t_top > 0)
        t = np.where(side & top, np.minimum(t_side, t_top), np.where(side, t_side, t_top))
        return side | top, t

    def check(self) -> None:
        """How far the can's mouth point (vessel.M().tip_in_tool_m: the centre of its top) is from the user's mouth."""
        from rammp_drinking import vessel
        T, R = self.kin.fk(self.joints())
        tip = T + R @ np.asarray(vessel.M().tip_in_tool_m, float)
        self.mouth_dist.append(float(np.linalg.norm(tip - np.asarray(self.sc.mouth, float))))

    def render_depth(self) -> np.ndarray:
        z = super().render_depth().astype(float)
        hit, t = self._can_hit()
        return np.where(hit, 1000 * t, z).astype(np.uint16)

    def detect(self, role, prompts, threshold):
        if not any(p in cfg.drinking.can.prompts for p in prompts):
            return super().detect(role, prompts, threshold)
        hit, _ = self._can_hit()
        if not hit.any():
            return []
        v, u = np.nonzero(hit)
        return [Detection(str(cfg.drinking.can.prompts[0]), 0.9, [float(u.min()), float(v.min()), float(u.max()),
                                                                  float(v.max())], hit)]


class FakeGripper:
    """The 2F-85 closing on the can: free at free_dp per tick (0.01 s) until the pads touch (touch_at), then slow_dp per
    tick (the can's side taking the squeeze) until stop_at (a full can stops them) -- or, with stop_at None, on to the
    commanded position (an empty can that yields, or nothing between the pads: can False, free all the way). Its
    commands kept (grips); state() the /gripper_state now (position, current)."""

    def __init__(self, touch_at: float = 0.165, stop_at: float | None = 0.18, can: bool = True, trace: bool = True,
                 free_dp: float = 0.006, slow_dp: float = 0.0008):
        self.pos, self.cur = 0.9, 0.0
        self.touch_at, self.stop_at, self.can, self.trace = touch_at, stop_at, can, trace
        self.free_dp, self.slow_dp = free_dp, slow_dp
        self.grips: list[tuple[float, float | None, float | None]] = []
        self.on_can = False                             # (the fingers closed on the can: held)
        self.position = lambda: self.pos
        if trace:
            self.state = self._state

    def _state(self):
        from types import SimpleNamespace
        return SimpleNamespace(position=self.pos, current=self.cur, effort=self.cur, present=True)

    def __call__(self, position, speed=None, force=None):
        self.grips.append((float(position), speed, force))
        p = float(position)
        if p <= self.pos:                                # opening: straight there
            self.pos, self.cur, self.on_can = p, 0.0, False
            return self.pos
        while self.pos < p - 1e-9:
            contact = self.can and self.pos >= self.touch_at
            if contact and self.stop_at is not None and self.pos >= self.stop_at:
                break
            step = self.slow_dp if contact else self.free_dp
            self.pos = min(p, self.pos + step)
            self.cur = 0.30 if contact else 0.05
            time.sleep(0.01)
        self.on_can = self.can and self.pos >= self.touch_at and p < 0.5
        self.cur = 0.05
        return self.pos


__all__ = ["CanScene", "CanRobot", "FakeGripper", "INTR"]
