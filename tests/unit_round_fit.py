"""round_fit (a round vessel from its mask's outline and the depth of its front) on rendered views -- a can, a tapered
cup, a far and a near view, the depth read 25% too far -- and on the real wrist-camera frames of the Snorlax can picks
of 2026-12-08 (tests/data/can_20261208.npz: SAM3's 'can' mask and the median depth round it, the arm's joints at each
look): from the look at the tapped cup and from pre, in front of it, the can's axis agrees within 15 mm (the known-radius
fit to the front's points those picks ran with put them 36 mm apart and refused)."""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_FEEDING = Path("/module_ws/src/rammp_feeding")
FEEDING = Path(os.environ["FEEDING_SRC"]) if os.environ.get("FEEDING_SRC") else (
    _DEFAULT_FEEDING if _DEFAULT_FEEDING.exists() else ROOT.parent / "rammp-feeding")
sys.path[:0] = [str(ROOT), str(FEEDING)]

from rammp_drinking import round_fit as RF  # noqa: E402

K = types.SimpleNamespace(fx=398.443, fy=398.350, cx=337.992, cy=203.154, width=640, height=400)


def look_at(o, p):
    """base <- optical frame of a camera at o looking at p (image x to the right, y down)."""
    z = np.asarray(p, float) - np.asarray(o, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def render(o, Rc, axis_xy, table_z, r0, r1, height, depth_scale=1.0):
    """A vessel (a cone frustum: radius r0 at the table, r1 at its top) on a table, seen by the camera (o, Rc) ->
    (its mask, the view's base-frame points, H x W x 3, nan where nothing; depth_scale: every depth read that much
    too far, along its ray)."""
    o = np.asarray(o, float)
    u, v = np.meshgrid(np.arange(K.width, dtype=float), np.arange(K.height, dtype=float))
    d = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u)], -1) @ Rc.T
    k = (r1 - r0) / height
    px, py = o[0] - axis_xy[0], o[1] - axis_xy[1]
    pz = o[2] - table_z
    # (x^2 + y^2) = (r0 + k z)^2 along o + t d, z from the table
    a = d[..., 0] ** 2 + d[..., 1] ** 2 - (k * d[..., 2]) ** 2
    b = 2 * (px * d[..., 0] + py * d[..., 1] - (r0 + k * pz) * k * d[..., 2])
    c = px ** 2 + py ** 2 - (r0 + k * pz) ** 2
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        t_side = np.where(disc >= 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
    z_side = pz + t_side * d[..., 2]
    side = np.isfinite(t_side) & (t_side > 0) & (z_side >= 0) & (z_side <= height)
    with np.errstate(invalid="ignore", divide="ignore"):
        t_top = (height - pz) / d[..., 2]
        t_tab = (0.0 - pz) / d[..., 2]
    q = o + t_top[..., None] * d
    top = (t_top > 0) & (np.hypot(q[..., 0] - axis_xy[0], q[..., 1] - axis_xy[1]) <= r1)
    t_v = np.where(side, t_side, np.inf)
    t_v = np.where(top & (t_top < t_v), t_top, t_v)
    mask = np.isfinite(t_v)
    t = np.where(mask, t_v, np.where(t_tab > 0, t_tab, np.nan))
    G = o + (depth_scale * t)[..., None] * d
    return mask, G


class Rendered(unittest.TestCase):
    can = dict(axis_xy=(0.70, 0.05), table_z=0.155, r0=0.0325, r1=0.0325, height=0.130)

    def view(self, o, depth_scale=1.0, **kw):
        sc = dict(self.can, **kw)
        p = np.r_[sc["axis_xy"], sc["table_z"] + 0.5 * sc["height"]]
        Rc = look_at(o, p)
        m, G = render(o, Rc, depth_scale=depth_scale, **sc)
        return m, G, np.asarray(o, float), Rc, sc

    def test_can_from_the_high_look(self):
        m, G, o, Rc, sc = self.view([0.15, -0.02, 0.70])             # drink_scan's camera (Snorlax, 2026-12-10)
        f, how = RF.fit(m, G, o, Rc, K, 0.155)
        self.assertIsNotNone(f, how)
        self.assertLess(np.linalg.norm(f.xy - sc["axis_xy"]), 0.002, f.xy)
        self.assertAlmostEqual(f.diameter_at(0.065), 0.065, delta=0.002)
        self.assertAlmostEqual(f.height_m, 0.130, delta=0.004)
        self.assertLess(f.spread_m, 0.002)
        self.assertAlmostEqual(f.table_z, 0.155, delta=0.001)

    def test_near_and_depth_read_far_the_known_radius_places_it(self):
        """At pre (the camera ~0.24 m from it) the OAK-D Pro reads the can ~25% too far: from the outline's angle with
        the can's radius its place is right; from the depth (the radius measured) it is pushed away."""
        m, G, o, Rc, sc = self.view([0.48, 0.05, 0.30], depth_scale=1.25)
        f, how = RF.fit(m, G, o, Rc, K, 0.155, table_tol_m=0.2, radius_m=0.0325, radius_at_m=0.0715)
        self.assertIsNotNone(f, how)
        self.assertLess(np.linalg.norm(f.xy - sc["axis_xy"]), 0.003, f.xy)
        g, _ = RF.fit(m, G, o, Rc, K, 0.155, table_tol_m=0.2)
        self.assertGreater(np.linalg.norm(g.xy - sc["axis_xy"]), 0.03, g.xy)

    def test_tapered_cup_near_placed_from_its_width_at_the_grip(self):
        """A cup as wide as the can at the grip's height (72 mm) only, seen from pre with the depth 25% far: placed from
        the outline rows there; with the can's radius at every height it would be pulled off."""
        cup = dict(r0=0.028, r1=0.042, height=0.155)
        at = (0.0325 - 0.028) / (0.014 / 0.155)                       # where it is 65 mm across: ~50 mm up
        m, G, o, Rc, sc = self.view([0.48, 0.05, 0.27], depth_scale=1.25, **cup)
        f, how = RF.fit(m, G, o, Rc, K, 0.155, radius_m=0.0325, radius_at_m=at)
        self.assertIsNotNone(f, how)
        self.assertLess(np.linalg.norm(f.xy - sc["axis_xy"]), 0.004, f.xy)
        self.assertAlmostEqual(f.diameter_at(0.11), 2 * (0.028 + 0.014 * 0.11 / 0.155), delta=0.003)
        g, _ = RF.fit(m, G, o, Rc, K, 0.155, radius_m=0.0325)
        self.assertGreater(np.linalg.norm(g.xy - sc["axis_xy"]), 0.008, g.xy)

    def test_tapered_cup_gripped_where_the_fingers_take_it(self):
        cup = dict(r0=0.028, r1=0.042, height=0.155)                  # 56 mm at the foot, 84 mm at the lid
        m, G, o, Rc, sc = self.view([0.26, 0.12, 0.63], **cup)
        f, how = RF.fit(m, G, o, Rc, K, 0.155)
        self.assertIsNotNone(f, how)
        self.assertLess(np.linalg.norm(f.xy - sc["axis_xy"]), 0.003, f.xy)
        for h in (0.04, 0.08, 0.12):
            self.assertAlmostEqual(f.diameter_at(h), 2 * (0.028 + 0.014 * h / 0.155), delta=0.0025)
        got, how = RF.choose_grip(f, max_d=0.067, low_m=0.05, below_top_m=0.03, frac=0.6)
        self.assertIsNotNone(got, how)
        h, d = got
        self.assertLessEqual(d, 0.067)
        self.assertLess(h, 0.6 * 0.155)                               # lower than wanted: wider there
        self.assertGreaterEqual(h, 0.05)
        none, why = RF.choose_grip(f, max_d=0.050, low_m=0.05, below_top_m=0.03, frac=0.6)
        self.assertIsNone(none)
        self.assertIn("wider than the open fingers", why)

    def test_cut_by_the_image_edge_is_not_measured(self):
        m, G, o, Rc, sc = self.view([0.15, -0.02, 0.70])
        cols = np.nonzero(m.any(0))[0]
        m2 = np.roll(m, -int(cols.min()) - 5, axis=1)                 # (its left part outside the frame)
        m2[:, -10:] = False
        f, how = RF.fit(m2, G, o, Rc, K, 0.155)
        self.assertIsNone(f)
        self.assertIn("cut by the image's left edge", how)


class SnorlaxCan(unittest.TestCase):
    """The 2026-12-08 picks' frames, the arm's model (rammp_feeding's flatbot URDF, Snorlax's) and today's wrist mount."""

    MOUNT = ([0.00368, 0.07115, -0.09354], [-0.00781, 0.004136, 0.999808, 0.017494])

    @classmethod
    def setUpClass(cls):
        from rammp_feeding.geometry import quat_matrix
        from rammp_feeding.kinematics import Chain
        cls.data = np.load(ROOT / "tests" / "data" / "can_20261208.npz")
        cls.ch = Chain(FEEDING / "tests" / "arm_flatbot.urdf", tool_from_flange_m=[0.0, 0.0, 0.134])
        SnorlaxCan.qm = staticmethod(quat_matrix)

    def fit(self, name, **kw):
        z = self.data
        y0, x0, H, W = (int(v) for v in z[name + "_meta"])
        m = np.zeros((H, W), bool)
        D = np.zeros((H, W), float)
        mc, dc = z[name + "_mask"], z[name + "_depth"]
        m[y0:y0 + mc.shape[0], x0:x0 + mc.shape[1]] = mc
        D[y0:y0 + dc.shape[0], x0:x0 + dc.shape[1]] = dc / 1000.0
        T, R = self.ch.fk(z[name + "_q"])
        o = T + R @ np.asarray(self.MOUNT[0])
        Rc = R @ SnorlaxCan.qm(self.MOUNT[1])
        u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        P = np.stack([(u - K.cx) / K.fx * D, (v - K.cy) / K.fy * D, D], -1)
        G = o + P @ Rc.T
        G[D <= 0] = np.nan
        f, how = RF.fit(m, G, o, Rc, K, 0.168, table_tol_m=0.04, skip_px=[205, 330, 445, 400], **kw)
        self.assertIsNotNone(f, "%s: %s" % (name, how))
        return f

    def test_far_looks_see_a_66_mm_can(self):
        for name in ("040910_look1", "042534_look1"):
            f = self.fit(name)
            self.assertAlmostEqual(f.diameter_at(0.5 * f.height_m, 0.3 * f.height_m), 0.066, delta=0.004, msg=name)
            self.assertAlmostEqual(f.height_m, 0.122, delta=0.010, msg=name)
            self.assertLess(f.spread_m, 0.008, name)

    def test_look_and_pre_agree(self):
        a = self.fit("042534_look1")                                  # (0.55 m out: from the depth)
        b = self.fit("042534_pre", radius_m=0.033, radius_at_m=0.0915)  # (0.26 m: its outline at that pick's grip)
        self.assertLess(np.linalg.norm(a.xy - b.xy), 0.015, (a.xy, b.xy))
        self.assertLess(b.range_m, 0.40)                              # (pre: nearer than its depth is good for)


if __name__ == "__main__":
    unittest.main()
