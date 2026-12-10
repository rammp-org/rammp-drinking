"""Offline unit tests for window() oblique/straw centering, PRE-pitch recalibration, and handle_model ONNX."""

from __future__ import annotations

import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rammp_drinking import actions, handle as H, handle_model  # noqa: E402
from rammp_drinking.config import cfg  # noqa: E402


class WindowObliqueAndStrawTests(unittest.TestCase):
    """Regression tests for the 2026-12-09 run 042359 left-offset failure (34 deg oblique + straw)."""

    def _make_arm(self, fx=400.0, fy=400.0, cx=320.0, cy=200.0):
        col = types.SimpleNamespace(fx=fx, fy=fy, cx=cx, cy=cy, width=640, height=400)
        return types.SimpleNamespace(cam=types.SimpleNamespace(colour=col))

    def _project_rect_mask(self, o, Rc, p_h, R_h, x_lo, x_hi, y_lo, y_hi, arm):
        """Rasterize a rectangle [x_lo..x_hi] x [y_lo..y_hi] on plane (p_h, R_h) into a 400x640 mask."""
        c = arm.cam.colour
        u, v = np.meshgrid(np.arange(c.width, dtype=float), np.arange(c.height, dtype=float))
        d = np.stack([(u - c.cx) / c.fx, (v - c.cy) / c.fy, np.ones_like(u)], -1) @ Rc.T
        denom = d @ R_h[:, 2]
        t = float((p_h - o) @ R_h[:, 2]) / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
        pts = o + d * t[..., None]
        a0 = (pts - p_h) @ R_h[:, 0]
        a1 = (pts - p_h) @ R_h[:, 1]
        return (t > 0.05) & (a0 >= x_lo) & (a0 <= x_hi) & (a1 >= y_lo) & (a1 <= y_hi)

    def test_oblique_clipped_right_edge_does_not_push_left(self):
        """When viewing at 34 deg from the right and the cup/straw clips lo[1] inward (visible 52 mm vs 70 mm),
        window() must center horizontally instead of marching +35 mm left from the clipped lo[1] edge."""
        from rammp_feeding import scene
        arm = self._make_arm()
        # Handle at x=0.95, y=0.07, z=0.22, facing arm (-x)
        p_h = np.array([0.95, 0.07, 0.22])
        R_h = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        # Camera 34 deg to the right (y = 0.07 - 0.34 = -0.27) and above (z = 0.62)
        o = np.array([0.45, -0.27, 0.62])
        fwd = (p_h - o) / np.linalg.norm(p_h - o)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        Rc = np.column_stack([right, down, fwd])

        # Solid outer blue ring with opening clipped on right (-0.017 instead of -0.035 -> width 52 mm vs 70 mm)
        outer = self._project_rect_mask(o, Rc, p_h, R_h, -0.068, 0.068, -0.030, 0.050, arm)
        inner = self._project_rect_mask(o, Rc, p_h, R_h, -0.050, 0.0535, -0.017, 0.035, arm)
        ring = outer & (~inner)

        with patch.object(scene, "camera_pose", return_value=(o, Rc)):
            got = H.window(ring, arm, None, p_h, R_h, [0.107, 0.070])
        got_y = float((got - p_h) @ R_h[:, 1])
        expected_mid_y = 0.5 * (-0.017 + 0.035)  # +9 mm (center of visible opening, 26 mm from left post)
        self.assertAlmostEqual(got_y, expected_mid_y, delta=0.004)
        # Crucially, must stay at least 22 mm away from left post (+0.035)! Old bug placed it at +0.018 (17 mm)!
        self.assertGreater(0.035 - got_y, 0.022)

    def test_learned_opening_mask_bridges_straw_split(self):
        """Even when a diagonal straw splits the handle's convex-hull hole into two tiny triangles that _holes()
        would reject, passing `opening_mask` from handle_model succeeds directly and centers accurately."""
        from rammp_feeding import scene
        arm = self._make_arm()
        p_h = np.array([0.70, 0.0, 0.23])
        R_h = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        o = np.array([0.30, 0.0, 0.43])
        fwd = (p_h - o) / np.linalg.norm(p_h - o)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        Rc = np.column_stack([right, down, fwd])

        outer = self._project_rect_mask(o, Rc, p_h, R_h, -0.068, 0.068, -0.050, 0.050, arm)
        opening = self._project_rect_mask(o, Rc, p_h, R_h, -0.0535, 0.0535, -0.035, 0.035, arm)
        # Simulate a thick straw cutting across the middle of the opening so _holes() fails
        straw = self._project_rect_mask(o, Rc, p_h, R_h, -0.015, 0.015, -0.050, 0.050, arm)
        ring_split = (outer & (~opening)) | straw

        with patch.object(scene, "camera_pose", return_value=(o, Rc)):
            # Without learned opening_mask, split holes fail (< 50% of 107 mm height)
            with self.assertRaises(ValueError):
                H.window(ring_split, arm, None, p_h, R_h, [0.107, 0.070])
            # With learned opening_mask, succeeds and lands dead center!
            got = H.window(ring_split, arm, None, p_h, R_h, [0.107, 0.070], opening_mask=opening)
        err_mm = 1000.0 * float(np.linalg.norm(got - p_h))
        self.assertLess(err_mm, 3.0)


class PreRecalibrationTests(unittest.TestCase):
    def _fake_arm(self):
        class FakeArm:
            def __init__(self):
                self.q_now = [0.0, 30.0, 0.0, 90.0, 0.0, -30.0, 90.0]
                self.moves = []
                self.held_list = []

            def q(self):
                return list(self.q_now)

            def ik(self, T, R, seed):
                # Deterministic small local step from seed
                return [float(v) + 2.0 for v in seed]

            def line(self, q0, T, R, step=0.01):
                return [list(q0), [float(v) + 2.0 for v in q0]], 0.0, None

            def straight(self, T, R, mps, label, **kw):
                self.moves.append((label, np.asarray(T, float).copy()))
                self.q_now = [float(v) + 2.0 for v in self.q_now]

            def hold(self, held):
                self.held_list.append(held)

        return FakeArm()

    def test_recalibrate_at_pre_updates_handle_and_levels_back(self):
        R_h = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        h1 = H.Handle(np.array([0.85, 0.07, 0.23]), R_h, points=1500, score=0.9)
        h2 = H.Handle(np.array([0.85, 0.052, 0.23]), R_h, points=2400, score=0.95)  # 18 mm right correction!
        P1 = H.grasp_poses(h1)
        arm = self._fake_arm()
        s = {"handle": h1.to_json(), "table_z": 0.155}
        seen_cb = []

        with patch.object(actions, "find", return_value=h2), \
             patch.object(actions, "save_session"), \
             patch.object(actions, "_save_last_cup"), \
             patch.object(actions, "table_z", return_value=0.155):
            hout, tzout, Pout = actions._recalibrate_at_pre(
                robot=None, arm=arm, h=h1, tz=0.155, P=P1, s=s,
                step=lambda *a: None, out=None, on_handle=seen_cb.append)

        np.testing.assert_allclose(hout.p, h2.p)
        np.testing.assert_allclose(Pout["pre"][0], H.grasp_poses(h2)["pre"][0])
        self.assertEqual([m[0] for m in arm.moves], ["look close at the handle", "align with the handle"])
        self.assertEqual(len(seen_cb), 1)
        np.testing.assert_allclose(seen_cb[0].p, h2.p)

    def test_recalibrate_at_pre_rejects_wild_jump_and_returns_to_initial_pre(self):
        R_h = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        h1 = H.Handle(np.array([0.85, 0.07, 0.23]), R_h, points=1500, score=0.9)
        h_wild = H.Handle(np.array([0.85, 0.20, 0.23]), R_h, points=1500, score=0.9)  # 130 mm jump > 60 mm!
        P1 = H.grasp_poses(h1)
        arm = self._fake_arm()
        s = {"handle": h1.to_json(), "table_z": 0.155}

        with patch.object(actions, "find", return_value=h_wild):
            hout, tzout, Pout = actions._recalibrate_at_pre(
                robot=None, arm=arm, h=h1, tz=0.155, P=P1, s=s,
                step=lambda *a: None, out=None)

        np.testing.assert_allclose(hout.p, h1.p)
        self.assertEqual([m[0] for m in arm.moves], ["look close at the handle", "back in front of the handle"])
        np.testing.assert_allclose(arm.moves[-1][1], P1["pre"][0])


class HandleModelDecodeTests(unittest.TestCase):
    def test_letterbox_and_opening_matching(self):
        rgb = np.zeros((400, 640, 3), np.uint8)
        lb, r, px, py = handle_model._letterbox(rgb, (416, 640))
        self.assertEqual(lb.shape, (416, 640, 3))
        self.assertAlmostEqual(r, 1.0)
        self.assertEqual(px, 0)
        self.assertEqual(py, 8)

        hm = np.zeros((400, 640), bool)
        hm[100:220, 200:280] = True
        om = np.zeros((400, 640), bool)
        om[120:200, 220:265] = True
        hd = dict(cls=0, score=0.91, box=[200.0, 100.0, 280.0, 220.0], mask=hm)
        op_far = dict(cls=1, score=0.99, box=[500.0, 100.0, 560.0, 180.0], mask=np.zeros((400, 640), bool))
        op_far["mask"][100:180, 500:560] = True
        op_near = dict(cls=1, score=0.88, box=[220.0, 120.0, 265.0, 200.0], mask=om)
        oi, m, sc = handle_model._match_opening(hd, [op_far, op_near])
        self.assertEqual(oi, 1)
        self.assertIs(m, om)
        self.assertAlmostEqual(sc, 0.88)

    def test_onnx_model_runs_cleanly_if_present(self):
        if not handle_model.available():
            self.skipTest("handle_seg.onnx not yet installed")
        dets, said = handle_model.detect(np.zeros((400, 640, 3), np.uint8))
        self.assertEqual(dets, [])
        self.assertIn("no handle", said)


if __name__ == "__main__":
    unittest.main()
