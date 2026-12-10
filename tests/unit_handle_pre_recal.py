"""Offline unit tests for window() oblique/straw centering, PRE-pitch recalibration, and handle_model ONNX."""

from __future__ import annotations

import math
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_FEEDING = Path("/module_ws/src/rammp_feeding")
FEEDING = Path(os.environ["FEEDING_SRC"]) if os.environ.get("FEEDING_SRC") else (
    _DEFAULT_FEEDING if _DEFAULT_FEEDING.exists() else ROOT.parent / "rammp-feeding")
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(FEEDING)]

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

        # With Snorlax cup geometry (handle_to_axis_m[1] = -0.0853 -> cup on -y / lo, solid outer post on +y / hi),
        # anchoring from the un-occluded outer post (+0.035 - 0.035 = 0.0) recovers the true opening center (0 mm),
        # staying well clear of both the outer post (+0.035) and the clipped cup side (-0.017).
        orig_d = H.D()
        fake_d = types.SimpleNamespace(
            handle=orig_d.handle,
            mug=types.SimpleNamespace(handle_to_axis_m=[0.0, -0.0853, 0.0]),
        )
        with patch.object(H, "D", return_value=fake_d), \
             patch.object(scene, "camera_pose", return_value=(o, Rc)):
            got = H.window(ring, arm, None, p_h, R_h, [0.107, 0.070])
        got_y = float((got - p_h) @ R_h[:, 1])
        self.assertAlmostEqual(got_y, 0.0, delta=0.004)
        self.assertGreater(0.035 - got_y, 0.028)

    def test_learned_opening_mask_bridges_straw_split(self):
        """When a straw cuts the handle's opening in half, BOTH `opening_mask` (from handle_model) AND SAM3 fallback's
        two-piece hole union bridge the straw and land dead center — while a solid filled mask still raises ValueError."""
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
        # 1) Straw cutting vertically across the middle (50/50 split) -> both SAM3 fallback union AND opening_mask pass!
        straw_mid = self._project_rect_mask(o, Rc, p_h, R_h, -0.008, 0.008, -0.050, 0.050, arm)
        ring_split = (outer & (~opening)) | straw_mid
        # 2) Off-center vertical straw (65/35 horizontal split) -> SAM3 fallback union bridges instead of shifting!
        straw_off = self._project_rect_mask(o, Rc, p_h, R_h, -0.068, 0.068, 0.006, 0.014, arm)
        ring_off = (outer & (~opening)) | straw_off

        with patch.object(scene, "camera_pose", return_value=(o, Rc)):
            # Solid filled blob (no opening) must still fail without opening_mask, yet succeed with learned opening_mask
            with self.assertRaises(ValueError):
                H.window(outer, arm, None, p_h, R_h, [0.107, 0.070])
            got_model = H.window(outer, arm, None, p_h, R_h, [0.107, 0.070], opening_mask=opening)
            # SAM3 fallback (opening_mask=None) bridges both 50/50 and 65/35 straw splits accurately!
            got_sam_mid = H.window(ring_split, arm, None, p_h, R_h, [0.107, 0.070])
            got_sam_off = H.window(ring_off, arm, None, p_h, R_h, [0.107, 0.070])
        self.assertLess(1000.0 * float(np.linalg.norm(got_model - p_h)), 3.0)
        self.assertLess(1000.0 * float(np.linalg.norm(got_sam_mid - p_h)), 3.0)
        self.assertLess(1000.0 * float(np.linalg.norm(got_sam_off - p_h)), 3.0)

    def test_velcro_strap_cutout_does_not_pull_right_at_pre(self):
        """Regression test for 2026-12-10 run 055100: at square-on PRE, a black Velcro strap breaking the middle of
        the right blue post causes convex-hull _holes() to leak into an outside-right sliver (+13 mm). Direct
        inner-wall gap scan on handle_mask must ignore the Velcro gap and land within 1 mm of true centre."""
        from rammp_feeding import scene
        arm = self._make_arm()
        p_h = np.array([0.70, 0.0, 0.23])
        R_h = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        o = np.array([0.42, 0.0, 0.30])  # ~28 cm square-on PRE + 18 deg pitch
        fwd = (p_h - o) / np.linalg.norm(p_h - o)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        Rc = np.column_stack([right, down, fwd])

        # Physical handle: inner clear opening 56 mm (y in [-0.028..+0.028]), outer posts 14 mm thick ([-0.042..+0.042])
        outer = self._project_rect_mask(o, Rc, p_h, R_h, -0.068, 0.068, -0.042, 0.042, arm)
        opening = self._project_rect_mask(o, Rc, p_h, R_h, -0.0535, 0.0535, -0.028, 0.028, arm)
        # Black Velcro strap cuts completely through the right post (-y side) at mid-height (x in [-0.015..+0.010])
        strap = self._project_rect_mask(o, Rc, p_h, R_h, -0.015, 0.010, -0.045, -0.025, arm)
        ring_with_strap = (outer & (~opening)) & (~strap)
        with patch.object(scene, "camera_pose", return_value=(o, Rc)):
            got = H.window(ring_with_strap, arm, None, p_h, R_h, [0.107, 0.070])
        got_y = float((got - p_h) @ R_h[:, 1])
        self.assertLess(abs(1000.0 * got_y), 1.0)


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

    def test_align_before_insert_nudges_left_right_3mm_and_inserts(self):
        """Interactive pre-insert alignment check moves just outside handle plane, shifts +3 mm (left) / -3 mm (right)
        along handle +y on button taps, and returns the updated handle & grasp poses on Insert."""
        R_h = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        h1 = H.Handle(np.array([0.85, 0.07, 0.23]), R_h, points=1500, score=0.9)
        P1 = H.grasp_poses(h1)
        arm = self._fake_arm()
        s = {"handle": h1.to_json(), "table_z": 0.155}
        seq = iter(["left", "left", "right", "insert"])
        seen_off = []

        def fake_ask(off_mm, gap_m, timeout_s):
            seen_off.append(round(off_mm, 1))
            return next(seq)

        with patch.object(actions, "save_session"), \
             patch.object(actions, "_save_last_cup"):
            h_out, P_out, from_chk = actions._align_before_insert(
                robot=None, arm=arm, h=h1, tz=0.155, P=P1, s=s,
                step=lambda *a: None, align_check=fake_ask)

        self.assertTrue(from_chk)
        self.assertEqual(seen_off, [0.0, 3.0, 6.0, 3.0])  # +3, +3, -3 -> +3 mm net left (+y)
        np.testing.assert_allclose(h_out.p, h1.p + 0.003 * R_h[:, 1], atol=1e-6)
        np.testing.assert_allclose(P_out["inside_bottom"][0], H.grasp_poses(h_out)["inside_bottom"][0], atol=1e-6)
        self.assertEqual(arm.moves[0][0], "just outside the handle")
        self.assertEqual([m[0] for m in arm.moves[1:]], ["nudge left 3 mm", "nudge left 3 mm", "nudge right 3 mm"])

    def test_wrist_view_align_mode_draws_vertical_gripper_center_line(self):
        from rammp_drinking import wrist_view
        from rammp_feeding import scene

        class FakeCam:
            def pixel(self, pc):
                # Simple pinhole projection (fx=400, cx=335, cy=203)
                u = 400.0 * pc[0] / pc[2] + 335.0
                v = 400.0 * pc[1] / pc[2] + 203.0
                return u, v

        arm = types.SimpleNamespace(cam=FakeCam())
        wv = wrist_view.WristView(ui=None, robot=None, arm=arm, start=False)
        rgb = np.full((400, 640, 3), 30, np.uint8)
        with patch.object(scene, "cam_in_tool", return_value=np.array([0.0, 0.071, -0.094])), \
             patch.object(scene, "cam_rot", return_value=np.eye(3)):
            out = wv.draw(rgb, [0.0] * 7, {"align_mode": True, "align_gap_m": 0.015})
        self.assertEqual(out.shape, (500, 800, 3))
        # Vertical bright green center line must sit at x=400 (center of 800px crop centered on u_ctr=335)
        self.assertGreater(int(out[250, 400, 1]), 220)
        self.assertLess(int(out[250, 400, 0]), 50)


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


class ElbowTableClearanceTests(unittest.TestCase):
    """Regression test for pick_checks._clears_table catching elbow-down random seeds that dip below table_z."""

    def test_clears_table_rejects_forearm_dipping_into_table(self):
        from rammp_drinking import mug, pick_checks

        class FakeKin:
            def link_poses(self, q):
                return {}

        arm = types.SimpleNamespace(kin=FakeKin())
        q_ok = [0.0] * 7
        q_dip = [1.0] * 7

        def fake_spheres(kin, q):
            if q[0] == 0.0:
                # Shoulder behind table (x=0.05 < 0.35), forearm well above table (z=0.40)
                return [(np.array([0.05, 0.0, 0.10]), 0.05), (np.array([0.55, 0.0, 0.40]), 0.05)]
            # Elbow-down forearm dipping below table_z=0.155 over table footprint!
            return [(np.array([0.55, 0.0, 0.12]), 0.05)]

        table_info = (0.155, {"x": [0.35, 1.0], "y": [-0.75, 0.45]})
        with patch.object(mug, "_arm_spheres_at", side_effect=fake_spheres), \
             patch.object(mug, "cup_table", return_value=table_info):
            self.assertTrue(pick_checks._clears_table(arm, [q_ok]))
            self.assertFalse(pick_checks._clears_table(arm, [q_ok, q_dip]))


if __name__ == "__main__":
    unittest.main()
