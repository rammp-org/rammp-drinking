"""Unit tests for vectorized batched IK (batch_ik.py) and full-cycle reachability map / overlay (reachability.py)."""

from __future__ import annotations

import unittest

import fixture  # noqa: F401
import numpy as np

from cup_robot import CupRobot, CupScene  # noqa: E402
from rammp_drinking import batch_ik, gaze, pick_checks, reachability  # noqa: E402
from rammp_drinking.config import captured  # noqa: E402
from rammp_drinking.handle import grasp_poses  # noqa: E402
from rammp_drinking.mug import Gripper  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402
from rammp_feeding.camera import Intrinsics  # noqa: E402


def fresh():
    sc = CupScene()
    robot = CupRobot(sc, captured("home"))
    arm = Arm(robot, held=Gripper())
    return sc, robot, arm


class BatchIKTests(unittest.TestCase):
    def test_fk_jacobian_and_ik_match_serial_chain(self):
        sc, robot, arm = fresh()
        bk = batch_ik.for_arm(arm)
        self.assertIsNotNone(bk)
        rng = np.random.default_rng(7)
        qs = rng.uniform(-60.0, 60.0, size=(8, 7))
        p_b, R_b, J_b, _ = bk.fk_jac(qs)
        for i in range(len(qs)):
            p_s, R_s = arm.kin.fk(qs[i])
            J_s = arm.kin.jacobian(qs[i])
            np.testing.assert_allclose(p_b[i], p_s, atol=1e-6)
            np.testing.assert_allclose(R_b[i], R_s, atol=1e-6)
            np.testing.assert_allclose(J_b[i], J_s, atol=1e-6)

        # Batched IK matches serial Chain.ik convergence and recovers exact poses from perturbed seeds
        seeds = qs + rng.normal(0.0, 8.0, size=qs.shape)
        q_sol, ok = bk.ik_batch(p_b, R_b, seeds)
        serial_ok = np.array([arm.ik(p_b[i], R_b[i], seeds[i]) is not None for i in range(len(qs))], dtype=bool)
        np.testing.assert_array_equal(ok, serial_ok)
        self.assertGreaterEqual(int(ok.sum()), 6)
        p_chk, R_chk, _, _ = bk.fk_jac(q_sol)
        for i in np.nonzero(ok)[0]:
            self.assertLess(float(np.linalg.norm(p_chk[i] - p_b[i])), 2e-4)
            ang = np.arccos(np.clip((np.trace(R_b[i].T @ R_chk[i]) - 1.0) * 0.5, -1.0, 1.0))
            self.assertLess(float(ang), 2e-3)

    def test_chain_batch_matches_serial_chain_margin(self):
        sc, robot, arm = fresh()
        bk = batch_ik.for_arm(arm)
        from rammp_drinking.config import D
        from rammp_drinking.handle import Handle
        P = grasp_poses(Handle(sc.handle_p, sc.handle_R))
        rise_m = float(D().grasp.rise_m)
        q_above, info = pick_checks.arm_shape(arm, P, rise_m, arm.q(), reachability.diverse_seeds(arm), 28.0, 8.0)
        self.assertIsNotNone(q_above)
        serial_m = pick_checks.chain_margin(arm, q_above, P, rise_m)
        self.assertIsNotNone(serial_m)
        self.assertAlmostEqual(info["margin"], serial_m, places=5)
        above = P["pre"][0] + np.array([0.0, 0.0, rise_m])
        T_wps = [above, P["pre"][0], P["inside_bottom"][0], P["inside_top"][0], P["lifted"][0]]
        R_wps = [P["pre"][1], P["pre"][1], P["inside_bottom"][1], P["inside_top"][1], P["lifted"][1]]
        _, ok_c, m_c = bk.chain_batch(np.array([q_above]), T_wps, R_wps, step_m=0.005, floor_deg=8.0)
        self.assertTrue(bool(ok_c[0]))
        self.assertAlmostEqual(float(m_c[0]), serial_m, delta=0.25)


class ReachabilityTests(unittest.TestCase):
    def test_compute_map_and_render_overlay(self):
        sc, robot, arm = fresh()
        reachability.invalidate_cache()
        rmap = reachability.compute_reach_map(arm, nx=5, ny=7)
        self.assertIsNotNone(rmap)
        self.assertGreater(int(rmap.green_mask().sum()), 0)
        self.assertIsNotNone(rmap.sweet_xy)
        anchors = rmap.anchor_points()
        self.assertGreaterEqual(len(anchors), 6)
        self.assertLessEqual(len(anchors), 16)

        near, dist = rmap.nearest_green((0.60, -0.25))
        self.assertIsNotNone(near)
        self.assertGreaterEqual(dist, 0.0)

        # Render 800x500 RGB overlay on a synthetic scene frame
        rgb = np.full((400, 640, 3), 120, np.uint8)
        intr = Intrinsics(283.8, 283.7, 316.8, 196.5, 640, 400)
        T_arm_sc = np.eye(4)
        T_arm_sc[:3, 3] = [0.20, -0.60, 0.40]
        # Simple camera looking roughly toward +x/+y/-z
        z_cam = np.array([0.55, 0.65, -0.25])
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        T_arm_sc[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
        T_sc_arm = np.linalg.inv(T_arm_sc)

        out = reachability.render_overlay(rgb, rmap, T_sc_arm, intr, tapped_xy=(0.55, -0.20),
                                          base_xy=np.array([-0.60, -0.28]))
        self.assertEqual(out.shape, (500, 800, 3))
        self.assertEqual(out.dtype, np.uint8)
        # Overlay actually drew colored pixels over the grey background, including magenta robot-base markers
        self.assertFalse(np.all(out == 120))
        magenta = (out[:, :, 0] > 200) & (out[:, :, 1] < 120) & (out[:, :, 2] > 180)
        self.assertTrue(bool(magenta.any()))


if __name__ == "__main__":
    unittest.main()
