"""Offline unit tests for tools/calibrate_wrist_from_handle.py (no ChArUco board, no ROS)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import calibrate_wrist_from_handle as cal  # noqa: E402


class HandleCalTest(unittest.TestCase):
    def _handle_R(self, yaw_deg: float) -> np.ndarray:
        a = math.radians(yaw_deg)
        z = np.array([-math.cos(a), -math.sin(a), 0.0])
        x = np.array([0.0, 0.0, 1.0])
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    def test_recovers_mount_from_six_stationary_handle_views(self):
        t_true = np.array([-0.0026, 0.0633, -0.0996])
        R_true = Rotation.from_quat([0.00635, 0.02635, 0.99960, 0.00835]).as_matrix()
        R_gaze_base = Rotation.from_euler("xyz", np.radians([135.0, 0.0, -90.0])).as_matrix()
        p_cup = np.array([0.65, 0.15, 0.23])
        R_cup = self._handle_R(-10.0)

        rng = np.random.default_rng(7)
        views = []
        for pitch_d, yaw_d, roll_d, dist in [
            (0, 0, 0, 0.35),
            (12, -18, 8, 0.30),
            (-10, 20, -12, 0.44),
            (15, 15, -15, 0.38),
            (-12, -15, 18, 0.28),
            (6, -5, 22, 0.48),
        ]:
            R_t = R_gaze_base @ Rotation.from_euler("xyz", np.radians([pitch_d, yaw_d, roll_d])).as_matrix()
            R_c = R_t @ R_true
            C_c = p_cup - dist * R_c[:, 2]
            T_t = C_c - R_t @ t_true
            p_cam = R_c.T @ (p_cup - C_c) + rng.normal(0.0, 0.0012, 3)
            R_cam_h = R_c.T @ R_cup @ Rotation.from_euler("xyz", np.radians(rng.normal(0.0, 0.5, 3))).as_matrix()
            views.append(dict(T_tool=T_t, R_tool=R_t, p_cam=p_cam, R_cam_h=R_cam_h))

        # Start from Snorlax-like 22mm + 2.5 deg stale mount
        t_init = t_true + np.array([0.008, 0.010, -0.018])
        R_init = R_true @ Rotation.from_euler("xyz", np.radians([2.0, -1.5, 1.0])).as_matrix()

        res = cal.solve_mount(views, p_cup, t_init, R_init, R_ref_base=R_cup)
        self.assertGreater(res["rms_before_mm"], 20.0)
        self.assertLess(res["rms_after_mm"], 2.0)
        self.assertLess(res["max_after_mm"], 3.0)

        t_sol = np.asarray(res["camera_in_tool_m"])
        R_sol = Rotation.from_quat(res["rotation_quat_xyzw"]).as_matrix()
        self.assertLess(float(np.linalg.norm(t_sol - t_true) * 1000.0), 3.5)
        self.assertLess(float(np.degrees(Rotation.from_matrix(R_sol.T @ R_true).magnitude())), 0.6)

        # Noiseless views recover the exact 6-DoF mount to machine precision
        exact_views = []
        for pitch_d, yaw_d, roll_d, dist in [
            (0, 0, 0, 0.35), (12, -18, 8, 0.30), (-10, 20, -12, 0.44),
            (15, 15, -15, 0.38), (-12, -15, 18, 0.28), (6, -5, 22, 0.48),
        ]:
            R_t = R_gaze_base @ Rotation.from_euler("xyz", np.radians([pitch_d, yaw_d, roll_d])).as_matrix()
            R_c = R_t @ R_true
            C_c = p_cup - dist * R_c[:, 2]
            T_t = C_c - R_t @ t_true
            exact_views.append(dict(T_tool=T_t, R_tool=R_t, p_cam=R_c.T @ (p_cup - C_c), R_cam_h=R_c.T @ R_cup))
        res_exact = cal.solve_mount(exact_views, p_cup, t_init, R_init, R_ref_base=R_cup)
        self.assertLess(res_exact["max_after_mm"], 0.05)
        self.assertLess(float(np.linalg.norm(np.asarray(res_exact["camera_in_tool_m"]) - t_true) * 1000.0), 0.05)

    def test_handle_from_touchoff_inverts_grasp_pose(self):
        from rammp_drinking.handle import Handle, grasp_pose
        inside_top_m = [0.0343, 0.0067, 0.012]
        for yaw in (-25.0, 0.0, 15.0, 35.0):
            p_true = np.array([0.70, 0.12, 0.24])
            R_true = self._handle_R(yaw)
            T_tool, R_tool = grasp_pose(Handle(p_true, R_true), inside_top_m)
            p_rec, R_rec = cal.handle_from_touchoff(T_tool, R_tool, inside_top_m)
            np.testing.assert_allclose(p_rec, p_true, atol=1e-9)
            np.testing.assert_allclose(R_rec, R_true, atol=1e-9)

    def test_requires_at_least_four_views(self):
        with self.assertRaises(ValueError):
            cal.solve_mount([{}] * 3, np.zeros(3), np.zeros(3), np.eye(3))


if __name__ == "__main__":
    unittest.main()
