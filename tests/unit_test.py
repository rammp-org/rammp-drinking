"""Unit tests: the grasp's poses against the old system's computation, the handle's frame from its points, the cup as
the arm's checks take it, the planner's world, the session, and the engine's availability."""

from __future__ import annotations

import ast
import math
import re
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path

import fixture  # noqa: F401  (the test site: before rammp_drinking is imported)
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from rammp_drinking import config  # noqa: E402
from rammp_drinking.config import cfg  # noqa: E402
from rammp_drinking.handle import Handle, frame_from_points, grasp_poses, handle_in_tool, nominal  # noqa: E402
from rammp_drinking.mug import Gripper, Mug, cup_axis, cup_table, table_z, world  # noqa: E402


def old_pose(handle_pos, handle_quat, offset_rpy, offset_xyz):
    """The old system's get_aruco_relative_pose(transform, "drink") (rammp/interfaces/perception_interface.py)."""
    A = np.eye(4)
    A[:3, :3], A[:3, 3] = Rotation.from_quat(handle_quat).as_matrix(), handle_pos
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_euler("xyz", offset_rpy).as_matrix(), offset_xyz
    G = A @ T
    _, _, yaw = Rotation.from_matrix(G[:3, :3]).as_euler("xyz")
    return G[:3, 3], Rotation.from_euler("xyz", [np.pi / 2, 0, yaw]).as_matrix()


class Grasp(unittest.TestCase):
    def test_the_old_systems_poses(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            R = Rotation.from_euler("xyz", [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(-3, 3)]) * \
                Rotation.from_matrix(nominal().R)
            h = Handle(rng.uniform(-0.5, 0.5, 3), R.as_matrix())
            P = grasp_poses(h)
            for k, off in (("pre", [0.02, 0.0, 0.15]), ("inside_bottom", [0.02, 0.0, 0.017]),
                           ("inside_top", [0.05, 0.0, 0.017]), ("lifted", [0.233, 0.0, 0.017])):
                p, Ro = old_pose(h.p, R.as_quat(), [np.pi, 0, np.pi / 2], off)
                self.assertLess(np.linalg.norm(P[k][0] - p), 1e-9, k)
                self.assertLess(np.abs(P[k][1] - Ro).max(), 1e-9, k)

    def test_an_upright_handle_is_entered_level(self):
        """Its face toward the arm: the tool's z into the handle, its y up (the cup upright when held)."""
        P = grasp_poses(nominal())
        _, R = P["inside_top"]
        self.assertLess(np.linalg.norm(R[:, 1] - [0, 0, 1]), 1e-9)
        self.assertLess(np.linalg.norm(R[:, 2] - [1, 0, 0]), 1e-9)
        self.assertLess(np.linalg.norm(P["pre"][0] - P["inside_bottom"][0] - [-0.133, 0, 0]), 1e-9)


class HandleFrame(unittest.TestCase):
    def test_a_plate_seen_from_the_arm(self):
        rng = np.random.default_rng(1)
        c, x, y = np.array([0.45, -0.1, 0.06]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
        a, b = rng.uniform(-0.03, 0.03, 800), rng.uniform(-0.015, 0.015, 800)
        pts = c + a[:, None] * x + b[:, None] * y + rng.normal(0, 0.0005, (800, 3))
        p, R, size = frame_from_points(pts, np.array([0.2, -0.1, 0.2]))
        self.assertLess(np.linalg.norm(p - c), 0.003)
        self.assertGreater(R[:, 0] @ x, math.cos(math.radians(2)))      # x up the handle
        self.assertGreater(R[:, 2] @ [-1, 0, 0], math.cos(math.radians(2)))   # z toward the camera
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=6)
        self.assertAlmostEqual(size[0], 0.06, delta=0.004)
        self.assertAlmostEqual(size[1], 0.03, delta=0.004)

    def test_a_level_face_is_refused(self):
        pts = np.random.default_rng(2).uniform(-0.02, 0.02, (300, 3)) * [1, 1, 0]
        with self.assertRaises(ValueError):
            frame_from_points(pts, np.array([0.0, 0.0, 0.5]))



class Opening(unittest.TestCase):
    def test_the_fingers_aim_at_the_opening_not_the_outline(self):
        """A C-shaped handle against the cup's wall: the aim is the opening's centre, on the handle's plane."""
        import types
        from rammp_drinking import handle as H
        from rammp_feeding import scene
        m = np.zeros((480, 640), bool)
        m[100:120, 200:400] = m[280:300, 200:400] = m[100:300, 380:400] = True    # top and bottom bars, the outer bar
        colour = types.SimpleNamespace(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
        arm = types.SimpleNamespace(cam=types.SimpleNamespace(colour=colour))
        pose, scene.camera_pose = scene.camera_pose, lambda a, q: (np.zeros(3), np.eye(3))
        try:
            p, size = H.opening(m, arm, None, np.array([0.0, 0.0, 1.0]), np.eye(3))   # its plane 1 m ahead
        finally:
            scene.camera_pose = pose
        self.assertTrue(np.allclose(p, [(289.5 - 320) / 600, (199.5 - 240) / 600, 1.0], atol=1e-3))
        self.assertAlmostEqual(size[0], 180 / 600, delta=0.01)
        self.assertAlmostEqual(size[1], 160 / 600, delta=0.01)
        self.assertIsNone(H.opening(np.zeros((480, 640), bool), arm, None, np.zeros(3), np.eye(3)))


class Window(unittest.TestCase):
    """handle.window_m set: the front face only, the window placed from its top edge and nearer side, a filled mask
    refused. A ring 1 m ahead of the camera (600 px focal): its window rows 140..300, columns 240..380, the bottom 20 rows
    hidden (the sill's top face, seen from above)."""
    SIZE = [160 / 600, 140 / 600]

    @staticmethod
    def ring(filled=False, hidden=20, dv=0):
        m = np.zeros((480, 640), bool)
        m[100 + dv:320 + dv, 200:420] = True
        if not filled:
            m[140 + dv:300 + dv - hidden, 240:380] = False
        return m

    def test_the_front_face_not_the_faces_behind_it(self):
        from rammp_drinking.handle import front_face
        rng = np.random.default_rng(3)
        yaw = math.radians(10)
        n, a = np.array([-math.cos(yaw), -math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        c = np.array([0.6, 0.1, 0.25])
        face = c + rng.uniform(-0.044, 0.044, 1500)[:, None] * a + rng.uniform(-0.1, 0.1, 1500)[:, None] * [0, 0, 1]
        top = c + rng.uniform(-0.044, 0.044, 900)[:, None] * a - rng.uniform(0, 0.014, 900)[:, None] * n + [0, 0, 0.1]
        back = c - 0.08 * n + rng.uniform(-0.03, 0.03, (300, 3))           # a fat mask's background
        pts = np.vstack([face, top, back]) + rng.normal(0, 0.002, (2700, 3))
        p, R, layer = front_face(pts, c + 0.4 * n + [0, 0, 0.3])
        self.assertGreater(R[:, 2] @ n, math.cos(math.radians(1.0)))
        self.assertLess(abs(float((p - c) @ n)), 0.0015)
        self.assertTrue(np.allclose(R[:, 0], [0, 0, 1]))
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=6)
        self.assertGreater(layer["points"], 1400)                           # the face's 1500, its layer's spread
        self.assertLess(layer["std_mm"], 3.0)

    def test_the_front_face_with_flying_pixels_past_its_post_wherever_the_cup_stands(self):
        """Snorlax 2026-12-07: the face's depth moved ~1 cm with where the cup stood. From drink_gaze (the camera at
        0.32 0.45 0.52), the handle's window frame (107 x 64 mm, 12 mm posts) facing the arm at x 0.55 and 0.65, and
        flying pixels on the camera's rays just past its outer post, between the face and the table 0.15 m behind: the
        plane through all the points turns 30-40 deg off the face (more, further away), and a sweep round it put the
        face 8-9 mm off at 0.65. Within 2 mm at both."""
        from rammp_drinking.handle import front_face
        o = np.array([0.322, 0.451, 0.517])
        yaw = math.radians(175.0)
        n, a, up = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0]), \
            np.array([0.0, 0.0, 1.0])
        for x in (0.55, 0.65):
            rng = np.random.default_rng(3)
            c = np.array([x, 0.44, 0.26])
            u, v = rng.uniform(-0.044, 0.044, 6000), rng.uniform(-0.066, 0.066, 6000)
            ring = (np.abs(u) > 0.032) | (np.abs(v) > 0.0535)
            face = c + u[ring, None] * a + v[ring, None] * up
            e = c + (0.044 + rng.uniform(0, 0.02, 3000))[:, None] * a + rng.uniform(-0.066, 0.066, 3000)[:, None] * up
            ray = (e - o) / np.linalg.norm(e - o, axis=1)[:, None]
            fly = e + ray * rng.uniform(0.0, 0.15, 3000)[:, None]
            pts = np.vstack([face, fly]) + rng.normal(0, 0.0015, (len(face) + 3000, 3))
            p, R, layer = front_face(pts, o)
            self.assertGreater(R[:, 2] @ n, math.cos(math.radians(1.5)), x)
            self.assertLess(abs(float((p - c) @ R[:, 2])), 0.002, x)
            self.assertGreater(layer["points"], len(face) * 0.9, x)

    def _window(self, mask):
        import types
        from rammp_drinking import handle as H
        from rammp_feeding import scene
        colour = types.SimpleNamespace(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
        arm = types.SimpleNamespace(cam=types.SimpleNamespace(colour=colour))
        R = np.stack([[0, -1.0, 0], [-1.0, 0, 0], [0, 0, -1.0]], 1)        # up the image, its face to the camera
        pose, scene.camera_pose = scene.camera_pose, lambda a, q: (np.zeros(3), np.eye(3))
        try:
            return H.window(mask, arm, None, np.array([0.0, 0.0, 1.0]), R, self.SIZE)
        finally:
            scene.camera_pose = pose

    def test_placed_from_its_top_edge_not_its_visible_middle(self):
        p = self._window(self.ring())
        self.assertTrue(np.allclose(p, [(310 - 320) / 600, (220 - 240) / 600, 1.0], atol=0.003), p)   # rows 140..300

    def test_a_filled_mask_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no opening like the handle's 267 x 233 mm window"):
            self._window(self.ring(filled=True))
        with self.assertRaisesRegex(ValueError, "no opening like"):         # an opening far smaller than the window
            m = self.ring(filled=True)
            m[200:230, 300:330] = False
            self._window(m)

    def test_find_refuses_a_filled_mask_only_with_the_switch(self):
        import types
        from rammp_drinking import handle as H
        from rammp_feeding import config as feeding_config, scene
        from rammp_feeding.camera import CameraModel, Intrinsics
        intr = Intrinsics(600.0, 600.0, 320.0, 240.0, 640, 480)
        arm = types.SimpleNamespace(q=lambda: None, cam=CameraModel(intr, intr, np.eye(4)))
        o, Rc = np.array([0.0, 0.0, 0.3]), np.stack([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]], 1)   # looking along x

        def robot(mask):
            depth = np.where(mask, 1000.0, 0.0).astype(np.float32)          # a flat plate 1 m ahead
            det = types.SimpleNamespace(label="handle", score=0.9, mask=mask, box=[200, 160, 420, 380])
            cam = types.SimpleNamespace(frame=lambda after=None: (0, np.zeros((480, 640, 3), np.uint8)),
                                        depth_median=lambda n, since, wait_s=0: depth)
            return types.SimpleNamespace(cameras={"camera": cam}, detect=lambda *a: [det])
        pose, scene.camera_pose = scene.camera_pose, lambda a, q=None: (o, Rc)
        old = cfg.drinking.handle.get("window_m", None), cfg.drinking.handle.inlier_m
        feeding_config._set(cfg, "drinking.handle.inlier_m", 0.5)          # (the whole ring: 37 cm across here)
        try:
            self.assertIsNotNone(H.find(robot(self.ring(filled=True, dv=60)), arm))   # off: the outline's centre
            feeding_config._set(cfg, "drinking.handle.window_m", self.SIZE)
            h = H.find(robot(self.ring(dv=60)), arm)            # (the window below the camera: seen from above)
            self.assertTrue(np.allclose(h.p, [1.0, 10 / 600, 0.3 - 40 / 600], atol=0.003), h.p)   # rows 200..360
            self.assertTrue(np.allclose(h.R[:, 2], [-1, 0, 0], atol=1e-3))
            with self.assertRaisesRegex(RuntimeError, "no opening like the handle's"):
                H.find(robot(self.ring(filled=True, dv=60)), arm)
        finally:
            feeding_config._set(cfg, "drinking.handle.window_m", old[0])
            feeding_config._set(cfg, "drinking.handle.inlier_m", old[1])
            scene.camera_pose = pose


class Table(unittest.TestCase):
    def test_the_site_table_unless_the_cup_has_its_own(self):
        th, ext = cup_table()
        self.assertEqual(th, cfg.workspace.get("table_height_m", None))
        self.assertEqual(list(ext.x), list(cfg.workspace.table_extent_m.x))
        self.assertEqual(Gripper().table, th)

    def test_a_cup_on_its_own_table_keeps_both_in_our_checks(self):
        """The cup's table where it stands, the site's where it is: our floor over each; the planner's world the cup's."""
        from rammp_drinking.mug import tables, world
        W, T = cfg["workspace"], cfg["drinking"]["table"]             # (the stored sections: attributes are copies)
        site, keep = W.get("table_height_m", None), dict(T)
        try:
            W["table_height_m"] = -0.03
            T["height_m"], T["extent_m"] = 0.02, {"x": [0.9, 1.2], "y": [-0.3, 0.3]}
            g = Gripper()
            self.assertEqual([round(z, 3) for z, _ in tables(g.table)], [0.02, -0.03])
            m = float(cfg.drinking.min_tcp_above_table_m)
            x0, y0 = float(W["table_extent_m"]["x"][0]) + 0.01, float(W["table_extent_m"]["y"][0]) + 0.01
            self.assertAlmostEqual(g.floor(1.0, 0.0), 0.02 + m)
            self.assertAlmostEqual(g.floor(x0, y0), -0.03 + m)
            self.assertEqual([o["name"] for o in world(g.table, None, m)["obstacles"] if "table" in o["name"]], ["table"])
            T["extent_m"] = None
            with self.assertRaises(ValueError):
                cup_table()
        finally:
            T.clear()
            T.update(keep)
            if site is None:
                W.pop("table_height_m", None)
            else:
                W["table_height_m"] = site

class Cup(unittest.TestCase):
    def test_upright_in_the_gripper(self):
        from rammp_feeding import config as feeding_config    # (the cylinder alone: no straw outside it)
        keep = cfg.get("drinking.mug.straw_radius_m", None)
        feeding_config._set(cfg, "drinking.mug.straw_radius_m", None)
        self.addCleanup(feeding_config._set, cfg, "drinking.mug.straw_radius_m", keep)
        m = Mug(None, table=0.0)
        self.assertLess(np.linalg.norm(m.tilt_axis_in_tool - [0, 1, 0]), 1e-9)        # the cup's up: the tool's y
        self.assertEqual(list(m.tip_in_tool), [0.07, 0.10, 0.18])
        sp = np.array(m.spheres(None, True))
        self.assertTrue(np.allclose(sp[:, 3], 0.05))                                  # radius + padding
        axis_pts = sp[:, :3] - sp[0, :3]
        self.assertLess(np.abs(np.cross(axis_pts[1:], [0, 1, 0])).max(), 1e-9)        # along the cup's axis
        X = handle_in_tool(nominal())
        b, _ = cup_axis(Handle(X[:3, 3], X[:3, :3]))
        self.assertAlmostEqual(sp[0, 1] - b[1], 0.04, places=9)                       # the first a radius up its axis
        self.assertGreater(m.hang_m(), 0.0)

    def test_the_table_under_a_standing_cup(self):
        h = Handle(np.array([0.4, 0.0, 0.06]), nominal().R)
        self.assertAlmostEqual(table_z(h), 0.01)
        b, up = cup_axis(h)
        self.assertLess(np.linalg.norm(b - [0.46, 0.0, 0.01]), 1e-9)                  # behind its face, at the bottom

    def test_world(self):
        from rammp_feeding.scene import measured_mouth
        h = Handle(np.array([0.4, 0.0, 0.06]), nominal().R)
        w = world(0.01, h, 0.03)
        names = [o["name"] for o in w["obstacles"]]
        self.assertEqual(names, ["pedestal", "table", "cup"])
        tab = w["obstacles"][1]
        self.assertAlmostEqual(tab["position"][2] + tab["dims"][2] / 2, 0.04)          # its top raised by 0.03
        measured_mouth([-0.3, 0.3, 0.45])
        try:
            self.assertEqual([o["name"] for o in world(None, None, 0.0)["obstacles"]], ["pedestal", "user_head",
                                                                                         "user_torso"])
            self.assertIn("user_head", Mug(h, 0.01).boxes()[3])
        finally:
            measured_mouth(None)
        self.assertEqual(Gripper(0.01, h).floor(0.4, 0.0), 0.01 + float(cfg.drinking.min_tcp_above_table_m))
        self.assertEqual(Gripper(None).floor(0.4, 0.0), -math.inf)

    def test_the_fork_stand_and_its_standing_fork_are_in_the_world(self):
        import json
        from rammp_feeding.config import state_dir
        f = state_dir() / "utensil_state.json"
        h = Handle(np.array([0.4, 0.3, 0.06]), nominal().R)
        stand = dict(centre=[0.6, 0.15, 0.284], long_axis=[0.0, 1.0, 0.0], size_m=[0.031, 0.058], depth_m=0.046)
        try:
            f.write_text(json.dumps(dict(holding=False, stand=stand)))
            obs = {o["name"]: o for o in world(0.168, h, 0.03)["obstacles"]}
            self.assertIn("fork_stand", obs)
            st, fk = obs["fork_stand"], obs["fork_standing"]
            self.assertAlmostEqual(st["position"][2] + st["dims"][2] / 2, 0.284 + float(cfg.drinking.stand.padding_m))
            self.assertAlmostEqual(fk["position"][2] + fk["dims"][2] / 2, 0.284 + float(cfg.drinking.stand.fork_above_rim_m))
            self.assertLess(abs(fk["position"][0] - 0.6) + abs(fk["position"][1] - 0.15), 1e-9)
            self.assertIn("fork_stand", Mug(h, 0.168).boxes()[3])                 # our own checks of the carry too
            self.assertIn("fork_standing", Mug(h, 0.168).boxes()[3])
            f.write_text(json.dumps(dict(holding=True, hole=stand)))              # the fork in the gripper: the stand only
            names = [o["name"] for o in world(0.168, h, 0.03)["obstacles"]]
            self.assertIn("fork_stand", names)
            self.assertNotIn("fork_standing", names)
            from rammp_feeding import config as feeding_config
            feeding_config._set(cfg, "drinking.stand.use", False)
            try:
                self.assertNotIn("fork_stand", [o["name"] for o in world(0.168, h, 0.03)["obstacles"]])
            finally:
                feeding_config._set(cfg, "drinking.stand.use", True)
        finally:
            f.unlink(missing_ok=True)

    def test_a_path_the_planner_accepts_keeps_the_carried_cup_off_the_stand(self):
        """Snorlax 2026-12-07 06:29: the planner (it keeps the arm, not the cup, out of its boxes) returned five paths in
        a row taking the carried cup 8-74 mm into the fork's stand column, and our check refused each: the cup held at
        drink_hold had no way down. Its cup, handle and stand: every upright tool position (any turn about the vertical)
        the planner's world leaves free must keep the cup out of the boxes our check takes; drink_hold and the place
        over where the cup stood stay free."""
        import json
        from planner_world import from_file, rotation
        from rammp_feeding import config as feeding_config
        from rammp_feeding.config import state_dir
        from rammp_feeding.geometry import rodrigues, sphere_box_clearance
        f = state_dir() / "utensil_state.json"
        snorlax = {"drinking.mug.radius_m": 0.0445, "drinking.mug.height_m": 0.226,
                   "drinking.mug.handle_centre_above_bottom_m": 0.15, "drinking.mug.handle_to_axis_m": [0.0, -0.0853, 0.0],
                   "drinking.stand.fork_above_rim_m": 0.24, "drinking.stand.fork_radius_m": 0.03,
                   "drinking.stand.padding_m": 0.0}
        old = {k: cfg.get(k, None) for k in snorlax}
        h = Handle(np.array([0.635, 0.421, 0.261]), np.array([[0.0, 0.115216, -0.99334], [0.0, 0.99334, 0.115216],
                                                              [1.0, 0.0, 0.0]]))
        hold = np.array([0.18, 0.35, 0.65])                               # (drink_hold's tool on Snorlax)
        try:
            for k, v in snorlax.items():
                feeding_config._set(cfg, k, v)
            f.write_text(json.dumps(dict(holding=False, stand=dict(
                centre=[0.584, 0.0157, 0.2744], long_axis=[0.138, 0.990, 0.0], size_m=[0.0311, 0.0578], depth_m=0.046))))
            m = Mug(h, 0.145)
            planner = {k: v for k, v in from_file(world(0.145, None, m.hang_m(), m.reach(), [h.p, hold])).items()
                       if k.startswith("fork")}
            self.assertEqual(sorted(planner), ["fork_stand", "fork_standing"])
            pc = np.array([v[1][:3] for v in planner.values()])
            pr = np.array([rotation(v[1]) for v in planner.values()])
            ph = np.array([np.asarray(v[0]) / 2 for v in planner.values()])
            ours = m.boxes()
            keep = [i for i, n in enumerate(ours[3]) if n.startswith("fork")]
            ours = (ours[0][keep], ours[1][keep], ours[2][keep])
            g = np.stack(np.meshgrid(np.arange(0.35, 0.80, 0.015), np.arange(-0.25, 0.30, 0.015),
                                     np.arange(0.40, 0.80, 0.015), indexing="ij"), -1).reshape(-1, 3)
            free = g[sphere_box_clearance(g[:, None], np.zeros(1), pc, pr, ph)[:, 0].min(axis=1) >= 0]
            self.assertGreater(len(free), 1000)
            up = m.tilt_axis_in_tool                                      # the tool turned so the cup stands upright
            ax = np.cross(up, [0.0, 0.0, 1.0])
            upright = rodrigues(ax / np.linalg.norm(ax) * math.acos(float(np.clip(up[2], -1, 1))))
            sp = np.asarray(m.spheres(None, True))
            for yaw in np.radians(np.arange(0, 360, 30)):
                R = rodrigues(np.array([0.0, 0.0, yaw])) @ upright
                cup = free[:, None] + (sp[:, :3] @ R.T)[None]
                worst = float(sphere_box_clearance(cup, sp[:, 3], *ours).min())
                self.assertGreaterEqual(worst, -1e-9, "the cup %.0f mm into the stand, turned %.0f deg" % (
                    -1000 * worst, math.degrees(yaw)))
            for p in (hold, h.p + [0.0, 0.0, 0.12]):                      # (a way down from the hold)
                self.assertGreaterEqual(float(sphere_box_clearance(p[None, None], np.zeros(1), pc, pr, ph).min()), 0.0)
        finally:
            for k, v in old.items():
                feeding_config._set(cfg, k, v)
            f.unlink(missing_ok=True)

    def test_the_grown_stand_leaves_the_tool_where_it_is_outside(self):
        """A carried cup already near the stand (the move's start inside the grown box): the box grown only as far as
        leaves the tool outside -- a planner refusing every start would leave the cup held with no way down."""
        import json
        from rammp_feeding.config import state_dir
        from rammp_drinking.mug import stand_obstacles
        f = state_dir() / "utensil_state.json"
        try:
            f.write_text(json.dumps(dict(holding=False, stand=dict(
                centre=[0.6, 0.0, 0.27], long_axis=[0.0, 1.0, 0.0], size_m=[0.031, 0.058], depth_m=0.046))))
            plain = {o["name"]: o for o in stand_obstacles()}
            near = np.array([0.6, 0.12, 0.45])                            # 0.12 m from the column's centre
            grown = {o["name"]: o for o in stand_obstacles((0.15, 0.2, 0.05), [near])}
            col = grown["fork_standing"]
            self.assertLess(col["dims"][1] / 2, 0.12)                     # the start left outside ...
            self.assertGreater(col["dims"][1], plain["fork_standing"]["dims"][1])          # ... grown as far as it can
            self.assertAlmostEqual(col["dims"][2], plain["fork_standing"]["dims"][2] + 0.25)
            far = {o["name"]: o for o in stand_obstacles((0.15, 0.2, 0.05), [np.array([0.0, 0.5, 0.45])])}
            self.assertAlmostEqual(far["fork_standing"]["dims"][0], plain["fork_standing"]["dims"][0] + 0.30)
        finally:
            f.unlink(missing_ok=True)

    def test_the_grown_column_takes_in_the_arm_at_drink_deliver(self):
        """Snorlax 2026-12-07 15:34 (its record, replayed): the swing to drink_deliver's pose IK_FAIL at the goal. The
        arm's shape that reached that pose the night before (joints [60.3, -56.5, 162.2, -89.4, 60.7, -113.1, 28.1]):
        its wrist's spheres (cuRobo's, buffered) clear the plain stand but sit inside the fork column grown by the cup's
        reach, as the planner pads it (0.02) -- the arm, not only the cup, kept out of a grown box (actions.carry)."""
        import json
        from planner_world import from_file, rotation
        from rammp_feeding import config as feeding_config
        from rammp_feeding.config import state_dir
        from rammp_feeding.geometry import sphere_box_clearance
        f = state_dir() / "utensil_state.json"
        snorlax = {"drinking.mug.radius_m": 0.0445, "drinking.mug.height_m": 0.226,
                   "drinking.mug.handle_centre_above_bottom_m": 0.15, "drinking.mug.handle_to_axis_m": [0.0, -0.0853, 0.0],
                   "drinking.stand.fork_above_rim_m": 0.2, "drinking.stand.fork_radius_m": 0.012,
                   "drinking.stand.padding_m": 0.0}
        old = {k: cfg.get(k, None) for k in snorlax}
        h = Handle(np.array([0.5077, 0.4648, 0.2657]), np.array([[0.0, 0.024499, -0.9997], [0.0, 0.9997, 0.024499],
                                                                 [1.0, 0.0, 0.0]]))
        hold = np.array([0.18, 0.35, 0.65])                               # (drink_hold's tool on Snorlax)
        wrist = np.array([[0.283, 0.2452, 0.6222, 0.065], [0.3553, 0.22, 0.659, 0.065],       # spherical_wrist_1
                          [0.3732, 0.2137, 0.6679, 0.06], [0.3131, 0.1536, 0.6679, 0.06],     # spherical_wrist_2
                          [0.2666, 0.1069, 0.6677, 0.05], [0.2948, 0.0716, 0.6677, 0.041]])   # bracelet

        def clearance(w):
            boxes = {k: v for k, v in from_file(w).items() if k.startswith("fork")}
            c = np.array([v[1][:3] for v in boxes.values()])
            r = np.array([rotation(v[1]) for v in boxes.values()])
            half = np.array([np.asarray(v[0]) / 2 + 0.02 for v in boxes.values()])
            return float(sphere_box_clearance(wrist[None, :, :3], wrist[:, 3], c, r, half).min())
        try:
            for k, v in snorlax.items():
                feeding_config._set(cfg, k, v)
            f.write_text(json.dumps(dict(holding=False, stand=dict(
                centre=[0.572, 0.150, 0.2908], long_axis=[0.00064, 1.0, 0.0], size_m=[0.0311, 0.0578], depth_m=0.046))))
            m = Mug(h, 0.168)
            self.assertGreater(clearance(world(0.168, None, m.hang_m())), 0.1)                     # plain: far off
            self.assertLess(clearance(world(0.168, None, m.hang_m(), m.reach(), [h.p, hold])), -0.03)   # grown: in
        finally:
            for k, v in old.items():
                feeding_config._set(cfg, k, v)
            f.unlink(missing_ok=True)

    def test_the_pushed_world_lists_the_planner_layers_it_names(self):
        h = Handle(np.array([0.4, 0.0, 0.06]), nominal().R)
        old = cfg.get("planner.base_layers", None)
        floor = "/config/robot/curobo/layer_mebot_floor.yaml"
        try:
            config.feeding_config._set(cfg, "planner.base_layers", [])
            self.assertNotIn("layers", world(0.01, h, 0.03))                          # []: none listed
            config.feeding_config._set(cfg, "planner.base_layers", [floor])
            self.assertEqual(world(0.01, h, 0.03)["layers"], [floor])
            self.assertEqual(world(None, None, 0.0)["layers"], [floor])               # (the carry's world too)
        finally:
            config.feeding_config._set(cfg, "planner.base_layers", old)


class WorldVia(unittest.TestCase):
    """rammp_feeding's planner.world_via for drinking's worlds (rammp-deployments #271): the default is update_scene
    (config/drinking.yaml); file writes the world file as before; by update_scene the reach's world (the table, the cup, the user) and the sip's carry (the table raised by
    the cup's hang, the user) reach the planner as the same boxes, names drinking_ but the pedestal (RAMMP-CuRobo
    2.1's conversions and padding: rammp_feeding's tests/planner_world.py); the user's boxes go with the next push once
    the mouth is dropped; a refused push is still reset."""

    def setUp(self):
        from rammp_feeding.scene import measured_mouth
        self.h = Handle(np.array([0.4, 0.0, 0.06]), nominal().R)
        measured_mouth(np.array([-0.3, 0.3, 0.45]), np.array([0.3, -1.0, 0.0]))
        self.old = cfg.get("planner.world_via", "update_scene")

    def tearDown(self):
        from rammp_feeding.scene import measured_mouth
        measured_mouth(None)
        config.feeding_config._set(cfg, "planner.world_via", self.old)

    def pushed(self, w, via):
        """What the planner was given for w: (the file as written, or the boxes sent), and world_pushed."""
        from rammp_drinking.mug import push
        config.feeding_config._set(cfg, "planner.world_via", via)
        got = []
        robot = types.SimpleNamespace(world_pushed=False, set_world=lambda path: got.append(
            Path(str(cfg.planner.world_file)).read_text()), set_obstacles=lambda boxes: got.append([dict(b) for b in boxes]))
        push(robot, w)
        return got[0], robot.world_pushed

    def test_the_default_is_update_scene_and_file_writes_the_file_as_before(self):
        import yaml
        self.assertEqual(cfg.planner.world_via, "update_scene")
        w = world(0.01, self.h, 0.03)
        text, pushed = self.pushed(w, "file")
        self.assertEqual((text, pushed), (yaml.safe_dump(w), True))

    def test_the_reach_and_the_sip_reach_the_planner_the_same_either_way(self):
        import yaml
        from planner_world import from_file, from_update_scene, rotation
        sip = Mug(self.h, 0.01)
        for w in (world(0.01, self.h, float(cfg.drinking.min_tcp_above_table_m)),   # Gripper.push_world: the reach
                  world(0.01, None, sip.hang_m())):                                  # Mug.push_world: the carry, the sip
            names = [o["name"] for o in w["obstacles"]]
            self.assertIn("user_head", names)
            f = from_file(yaml.safe_load(self.pushed(w, "file")[0]))
            boxes, pushed = self.pushed(w, "update_scene")
            self.assertTrue(pushed)
            u = from_update_scene(boxes)
            self.assertEqual(sorted(u), sorted(n if n == "pedestal" else "drinking_" + n for n in f))
            for n, (dims, pose) in f.items():
                d2, p2 = u[n if n == "pedestal" else "drinking_" + n]
                self.assertEqual(dims, d2, n)
                self.assertEqual(pose[:3], p2[:3], n)
                np.testing.assert_allclose(rotation(pose), rotation(p2), atol=1e-12, err_msg=n)
        self.assertIn("drinking_cup", from_update_scene(self.pushed(world(0.01, self.h, 0.0), "update_scene")[0]))

    def test_the_users_boxes_go_with_the_next_push(self):
        from rammp_feeding.scene import measured_mouth
        first = [b["name"] for b in self.pushed(world(0.01, None, 0.0), "update_scene")[0]]
        measured_mouth(None)
        after = [b["name"] for b in self.pushed(world(0.01, None, 0.0), "update_scene")[0]]
        self.assertEqual((first, after), (["pedestal", "drinking_table", "drinking_user_head", "drinking_user_torso"],
                                          ["pedestal", "drinking_table"]))

    def test_a_refused_push_is_still_reset(self):
        from rammp_drinking.mug import push
        from rammp_feeding import scene
        from rammp_feeding.ros import RobotError
        config.feeding_config._set(cfg, "planner.world_via", "update_scene")
        resets = []

        def refuse(boxes):
            raise RobotError("the planner refused the obstacles: stub")
        robot = types.SimpleNamespace(world_pushed=False, set_obstacles=refuse, reset_world=lambda: resets.append(1))
        with self.assertRaises(RobotError):
            push(robot, world(0.01, self.h, 0.0))
        self.assertTrue(robot.world_pushed)
        scene.restore_world(robot)                      # (the engine's and the CLI's finally)
        self.assertEqual((resets, robot.world_pushed), ([1], False))


class Session(unittest.TestCase):
    def test_saved_and_cleared(self):
        config.save_session(dict(holding=True))
        self.assertTrue(config.session()["holding"])
        config.save_session({})
        self.assertEqual(config.session(), {})

    def test_measured(self):
        self.assertEqual(config.unmeasured(), [])
        for n in cfg.drinking.poses:
            self.assertTrue(config.captured(n))
        self.assertEqual(config.uncaptured(), [])

    def test_an_uncaptured_pose_is_named(self):
        p = config.state_dir() / "drink_gaze.json"
        kept = p.read_text()
        p.unlink()
        try:
            self.assertEqual(config.uncaptured(), ["drink_gaze"])
            self.assertTrue(any("not yet captured (rammp-drink capture): drink_gaze" in line
                                for _, line in config.state_report()))
        finally:
            p.write_text(kept)
        self.assertEqual(config.uncaptured(), [])


class UpFirst(unittest.TestCase):
    """put_down_drink after a Stop mid-lift or mid-set-down (the 2026-12-07 Stop campaign: "over where the cup stood"
    refused, "start collides with table (7 mm)" and "(41 mm)", the cup left held): straight up to the lift's top."""

    class _Arm:
        def __init__(self, T):
            self.T, self.moves = np.asarray(T, float), []

        def tool(self):
            return self.T, np.eye(3)

        def straight(self, T, R, v, label, **kw):
            self.moves.append((np.asarray(T, float), label, kw))

    P = {"lifted": (np.array([0.55, 0.35, 0.20]), np.eye(3))}

    def test_under_the_lifts_top_goes_straight_up(self):
        from rammp_drinking.actions import up_to_lifted
        for below in (0.007, 0.041):
            arm = self._Arm([0.551, 0.349, 0.20 - below])
            self.assertTrue(up_to_lifted(arm, self.P))
            (T, _, kw), = arm.moves
            np.testing.assert_allclose(T, self.P["lifted"][0])
            self.assertTrue(kw["carrying"])
            self.assertEqual(kw["inside"], ("table",))

    def test_at_the_top_or_elsewhere_nothing_moves(self):
        from rammp_drinking.actions import up_to_lifted
        for T in ([0.55, 0.35, 0.20], [0.55, 0.35, 0.25], [0.50, 0.35, 0.15]):
            arm = self._Arm(T)
            self.assertFalse(up_to_lifted(arm, self.P))
            self.assertEqual(arm.moves, [])


class ByHold(unittest.TestCase):
    """put_down_drink after a Stop mid "back to drink_deliver" (the 2026-12-07 Stop campaign: the plan over where the
    cup stood took the cup 18-49 mm into the fork's stand, refused): by drink_hold, then back the way the pick came."""

    class _Arm:
        held = None

        def __init__(self, retrace_ok=True):
            self.moves, self.retrace_ok = [], retrace_ok

        def travel(self, goal, label, **kw):
            self.moves.append(("travel", label))

        def retrace(self, way, label):
            self.moves.append(("retrace", label))
            return self.retrace_ok

    def _run(self, s, retrace_ok=True):
        from unittest import mock
        from rammp_drinking import actions
        arm = self._Arm(retrace_ok)
        with mock.patch.object(actions, "captured", lambda name: [0.0] * 7):
            ok = actions.by_hold(arm, s, [0.1] * 7, actions.PlanError("within -48 mm of fork_standing"))
        return ok, arm.moves

    def test_by_drink_hold_then_back_the_way_the_pick_came(self):
        ok, moves = self._run({"to_hold": [[[0.0] * 7], [0.1]]})
        self.assertTrue(ok)
        self.assertEqual(moves, [("travel", "to drink_hold"), ("retrace", "over where the cup stood")])

    def test_planned_from_drink_hold_when_the_way_back_is_refused(self):
        ok, moves = self._run({"to_hold": [[[0.0] * 7], [0.1]]}, retrace_ok=False)
        self.assertTrue(ok)
        self.assertEqual(moves[-1], ("travel", "over where the cup stood"))

    def test_no_way_kept_nothing_moves(self):
        ok, moves = self._run({})
        self.assertFalse(ok)
        self.assertEqual(moves, [])


class NotTheHandle(unittest.TestCase):
    """Snorlax: the fork's stand is blue like the cup's handle, on the same table -- a mask on it is passed over."""

    def test_a_mask_on_the_fork_stand_is_not_the_handle(self):
        import json
        from rammp_drinking import handle
        p = config.state_dir() / "utensil_state.json"
        kept = p.read_text() if p.exists() else None
        p.write_text(json.dumps(dict(holding=False, stand=dict(centre=[0.61, 0.05, 0.27], long_axis=[0.17, 0.98, 0.0],
                                                               size_m=[0.031, 0.058], depth_m=0.046))))
        try:
            pts = np.random.default_rng(3).normal([0.62, 0.06, 0.27], 0.01, (200, 3))
            self.assertIn("the stand, not the handle", handle.not_the_handle(pts, "blue handle"))
            self.assertEqual(handle.not_the_handle(pts + [0.0, 0.25, 0.0], "blue handle"), "")
        finally:
            p.write_text(kept) if kept is not None else p.unlink()
        self.assertEqual(handle.not_the_handle(pts, "blue handle"), "" if kept is None else
                         handle.not_the_handle(pts, "blue handle"))

    def test_no_stand_known_no_check(self):
        from rammp_drinking import handle
        p = config.state_dir() / "utensil_state.json"
        if p.exists():
            self.skipTest("the test site has a fork state")
        self.assertIsNone(handle.fork_stand_xy())
        self.assertEqual(handle.not_the_handle(np.zeros((10, 3))), "")


ENGINE_PY = Path(__file__).resolve().parents[1] / "rammp_drinking" / "engine.py"


@dataclass
class _Action:
    action_id: str
    label: str
    params_schema: dict = field(default_factory=dict)
    sticky_followup: bool = False
    perception_classes: list = field(default_factory=list)


class _ActionAvailability:
    def __init__(self, action_id, available, reason=""):
        self.action_id, self.available, self.reason = action_id, available, reason


class _Cancelled(Exception):
    """capability_engine's Cancelled (a write's answer not awaited once the action is cancelled)."""


def _load_drinking():
    """Drinking's availability()/_write_holding()/_write_put_down(), with only the actions/perception_classes
    class-level assigns, loaded through `ast` (engine.py imports capability_engine/capability_ui/
    rammp_orchestrator_interfaces at module level -- ROS packages not installed in this offline-CI
    environment)."""
    tree = ast.parse(ENGINE_PY.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Drinking")
    cls.bases = []
    methods = {"availability", "_availability_main", "_panels", "_write_holding", "_write_put_down", "_sync_held",
               "_holding"}
    keep_assigns = {"actions", "perception_classes", "display_name", "required_resources"}
    cls.body = [n for n in cls.body
                if (isinstance(n, ast.FunctionDef) and n.name in methods)
                or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in keep_assigns)]
    scope = {"Action": _Action, "ActionAvailability": _ActionAvailability, "Cancelled": _Cancelled, "config": config,
             "log": __import__("logging").getLogger("rammp")}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(ENGINE_PY), "exec"), scope)
    return scope["Drinking"]


def _node(instance_id="cup_1"):
    cls = _load_drinking()
    node = cls.__new__(cls)
    node.instance_id = instance_id
    node.mock = False
    node._said_holding = None
    return node


class Availability(unittest.TestCase):
    """rammp-drinking#6: pick_up_drink/drink need the gripper empty; give_sip/put_down_drink need it holding a
    drink (this engine's own perception_classes), gated behind world_state_checking_bypass (default True)."""

    def setUp(self):
        self.node = _node()

    def test_bypass_defaults_true_and_reports_everything_available(self):
        got = self.node.availability("cup_1", {})
        self.assertEqual({a.action_id for a in got}, {"pick_up_drink", "give_sip", "put_down_drink", "drink"})
        self.assertTrue(all(a.available for a in got))

    def test_an_empty_gripper_allows_pick_up_and_drink_refuses_sip_and_put_down(self):
        world_state = {"world_state_checking_bypass": False, "gripper": {}}
        got = {a.action_id: a for a in self.node.availability("cup_1", world_state)}
        self.assertTrue(got["pick_up_drink"].available)
        self.assertTrue(got["drink"].available)
        self.assertFalse(got["give_sip"].available)
        self.assertFalse(got["put_down_drink"].available)

    def test_holding_the_cup_allows_sip_and_put_down_refuses_pick_up_and_drink(self):
        world_state = {"world_state_checking_bypass": False, "gripper": {"holding": "cup_1"},
                       "objects": {"cup_1": {"perception_class": "mug"}}}
        got = {a.action_id: a for a in self.node.availability("cup_1", world_state)}
        self.assertFalse(got["pick_up_drink"].available)
        self.assertFalse(got["drink"].available)
        self.assertTrue(got["give_sip"].available)
        self.assertTrue(got["put_down_drink"].available)

    def test_holding_something_else_refuses_sip_and_put_down(self):
        world_state = {"world_state_checking_bypass": False, "gripper": {"holding": "plate_1"},
                       "objects": {"plate_1": {"perception_class": "plate"}}}
        got = {a.action_id: a for a in self.node.availability("cup_1", world_state)}
        self.assertFalse(got["give_sip"].available)
        self.assertFalse(got["put_down_drink"].available)
        self.assertIn("not a drink", got["give_sip"].reason)


class WorldStateWrites(unittest.TestCase):
    """rammp-drinking#6: a successful pick_up_drink writes gripper.holding to the tapped instance; a successful
    put_down_drink clears it. Both are skipped when the underlying action result says it didn't happen."""

    def setUp(self):
        self.node = _node()
        self.writes = []
        self.ctx = types.SimpleNamespace(write_world_state=lambda **kw: self.writes.append(kw))

    def test_write_holding_records_the_instance_id_once_picked_up(self):
        self.node._write_holding(self.ctx, {"holding": True})
        self.assertEqual(self.writes, [{"gripper": {"holding": "cup_1"}}])

    def test_write_holding_is_skipped_when_not_holding(self):
        self.node._write_holding(self.ctx, {"holding": False})
        self.assertEqual(self.writes, [])

    def test_write_holding_is_skipped_without_a_tapped_instance(self):
        self.node.instance_id = ""
        self.node._write_holding(self.ctx, {"holding": True})
        self.assertEqual(self.writes, [])

    def test_write_put_down_clears_the_gripper(self):
        self.node._write_put_down(self.ctx, {"put_down": True})
        self.assertEqual(self.writes, [{"gripper": {"holding": None}}])

    def test_write_put_down_is_skipped_when_not_put_down(self):
        self.node._write_put_down(self.ctx, {"put_down": False})
        self.assertEqual(self.writes, [])


class WorldStateSync(unittest.TestCase):
    """gripper.holding kept as the session has it when an action ends otherwise than by success: written once, for
    this run's own change only (_sync_held, from every step and as execute ends)."""

    def setUp(self):
        from unittest import mock
        self.node = _node()
        self.writes = []
        self.ctx = types.SimpleNamespace(write_world_state=lambda **kw: self.writes.append(kw))
        self.held = {}
        patcher = mock.patch.object(config, "session", lambda: self.held)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_put_down_that_failed_after_letting_go_says_empty(self):
        self.node._said_holding, self.held = True, {}
        self.node._sync_held(self.ctx)
        self.node._sync_held(self.ctx)                               # (the next call: nothing new to say)
        self.assertEqual(self.writes, [{"gripper": {"holding": None}}])

    def test_a_pick_stopped_after_the_hold_says_held(self):
        self.node._said_holding, self.held = False, {"holding": True}
        self.node._sync_held(self.ctx)
        self.assertEqual(self.writes, [{"gripper": {"holding": "cup_1"}}])

    def test_no_change_no_write(self):
        self.node._said_holding, self.held = False, {"handle": {}}
        self.node._sync_held(self.ctx)
        self.node._said_holding, self.held = True, {"holding": True}
        self.node._sync_held(self.ctx)
        self.assertEqual(self.writes, [])

    def test_outside_a_run_nothing_is_written(self):
        self.held = {"holding": True}                                # (_said_holding None: no run started)
        self.node._sync_held(self.ctx)
        self.assertEqual(self.writes, [])

    def test_held_without_a_tapped_cup_is_not_written(self):
        self.node.instance_id, self.node._said_holding, self.held = "", False, {"holding": True}
        self.node._sync_held(self.ctx)
        self.assertEqual(self.writes, [])

    def test_the_success_write_is_not_repeated(self):
        self.node._said_holding, self.held = False, {"holding": True}
        self.node._write_holding(self.ctx, {"holding": True})
        self.node._sync_held(self.ctx)
        self.assertEqual(self.writes, [{"gripper": {"holding": "cup_1"}}])

    def test_a_cancelled_write_is_logged_not_raised(self):
        def cancelled(**kw):
            self.writes.append(kw)
            raise _Cancelled()
        self.ctx.write_world_state = cancelled
        self.node._said_holding, self.held = True, {}
        with self.assertLogs("rammp", "WARNING"):
            self.node._sync_held(self.ctx)
        self.assertEqual(self.writes, [{"gripper": {"holding": None}}])


class UiText(unittest.TestCase):
    """The panels' five lines (rammp_drinking.ui_text, 0.2.25): what happened, Source (a fixed list, from where the
    error was raised), During (the step, nothing moved, the cup held, near the face), Details (the key numbers), what
    to do. Every code the engine can return; the raw message whole in the log, the event and the result's payload."""

    # every code (engine.CODES, execute's own, the refusals, "exception": a bug), with a raw message as the engine
    # writes it (from the 2026-12-08 robot runs where there is one)
    SAMPLES = {
        "not_set_up": ("no /state/drink_hold.json -- pose the arm and rammp-drink capture drink_hold (docs/porting.md)",
                       False),
        "no_session_token": ("no session token in the goal: the screen would not show this drink; press Start again",
                             False),
        "unknown_action": ("unknown action: sip_twice", False),
        "already_holding": ("the gripper already holds the cup", False),
        "not_holding": ("the gripper holds no cup", False),
        "fork_held": ("REFUSED, nothing moved: the gripper holds the fork (utensil_state.json) -- put it back first",
                      False),
        "cup_not_found": ("SAM3 found no handle (blue handle, blue cup handle, blue mug handle, cup handle, mug "
                          "handle)", True),
        "cup_placement": ("the cup cannot be lifted where it stands (lift: cuRobo found no collision-free path) -- "
                          "nothing near the cup moved. Move the cup about 5 cm toward the arm.", True),
        "pickup_failed": ("not seated: the fingers stopped at 0.70 (seated is 0.49-0.545): on a flank of the handle, "
                          "off its middle (opening 2/3) -- not seated in the handle (flank) -- closed again and backed "
                          "out, not lifted", True),
        "delivery_failed": ("the sip STOPPED: 6.0 N on the tool (at most 5.0) -- taking the cup back", True),
        "presentation_refused": ("no mouth seen at drink_deliver in 10 s", True),
        "putdown_failed": ("lower STOPPED: 7.1 N up the way down, 31 mm above where it stood -- something under or "
                           "beside the cup", True),
        "move_failed": ("to home: the arm driver ended it (-11 CONTACT_STOP) -- its own contact stop tripped", True),
        "robot_unavailable": ("the planner (/curobo/plan) is not up", True),
        "exception": ("'NoneType' object has no attribute 'xyz'", True),
    }
    STAGES = {"cup_not_found": "find", "pickup_failed": "grasp", "delivery_failed": "sip", "putdown_failed": "place",
              "presentation_refused": "look", "move_failed": "home"}

    def setUp(self):
        from rammp_drinking import ui_text
        self.T = ui_text

    def check(self, code, text, held=False, near=False, moved=True):
        lines = text.split("\n")
        self.assertEqual(len(lines), 5, (code, text))
        happened, source, during, details, todo = lines
        self.assertTrue(happened.endswith((".", "?")) and len(happened) > 5, (code, happened))
        self.assertTrue(source.startswith("Source: "), (code, source))
        self.assertIn(source[len("Source: "):], set(self.T.SOURCES.values()), (code, source))
        self.assertTrue(during.startswith("During: "), (code, during))
        self.assertTrue(details.startswith("Details: ") and len(details) > 9, (code, details))
        self.assertTrue(todo.endswith((".", "?")) and len(todo) > 5, (code, todo))
        self.assertNotIn(" -- ", details, code)
        if held:
            self.assertIn(self.T.HELD, during, code)                      # (safety: always said)
        if near:
            self.assertIn("near your face", during, code)
        if not moved:
            self.assertIn("Nothing moved.", during, code)

    def test_every_code_has_the_five_lines(self):
        import ast as _ast
        src = ENGINE_PY.read_text()
        codes = {c for c, _ in eval(compile(_ast.Expression(next(
            n.value for n in _ast.parse(src).body if isinstance(n, _ast.Assign) and getattr(n.targets[0], "id", "")
            == "CODES")), "CODES", "eval")).values()}
        codes |= set(re.findall(r'EngineError\(\s*"([a-z_]+)"', src)) | set(re.findall(r'code, recoverable = "([a-z_]+)"',
                                                                                      src))
        self.assertEqual(codes - set(self.SAMPLES), set(), "a code the engine returns without a sample here")
        self.assertEqual(set(self.T.WORDS) - set(self.SAMPLES), set())
        for code, (raw, moved) in self.SAMPLES.items():
            error = AttributeError(raw) if code == "exception" else None
            for held, near in ((False, None), (True, True), (True, False)):
                if held and not moved:
                    continue
                text = self.T.failure(code, raw, held=held, moved=moved, near_user=near,
                                      stage=self.STAGES.get(code, "starting" if not moved else "grasp"), error=error)
                self.check(code, text, held=held, near=bool(near), moved=moved)
            self.check(code, self.T.pick_retry(code, raw, tries=3, stage="grasp"))
            self.check(code, self.T.unexpected(RuntimeError(raw), held=True, near_user=True, stage="sip"), held=True,
                       near=True)

    def test_the_source_comes_from_where_it_was_raised(self):
        from rammp_drinking import actions
        from rammp_feeding.arm import MoveError, PlanError
        self.assertEqual(self.T.source_of("pickup_failed", self.T.at("gripper", MoveError)("anything")), "gripper")
        self.assertEqual(self.T.source_of("delivery_failed", PlanError("x")), "planner")
        self.assertEqual(self.T.source_of("pickup_failed", actions.CupLost("x")), "gripper")
        self.assertEqual(self.T.source_of("fork_held"), "held_record")
        self.assertEqual(self.T.source_of("move_failed", RuntimeError("cuRobo IK_FAIL")), "unknown")
        try:
            try:
                raise self.T.at("force_guard", MoveError)("the sip STOPPED")
            except MoveError as e:
                raise MoveError("the sip STOPPED; then taking it back: x") from e
        except MoveError as wrapped:
            self.assertEqual(self.T.source_of("delivery_failed", wrapped), "force_guard")

    def test_the_trial_messages(self):
        """2026-12-08 trial 21: the three pick-up retries as the panel now says them."""
        raw = "missed the handle: the fingers opened fully (0.00) -- closed again and backed out"
        from rammp_feeding.arm import MoveError
        lines = self.T.pick_retry("pickup_failed", raw, tries=1, stage="grasp",
                                  error=self.T.at("gripper", MoveError)(raw)).split("\n")
        self.assertEqual(lines[0], "I missed the cup handle.")
        self.assertEqual(lines[1], "Source: gripper")
        self.assertIn("fingers at 0.00", lines[3])
        self.assertEqual(lines[4], self.T.PICK_AGAIN)
        raw = ("in front of the handle is out of the arm's reach: no arm shape keeps 8 deg from every joint limit from "
               "above the handle down, in and up (23 shapes; the best none) -- Move the cup nearer the front of the arm.")
        lines = self.T.pick_retry("pickup_failed", raw, stage="grasp",
                                  error=self.T.at("engine_check", MoveError)(raw)).split("\n")
        self.assertEqual(lines[1], "Source: drinking engine check")
        self.assertIn("no arm shape keeps 8 deg from every joint limit", lines[3])
        raw = ("not seated in the handle (flank): the fingers stopped at 0.70 (seated is 0.49-0.545): on a flank of the "
               "handle, off its middle (opening 2/3) -- closed again and backed out, not lifted")
        lines = self.T.failure("pickup_failed", raw, stage="grasp").split("\n")
        self.assertEqual(lines[0], "The fingers caught the side of the cup handle.")
        self.assertIn("fingers at 0.70 (seated is 0.49-0.545)", lines[3])

    def test_the_cup_lost_says_where_to_look(self):
        raw = ("before the set-down: the fingers are at 0.0200, held at 0.7400 after the pick (at most 0.05 off, "
               "drinking.grasp.held_check.tol): the cup is not held -- the put-down REFUSED, nothing moved")
        lines = self.T.failure("putdown_failed", raw, held=False, stage="place").split("\n")
        self.assertIn("slipped", lines[0])
        self.assertEqual(lines[4], self.T.CHECK_CUP)
        self.assertIn("setting drinking.grasp.held_check.tol", lines[3])

    def test_the_cup_still_held_is_said(self):
        lines = self.T.failure("delivery_failed", "to drink_deliver: something odd", held=True, stage="swing",
                               near_user=True).split("\n")
        self.assertIn(self.T.HELD, lines[2])
        self.assertIn("near your face", lines[2])
        self.assertEqual(lines[4], self.T.CUP_HELD_NEAR)

    def test_a_refusal_says_nothing_moved(self):
        lines = self.T.failure("fork_held", self.SAMPLES["fork_held"][0], moved=False, stage="starting").split("\n")
        self.assertEqual(lines[0], "The arm is holding the fork.")
        self.assertEqual(lines[1], "Source: held-object record")
        self.assertEqual(lines[2], "During: starting. Nothing moved.")
        self.assertIn("record utensil_state.json", lines[3])

    def test_stopped_note(self):
        note = self.T.stopped_note(True, near_user=True, stage="sip")
        lines = ("Stopped. The arm is holding still where it was. " + note).strip().split("\n")
        self.assertEqual(len(lines), 5, lines)
        self.assertEqual(lines[1], "Source: Stop button (on the screen)")
        self.assertIn("near your face", lines[2])
        self.assertIn(self.T.HELD, lines[2])
        self.assertEqual(lines[4], self.T.CUP_HELD_NEAR)

    def test_the_failed_sip_question(self):
        lines = self.T.sip_choice("failed", "the sip STOPPED: 6.0 N on the tool (at most 5.0) -- taking the cup back",
                                  source="force_guard", stage="sip").split("\n")
        self.assertEqual(len(lines), 5, lines)
        self.assertEqual(lines[1], "Source: force guard (/ee_state observer)")
        self.assertIn(self.T.HELD, lines[2])
        self.assertIn("force 6.0 N", lines[3])
        self.assertTrue(lines[4].endswith("?"))

    def test_done(self):
        self.assertIn("in the gripper", self.T.done("pick_up_drink", {"holding": True}))
        self.assertIn("No open mouth", self.T.done("give_sip", {"sip_given": False, "declined": True}))
        self.assertIn("back on the table", self.T.done("put_down_drink", {"put_down": True}))
        self.assertTrue(self.T.done("drink", {"sip_given": True, "put_down": True}).startswith("Done. The cup is back"))
        self.assertIn("no sip", self.T.done("drink", {"sip_given": False, "declined": True, "put_down": True}))


class _Base:
    """CapabilityEngine's part __init__ uses: declare_parameter's value is its default, a publisher is nothing."""

    def __init__(self, engine_id):
        self.engine_id = engine_id

    def declare_parameter(self, name, default):
        return types.SimpleNamespace(value=default)

    def create_publisher(self, *args):
        return None


class Node(unittest.TestCase):
    """The engine's node as the orchestrator sees it: both resources it commands, and rammp_feeding's reply retry
    installed as feeding's own node installs it (after the logging, from the loaded configuration)."""

    def test_the_arm_and_the_gripper_are_declared(self):
        self.assertEqual(_load_drinking().required_resources, ["arm", "gripper"])

    def test_the_reply_retry_is_installed_after_the_logging(self):
        from unittest import mock

        from rammp_drinking.config import PARAMS
        from rammp_feeding import record, reply_retry
        tree = ast.parse(ENGINE_PY.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Drinking")
        cls.bases = [ast.Name(id="_Base", ctx=ast.Load())]
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
        scope = {"_Base": _Base, "config": config, "PARAMS": PARAMS, "apply_parameters": lambda values: None,
                 "log": __import__("logging").getLogger("rammp")}   # (the test site's settings kept as they are)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(ENGINE_PY), "exec"),
             scope)
        calls = []
        std_msgs = types.ModuleType("std_msgs.msg")
        std_msgs.Empty = object
        with mock.patch.object(record, "setup_logging", lambda: calls.append("logging")), \
                mock.patch.object(reply_retry, "install_from", lambda c: calls.append(("retry", c))), \
                mock.patch.dict("sys.modules", {"std_msgs": types.ModuleType("std_msgs"), "std_msgs.msg": std_msgs}):
            scope["Drinking"]()
        self.assertEqual(calls, ["logging", ("retry", config.cfg)])
        self.assertTrue(config.cfg.get("node.reply_retry"))        # (on in rammp_feeding's defaults, not off here)


if __name__ == "__main__":
    unittest.main()
