"""Offline Pose & Task-Chain Certifier for RAMMP drinking (flatbot, gen_1_5, dojo).

Reuses rammp_feeding.certify's exact URDF kinematics (arm_tool_frame: 0.134 m on flatbot sensor_puck, 0.120 m on dojo),
cuRobo robot.yaml collision spheres (including wrist OAK-D Pro), and MEBot static layers to synthesize and certify:
  1. drink_gaze    -- wrist camera looking at the cup's handle, clear of MEBot/table/cup, margin >= 8 deg
  2. grasp_chain   -- above_pre (margin >= 8 deg) -> pre -> inside_bottom -> inside_top -> lifted (upright mug)
  3. drink_hold    -- cup held upright, clear of MEBot/table, margin >= 8 deg
  4. drink_deliver -- cup upright head-on in front of user's mouth + 3D perturbation sip approach

Run standalone:
  python3 -m rammp_drinking.certify --urdf ../rammp/tests/arm_flatbot.urdf \
      --curobo-dir ../rammp-deployments/december_2026/config/robots/flatbot/curobo \
      --out-dir tests/poses_flatbot
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rammp_feeding.certify import (
    Box,
    WorldCollider,
    _level_R,
    _seed_bank,
    homotopy,
    margin_deg,
    solve_best_ik,
)
from rammp_feeding.geometry import axis, rot, rpy_matrix
from rammp_feeding.kinematics import Chain


def _cfg_delivery(key: str, default: float) -> float:
    try:
        from rammp_drinking.config import D
        v = D().delivery.get(key, None)
        return default if v is None else float(v)
    except Exception:  # noqa: BLE001
        return default


@dataclass
class DrinkSpec:
    name: str = "flatbot"
    user_side: str = "-y"
    table_z: float = 0.229                                      # 29.5 in table above flatbot floor (-0.5207 m)
    table_x: tuple[float, float] = (0.50, 1.00)
    table_y: tuple[float, float] = (-0.60, 0.40)
    # Real Cup_Assembly_(1).stp standing on table; yaw = -20 deg so handle window faces flatbot's base (-X)
    # and straw points opposite the handle (-Y at pickup -> straight -X into user's mouth after -90 deg carry turn).
    cup_xy: tuple[float, float] = (0.62, -0.05)
    handle_face_dir: tuple[float, float] = (-0.9397, 0.3420)    # outward normal of handle hole (toward arm, yaw = -20 deg)
    mug_radius_m: float = 0.0445
    mug_height_m: float = 0.226
    mug_padding_m: float = 0.010
    handle_above_bottom_m: float = 0.150                        # centre of Universal Cup Holder v3 window (Z=95..205 mm)
    handle_to_axis_m: tuple[float, float, float] | float = (0.0, -0.0853, 0.0)   # cup axis beside handle in handle frame
    # Straw rotated +90 deg so it points parallel to +z_tool (wrist camera optical axis, same as feeding!):
    # x_tool=-0.0853 (cup on user's left, out of camera's view of face), y_tool=+0.0713, z_tool=+0.175 (forward along camera)
    tip_in_tool_m: tuple[float, float, float] = (-0.0853, 0.0713, 0.175)
    # Grasp offsets in handle frame (x up, y left-of-approach, z out toward camera)
    # Note: wrist camera depth measures the FRONT face of the 37 mm thick handle (X=-16 mm), so z_h = +0.008 puts
    # the 2F-85 fingertip pad centre (z_tool = +0.031 m) dead-centre inside the handle midplane (X_local ≈ 0 mm).
    pre_m: tuple[float, float, float] = (0.005, 0.0, 0.145)
    inside_bottom_m: tuple[float, float, float] = (0.005, 0.0, 0.048)            # outer bumps of Solid_Gripper_Tip dead-centre in hole
    inside_top_m: tuple[float, float, float] = (0.032, 0.0, 0.048)               # seated 1:1 in upper trapezoidal grooves (Z=190 mm)
    lifted_m: tuple[float, float, float] = (0.185, 0.0, 0.048)
    rise_m: float = 0.085
    # Seated user mouth
    mouth: tuple[float, float, float] = (-0.18, -0.28, 0.58)
    delivery_stop_m: float = field(default_factory=lambda: _cfg_delivery("stop_m", 0.15))
    delivery_aim_dz_m: float = field(default_factory=lambda: _cfg_delivery("aim_dz_m", -0.06))
    min_margin_deg: float = 8.0
    min_j6_abs_deg: float = 8.0
    world_padding_m: float = 0.02

    @property
    def y_sign(self) -> float:
        return -1.0 if self.user_side.strip().lower() in ("-y", "right", "right_of_arm") else 1.0

    def handle_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """(handle_p, handle_R) in arm_mount: x up, z out of handle face, y = z x x."""
        z = np.array([float(self.handle_face_dir[0]), float(self.handle_face_dir[1]), 0.0])
        z /= np.linalg.norm(z)
        x = np.array([0.0, 0.0, 1.0])
        y = np.cross(z, x)
        R = np.column_stack([x, y, z])
        cup_mid = np.array([self.cup_xy[0], self.cup_xy[1], self.table_z + self.handle_above_bottom_m])
        if isinstance(self.handle_to_axis_m, (tuple, list)):
            p = cup_mid - R @ np.asarray(self.handle_to_axis_m, float)
        else:
            p = cup_mid + z * float(self.handle_to_axis_m)
        return p, R

    def grasp_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """pre, above_pre, inside_bottom, inside_top, lifted tool poses matching rammp_drinking.handle.grasp_poses."""
        hp, hR = self.handle_frame()
        R_raw = hR @ rpy_matrix(math.pi, 0.0, math.pi / 2.0)
        # Level: roll = +90 deg (tool +y up), pitch = 0, yaw from R_raw's tool +z projected horizontally
        fwd = np.array([R_raw[0, 2], R_raw[1, 2], 0.0])
        R = _level_R(fwd, cam_up=True)
        pts = {
            "pre": hp + hR @ np.asarray(self.pre_m, float),
            "inside_bottom": hp + hR @ np.asarray(self.inside_bottom_m, float),
            "inside_top": hp + hR @ np.asarray(self.inside_top_m, float),
            "lifted": hp + hR @ np.asarray(self.lifted_m, float),
        }
        pts["above_pre"] = pts["pre"] + np.array([0.0, 0.0, self.rise_m])
        return {k: (v, R) for k, v in pts.items()}

    def mug_spheres(self) -> np.ndarray:
        """Cup collision spheres in tool frame (upright, matching rammp_drinking.mug.Mug)."""
        hp, hR = self.handle_frame()
        T_grasp, R_grasp = self.grasp_poses()["inside_top"]
        # Handle in tool frame at grasp
        p_h_t = R_grasp.T @ (hp - T_grasp)
        R_h_t = R_grasp.T @ hR
        if isinstance(self.handle_to_axis_m, (tuple, list)):
            a = p_h_t + R_h_t @ np.asarray(self.handle_to_axis_m, float)
        else:
            a = p_h_t - R_h_t[:, 2] * float(self.handle_to_axis_m)
        up = R_h_t[:, 0]
        bottom = a - up * self.handle_above_bottom_m
        r, ht, pad = self.mug_radius_m, self.mug_height_m, self.mug_padding_m
        n = max(2, int(math.ceil(ht / max(r, 1e-3))))
        return np.array([[*(bottom + up * (r + k * max(ht - 2 * r, 0.0) / (n - 1))), r + pad] for k in range(n)], float)


def _drink_boxes(spec: DrinkSpec, include_cup: bool = True) -> list[Box]:
    tx = [max(spec.table_x[0], 0.15), spec.table_x[1]]
    ty = list(spec.table_y)
    obs = [Box("table", np.array([sum(tx) / 2, sum(ty) / 2, spec.table_z - 0.025]),
               np.array([tx[1] - tx[0], ty[1] - ty[0], 0.05]))]
    if include_cup:
        obs.append(Box("cup", np.array([spec.cup_xy[0], spec.cup_xy[1], spec.table_z + spec.mug_height_m / 2]),
                       np.array([2 * spec.mug_radius_m, 2 * spec.mug_radius_m, spec.mug_height_m])))
    return obs


def _aim_R(target_vec: np.ndarray) -> np.ndarray:
    z = np.asarray(target_vec, float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-4:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def _drink_seeds(user_side: str) -> list[np.ndarray]:
    """Seed bank including high-elbow forward-reach seeds for flatbot (+30 deg mount)."""
    return [np.asarray(s, float) for s in _seed_bank(user_side)] + [
        np.array([0, 20, 0, 110, 0, -40, 90], float),
        np.array([-20, 30, 180, -100, 0, 60, -90], float),
        np.array([15, 25, 180, -110, 0, 50, -90], float),
        np.array([45, -75, 150, -130, 0, -10, 50], float),
        np.array([50, -80, 145, -120, 0, -20, 40], float),
    ]


def certify_drink_gaze(kin: Chain, collider: WorldCollider, spec: DrinkSpec) -> dict:
    hp, hR = spec.handle_frame()
    boxes = _drink_boxes(spec, include_cup=True)
    seeds = _drink_seeds(spec.user_side)
    best, best_score = None, -1e9
    for fwd_d in (0.20, 0.24, 0.28, 0.16):
        for up_d in (0.16, 0.20, 0.12, 0.24):
            for side_d in (0.0, -0.05, 0.05):
                T = hp + fwd_d * hR[:, 2] + side_d * hR[:, 1] + np.array([0.0, 0.0, up_d])
                R = _aim_R(hp - T)
                q, info = solve_best_ik(kin, collider, T, R, seeds, boxes, None,
                                        spec.min_margin_deg, spec.min_j6_abs_deg, min_arm_clear=0.002)
                if q is not None and info["margin_deg"] > best_score:
                    best_score = info["margin_deg"]
                    best = dict(ok=True, joints_deg=[round(v, 3) for v in q], tool_xyz=[round(float(v), 4) for v in T], **info)
    return best or dict(ok=False, reason="no collision-free drink_gaze pose")


def _closed_gripper_collider(kin: Chain, collider: WorldCollider) -> WorldCollider:
    """Physical unpadded collider for straight-line closed-gripper handle insertion.

    robot.yaml's arm_robotiq_85_* spheres model the OPEN 2F-85 swept envelope (~72 mm radius + 5 mm buffer) for cuRobo
    free-space planning (which is why drinking.yaml stops cuRobo at rise_m=0.10 above pre). During the straight-line
    closed-gripper approach into the handle, we check all arm links (unbuffered), the wrist OAK-D Pro camera spheres,
    the 2F-85 housing (r <= 42 mm), and the closed fingers (r = 20 mm) against the physical table and MEBot layers.
    """
    phys = WorldCollider(kin, None, (), world_padding_m=0.0)
    phys.static_boxes = collider.static_boxes
    buf = collider.sphere_buffer
    for link, arr in collider.link_spheres.items():
        if link.startswith("arm_robotiq_85_left_") or link.startswith("arm_robotiq_85_right_"):
            continue
        unbuf = arr.copy()
        unbuf[:, 3] = np.maximum(unbuf[:, 3] - buf, 0.005)
        if link == "arm_robotiq_85_base_link":
            # Keep central housing (|x|,|y| < 0.01) and top-mounted wrist camera (y > 0.05); replace open-finger ring
            # with closed-finger spheres along centerline z = 0.095..0.150 (real closed width ~25 mm, r = 0.020 m).
            keep = [s for s in unbuf if (abs(s[0]) < 0.01 and abs(s[1]) < 0.01) or s[1] > 0.05]
            keep += [[0.0, 0.0, z, 0.020] for z in (0.095, 0.120, 0.145)]
            unbuf = np.array(keep, float)
        phys.link_spheres[link] = unbuf
    return phys


def certify_grasp_chain(kin: Chain, collider: WorldCollider, spec: DrinkSpec) -> dict:
    P = spec.grasp_poses()
    boxes_empty = _drink_boxes(spec, include_cup=True)
    boxes_table = _drink_boxes(spec, include_cup=False)
    mug_spheres = spec.mug_spheres()
    seeds = _drink_seeds(spec.user_side)
    # cuRobo plans to above_pre (checked with full cuRobo world_padding_m = 20 mm and open-gripper spheres)
    q_above, info = solve_best_ik(kin, collider, *P["above_pre"], seeds, boxes_empty, None,
                                  spec.min_margin_deg, spec.min_j6_abs_deg, min_arm_clear=0.001)
    if q_above is None:
        return dict(ok=False, reason="above_pre unreachable or collides with margin >= %.1f deg" % spec.min_margin_deg)
    # Local straight-line moves into/out of handle are checked against physical arm + camera + closed gripper
    phys_col = _closed_gripper_collider(kin, collider)
    cur = q_above
    worst_m = info["margin_deg"]
    worst_table_clear = 999.0
    for a_name, b_name in (("above_pre", "pre"), ("pre", "inside_bottom"),
                           ("inside_bottom", "inside_top"), ("inside_top", "lifted")):
        Ta, Ra = P[a_name]
        Tb, Rb = P[b_name]
        L = float(np.linalg.norm(Tb - Ta))
        n = max(4, int(math.ceil(L / 0.008)))
        path, why = homotopy(kin, cur, lambda s, Ta=Ta, Tb=Tb, Ra=Ra: (Ta + (Tb - Ta) * s, Ra), n)
        if path is None:
            return dict(ok=False, reason="%s -> %s: %s" % (a_name, b_name, why))
        for q in path[::2]:
            worst_m = min(worst_m, margin_deg(kin, q))
            T_q, _ = kin.fk(q)
            if float(T_q[2]) < spec.table_z + 0.03:
                return dict(ok=False, reason="%s -> %s TCP below min_tcp_above_table_m (%.1f mm)"
                            % (a_name, b_name, 1000 * (float(T_q[2]) - spec.table_z)))
            ac, pair = phys_col.arm_clearance(q, boxes_table, skip_prefixes=("cup",))
            worst_table_clear = min(worst_table_clear, ac)
            if ac < 0.0:
                return dict(ok=False, reason="%s -> %s arm collision (%s: %.1f mm)" % (a_name, b_name, pair, 1000 * ac))
        cur = path[-1]
    # cuRobo plans from lifted -> drink_hold next, so lifted must clear cuRobo's 0.1 rad margin and padded world
    lifted_m = margin_deg(kin, cur)
    if lifted_m < 6.2:
        return dict(ok=False, reason="lifted margin %.2f deg < 6.2 deg (cuRobo 0.1 rad)" % lifted_m)
    lifted_ac, lifted_pair = collider.arm_clearance(cur, boxes_table)
    if lifted_ac < 0.0:
        return dict(ok=False, reason="lifted arm collides in cuRobo padded world (%s: %.1f mm)"
                    % (lifted_pair, 1000 * lifted_ac))
    lifted_mc, lifted_mpair = collider.utensil_clearance(cur, mug_spheres, boxes_table)
    if lifted_mc < 0.0:
        return dict(ok=False, reason="lifted mug collides in cuRobo padded world (%s: %.1f mm)"
                    % (lifted_mpair, 1000 * lifted_mc))
    return dict(ok=True, above_pre_joints_deg=[round(v, 3) for v in q_above],
                lifted_joints_deg=[round(v, 3) for v in cur],
                worst_chain_margin_deg=round(worst_m, 2),
                lifted_margin_deg=round(lifted_m, 2),
                min_phys_clear_mm=round(1000 * worst_table_clear, 1),
                lifted_mug_clear_mm=round(1000 * lifted_mc, 1), **info)


def certify_drink_hold(kin: Chain, collider: WorldCollider, spec: DrinkSpec) -> dict:
    boxes = _drink_boxes(spec, include_cup=False)
    spheres = spec.mug_spheres()
    seeds = _drink_seeds(spec.user_side)
    best, best_score = None, -1e9
    for T in (np.array([0.36, -0.14, spec.table_z + 0.30]),
              np.array([0.40, -0.10, spec.table_z + 0.32]),
              np.array([0.42, -0.05, spec.table_z + 0.30]),
              np.array([0.34, -0.18, spec.table_z + 0.30]),
              np.array([0.46, 0.00, spec.table_z + 0.32])):
        for fwd in (np.array([0.5, -0.866, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.866, -0.5, 0.0])):
            R = _level_R(fwd, cam_up=True)
            q, info = solve_best_ik(kin, collider, T, R, seeds, boxes, spheres,
                                    spec.min_margin_deg, spec.min_j6_abs_deg,
                                    min_arm_clear=0.002, min_utensil_clear=0.010)
            if q is not None and info["margin_deg"] > best_score:
                best_score = info["margin_deg"]
                best = dict(ok=True, joints_deg=[round(v, 3) for v in q], tool_xyz=[round(float(v), 4) for v in T], **info)
    return best or dict(ok=False, reason="no collision-free drink_hold pose")


def _straw_approach_axis(R: np.ndarray, tip_tool: np.ndarray) -> np.ndarray:
    """Horizontal world direction the straw points in: -x_tool for side-handle CAD cup, else +z_tool."""
    if abs(float(tip_tool[0])) > abs(float(tip_tool[2])):
        v = R[:, 0] * (1.0 if tip_tool[0] >= 0.0 else -1.0)
    else:
        v = axis(R)
    v = np.array([v[0], v[1], 0.0], float)
    return v / max(1e-9, float(np.linalg.norm(v)))


def certify_drink_deliver(kin: Chain, collider: WorldCollider, spec: DrinkSpec) -> dict:
    boxes = _drink_boxes(spec, include_cup=False)
    spheres = spec.mug_spheres()
    seeds = _drink_seeds(spec.user_side)
    mouth = np.asarray(spec.mouth, float)
    tip_tool = np.asarray(spec.tip_in_tool_m, float)
    side_straw = abs(float(tip_tool[0])) > abs(float(tip_tool[2]))
    candidates = []
    last_err = "no collision-free drink_deliver pose"

    for dist_m in (0.24, 0.28, 0.20, 0.32, 0.16):
        for dy in (0.0, 0.04 * (-spec.y_sign), 0.04 * spec.y_sign, 0.08 * (-spec.y_sign)):
            for dz in (0.0, 0.02, -0.02, 0.04):
                look_tip = mouth + np.array([dist_m, dy, dz])
                aim = mouth - look_tip
                aim[2] = 0.0
                if np.linalg.norm(aim) < 0.05:
                    continue
                aim /= np.linalg.norm(aim)
                # For side-handle CAD cup (straw along -x_tool), tool +z points +90 deg from -x_tool = rot_z(+90)*(-aim) = rot_z(-90)*aim
                if side_straw:
                    sgn = 1.0 if tip_tool[0] >= 0.0 else -1.0
                    # x_tool = sgn * aim, y_tool = +Z => z_tool = x_tool x y_tool = [x_tool_y, -x_tool_x, 0]
                    xt = sgn * aim
                    fwd = np.array([xt[1], -xt[0], 0.0])
                else:
                    fwd = aim
                R = _level_R(fwd, cam_up=True)
                T = look_tip - R @ tip_tool
                q, info = solve_best_ik(kin, collider, T, R, seeds, boxes, spheres,
                                        spec.min_margin_deg, spec.min_j6_abs_deg,
                                        min_arm_clear=0.002, min_utensil_clear=0.005)
                if q is not None:
                    pre_score = info["margin_deg"] + 0.3 * min(info["arm_clear_mm"], 40.0) - 20.0 * abs(dy) - 30.0 * abs(dz)
                    candidates.append((pre_score, dist_m, look_tip, T, R, q, info))

    candidates.sort(key=lambda c: c[0], reverse=True)
    perturb = [(0.0, 0.0, 0.0), (0.03, 0.0, 0.0), (-0.03, 0.0, 0.0),
               (0.0, 0.03, 0.0), (0.0, -0.03, 0.0), (0.0, 0.0, 0.03), (0.0, 0.0, -0.03)]
    for _, dist_m, look_tip, T, R, q, info in candidates[:8]:
        ax = _straw_approach_axis(R, tip_tool)
        worst_app = 999.0
        ok_all = True
        for pdx, pdy, pdz in perturb:
            m_pt = mouth + np.array([pdx, pdy, pdz])
            dh = m_pt[:2] - look_tip[:2]
            yaw = float(np.clip(math.degrees(math.atan2(ax[0] * dh[1] - ax[1] * dh[0], ax[0] * dh[0] + ax[1] * dh[1])), -12.0, 12.0))
            Rg = rot("z", yaw) @ R
            ax_g = _straw_approach_axis(Rg, tip_tool)
            goal_tip = m_pt - float(spec.delivery_stop_m) * ax_g + np.array([0.0, 0.0, float(spec.delivery_aim_dz_m)])
            Tg = goal_tip - Rg @ tip_tool
            L = float(np.linalg.norm(Tg - T))
            n = max(10, int(math.ceil(L / 0.010)))
            path, why = homotopy(kin, q, lambda s: (T + (Tg - T) * s, rot("z", yaw * s) @ R), n)
            if path is None:
                ok_all, last_err = False, "approach failed at mouth+%s: %s" % ((pdx, pdy, pdz), why)
                break
            for qa in path[::3]:
                worst_app = min(worst_app, margin_deg(kin, qa))
                ac, pair = collider.arm_clearance(qa, boxes, skip_prefixes=("person/",))
                if ac < 0.0:
                    ok_all, last_err = False, "approach arm collision (%s)" % pair
                    break
            if not ok_all:
                break
        if ok_all:
            return dict(ok=True, joints_deg=[round(v, 3) for v in q], look_dist_m=dist_m,
                        look_tip=[round(float(v), 4) for v in look_tip],
                        worst_approach_margin_deg=round(worst_app, 2), **info)
    return dict(ok=False, reason=last_err)


def certify_drinking(urdf: Path, spec: DrinkSpec, curobo_dir: Path | None = None) -> dict:
    kin = Chain(urdf)
    collider = WorldCollider.from_curobo_dir(kin, curobo_dir, world_padding_m=spec.world_padding_m)
    rep = dict(
        site=spec.name,
        urdf=str(urdf),
        tool_from_flange_m=[round(float(v), 4) for v in kin.tool_from_flange_m],
        drink_gaze=certify_drink_gaze(kin, collider, spec),
        grasp_chain=certify_grasp_chain(kin, collider, spec),
        drink_hold=certify_drink_hold(kin, collider, spec),
        drink_deliver=certify_drink_deliver(kin, collider, spec),
    )
    rep["all_ok"] = all(rep[k]["ok"] for k in ("drink_gaze", "grasp_chain", "drink_hold", "drink_deliver"))
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Certify safe drinking poses & grasp/sip chains on flatbot or dojo.")
    ap.add_argument("--urdf", type=Path, required=True)
    ap.add_argument("--curobo-dir", type=Path, default=None)
    ap.add_argument("--cup-xy", type=float, nargs=2, default=None)
    ap.add_argument("--table-z", type=float, default=None)
    ap.add_argument("--mouth", type=float, nargs=3, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    spec = DrinkSpec()
    if args.cup_xy is not None:
        spec.cup_xy = tuple(args.cup_xy)
    if args.table_z is not None:
        spec.table_z = args.table_z
    if args.mouth is not None:
        spec.mouth = tuple(args.mouth)

    rep = certify_drinking(args.urdf, spec, args.curobo_dir)
    print("=== RAMMP Drinking Certification (%s) ===" % rep["site"])
    print("URDF: %s  tool_from_flange_m=%s" % (rep["urdf"], rep["tool_from_flange_m"]))
    for name in ("drink_gaze", "grasp_chain", "drink_hold", "drink_deliver"):
        r = rep[name]
        if r["ok"]:
            extra = {k: v for k, v in r.items() if k not in ("ok", "joints_deg", "above_pre_joints_deg", "lifted_joints_deg")}
            print("  [PASS] %-14s %s" % (name, extra))
        else:
            print("  [FAIL] %-14s %s" % (name, r.get("reason")))
    print("RESULT: %s" % ("ALL CERTIFIED" if rep["all_ok"] else "INCOMPLETE"))
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for name in ("drink_gaze", "drink_hold", "drink_deliver"):
            if rep[name].get("ok"):
                (args.out_dir / ("%s.json" % name)).write_text(json.dumps(dict(
                    name=name, joints_deg=rep[name]["joints_deg"], certified=True,
                    site=rep["site"], tool_from_flange_m=rep["tool_from_flange_m"], t=now), indent=1) + "\n")
        print("Wrote certified drinking pose JSONs to %s" % args.out_dir)
    return 0 if rep["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
