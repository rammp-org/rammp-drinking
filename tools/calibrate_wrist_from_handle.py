#!/usr/bin/env python3
"""Calibrate wrist_mount.json (camera_in_tool_m + rotation_quat_xyzw) from a stationary cup handle — no ChArUco board.

Workflow on the robot (never moves the arm automatically):
  1. Place the blue-handled cup stationary on the table.
  2. Jog / position the wrist camera to 5-6 varied views of the handle (different tilts, yaws, distances 0.28-0.48 m),
     running after each pose:
       python3 tools/calibrate_wrist_from_handle.py record-view --data /tmp/handle_cal.json
  3. Jog the closed fingers ONCE until physically seated dead-center in the handle groove (at grasp inside_top), then:
       python3 tools/calibrate_wrist_from_handle.py record-touchoff --data /tmp/handle_cal.json
  4. Solve 6-DoF camera-in-tool extrinsics and inspect residuals + comparison vs cameras.yaml:
       python3 tools/calibrate_wrist_from_handle.py solve --data /tmp/handle_cal.json
     Add --apply only once residuals are < 3 mm to write wrist_mount.json (creates a timestamped .bak first).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _rot_err_vec(R_est: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """3-vector axis-angle error (rad) between R_est and R_ref."""
    return Rotation.from_matrix(R_ref.T @ R_est).as_rotvec()


def solve_mount(
    views: list[dict],
    p_ref_base: np.ndarray,
    t_init: np.ndarray,
    R_init: np.ndarray,
    R_ref_base: np.ndarray | None = None,
    rot_weight_m_per_rad: float = 0.04,
) -> dict:
    """Solve 6-DoF camera optical frame in tool frame from >= 4 stationary-handle views + 1 touch-off reference.

    Each view has:
      - T_tool: (3,) tool position in base frame
      - R_tool: (3, 3) tool rotation (base <- tool)
      - p_cam:  (3,) handle window center in wrist-camera optical frame
      - R_cam_h: optional (3, 3) handle orientation in wrist-camera optical frame
    """
    if len(views) < 4:
        raise ValueError(f"need at least 4 views to solve 6-DoF mount (got {len(views)})")

    p_ref = np.asarray(p_ref_base, float).reshape(3)
    t0 = np.asarray(t_init, float).reshape(3)
    R0 = np.asarray(R_init, float).reshape(3, 3)
    R_ref = None if R_ref_base is None else np.asarray(R_ref_base, float).reshape(3, 3)

    parsed = []
    for v in views:
        parsed.append((
            np.asarray(v["T_tool"], float).reshape(3),
            np.asarray(v["R_tool"], float).reshape(3, 3),
            np.asarray(v["p_cam"], float).reshape(3),
            None if v.get("R_cam_h") is None else np.asarray(v["R_cam_h"], float).reshape(3, 3),
        ))

    def _pos_errs_mm(t_c: np.ndarray, R_c: np.ndarray) -> list[float]:
        out = []
        for T_t, R_t, p_c, _ in parsed:
            p_est = T_t + R_t @ (t_c + R_c @ p_c)
            out.append(float(np.linalg.norm(p_est - p_ref) * 1000.0))
        return out

    def _residuals(x: np.ndarray) -> np.ndarray:
        t_c = t0 + x[:3]
        R_c = R0 @ Rotation.from_rotvec(x[3:6]).as_matrix()
        res = []
        for T_t, R_t, p_c, R_ch in parsed:
            p_est = T_t + R_t @ (t_c + R_c @ p_c)
            res.extend((p_est - p_ref).tolist())
            if R_ref is not None and R_ch is not None and rot_weight_m_per_rad > 0:
                R_h_est = R_t @ R_c @ R_ch
                res.extend((rot_weight_m_per_rad * _rot_err_vec(R_h_est, R_ref)).tolist())
        return np.asarray(res, float)

    before_mm = _pos_errs_mm(t0, R0)
    sol = least_squares(_residuals, np.zeros(6), method="lm")
    t_sol = t0 + sol.x[:3]
    R_sol = R0 @ Rotation.from_rotvec(sol.x[3:6]).as_matrix()
    after_mm = _pos_errs_mm(t_sol, R_sol)

    quat = Rotation.from_matrix(R_sol).as_quat()
    # Keep canonical sign consistent with existing wrist_mount.json
    q0 = Rotation.from_matrix(R0).as_quat()
    if float(np.dot(quat, q0)) < 0:
        quat = -quat

    delta_t_mm = (t_sol - t0) * 1000.0
    delta_rot_deg = float(np.degrees(Rotation.from_matrix(R0.T @ R_sol).magnitude()))
    return dict(
        camera_in_tool_m=[round(float(v), 5) for v in t_sol],
        rotation_quat_xyzw=[round(float(v), 6) for v in quat],
        per_view_err_mm_before=[round(v, 2) for v in before_mm],
        per_view_err_mm_after=[round(v, 2) for v in after_mm],
        rms_before_mm=round(float(math.sqrt(np.mean(np.square(before_mm)))), 2),
        rms_after_mm=round(float(math.sqrt(np.mean(np.square(after_mm)))), 2),
        max_after_mm=round(float(max(after_mm)), 2),
        delta_t_mm=[round(float(v), 2) for v in delta_t_mm],
        delta_rot_deg=round(delta_rot_deg, 2),
        n_views=len(views),
    )


def tf_mount_in_tool(cameras_yaml_path: str | Path, tool_from_flange_m: float = 0.134) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert gen_1_5/transforms/cameras.yaml wrist_camera entry to optical frame in arm_tool_frame.

    Returns (t_in_tool_m, R_opt_in_tool, R_body_in_flange).
    """
    import yaml

    data = yaml.safe_load(Path(cameras_yaml_path).read_text())
    wc = data["mounts"]["ros__parameters"]["wrist_camera"]
    xyz = np.asarray(wc["xyz"], float)
    R_body_in_flange = Rotation.from_quat(wc["quat_xyzw"]).as_matrix()
    # OAK-D driver: wrist_camera -> color_optical_frame has quat [-0.5, 0.5, -0.5, 0.5]
    R_opt_in_body = Rotation.from_quat([-0.5, 0.5, -0.5, 0.5]).as_matrix()
    R_opt_in_flange = R_body_in_flange @ R_opt_in_body
    # arm_end_effector_link -> arm_tool_frame is [0, 0, tool_from_flange_m], identity rotation
    t_in_tool = xyz - np.array([0.0, 0.0, float(tool_from_flange_m)])
    return t_in_tool, R_opt_in_flange, R_body_in_flange


def handle_from_touchoff(T_tool: np.ndarray, R_tool: np.ndarray, inside_top_m) -> tuple[np.ndarray, np.ndarray]:
    """Invert handle.grasp_pose(h, inside_top_m) given the tool pose physically seated in the handle groove.

    At a level grasp, the tool's +z axis points straight INTO the handle opening (-z_handle), while x_handle is +z base
    (up) and y_handle = z_handle x x_handle (right-to-left looking at the handle face).
    """
    R_t = np.asarray(R_tool, float).reshape(3, 3)
    z_h = -R_t[:, 2].copy()
    z_h[2] = 0.0
    z_h /= max(1e-9, float(np.linalg.norm(z_h)))
    x_h = np.array([0.0, 0.0, 1.0])
    y_h = np.cross(z_h, x_h)
    R_h_level = np.column_stack([x_h, y_h, z_h])
    p_h = np.asarray(T_tool, float).reshape(3) - R_h_level @ np.asarray(inside_top_m, float).reshape(3)
    return p_h, R_h_level


def _load_data(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"views": [], "touchoff": None}


def _save_data(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def cmd_record_view(args) -> None:
    from rammp_drinking import handle as dhandle
    from rammp_drinking import mug
    from rammp_feeding import scene as fscene
    from rammp_feeding.arm import Arm
    from rammp_feeding.ros import Robot

    data_path = Path(args.data)
    data = _load_data(data_path)
    robot = Robot()
    try:
        arm = Arm(robot, held=mug.Gripper())
        q = [float(v) for v in arm.q()]
        T_tool, R_tool = arm.tool(q)
        o_cam, R_cam = fscene.camera_pose(arm, q)
        h = dhandle.find(robot, arm)
        # Convert detected handle back into raw camera optical frame (independent of wrist_mount.json!)
        p_cam = R_cam.T @ (h.p - o_cam)
        R_cam_h = R_cam.T @ h.R
        view = dict(
            t=time.time(),
            q_deg=[round(v, 3) for v in q],
            T_tool=T_tool.tolist(),
            R_tool=R_tool.tolist(),
            p_cam=p_cam.tolist(),
            R_cam_h=R_cam_h.tolist(),
            score=round(float(h.score), 3),
            points=int(h.points),
            dist_m=round(float(np.linalg.norm(p_cam)), 4),
        )
        data["views"].append(view)
        _save_data(data_path, data)
        print(
            f"Recorded view #{len(data['views'])}: dist={view['dist_m']:.3f} m, "
            f"SAM3={view['score']:.3f}, pts={view['points']}, p_cam={np.round(p_cam, 4).tolist()}"
        )
    finally:
        robot.close()


def cmd_record_touchoff(args) -> None:
    from rammp_drinking import mug
    from rammp_drinking.config import D
    from rammp_feeding.arm import Arm
    from rammp_feeding.ros import Robot

    data_path = Path(args.data)
    data = _load_data(data_path)
    robot = Robot()
    try:
        arm = Arm(robot, held=mug.Gripper())
        q = [float(v) for v in arm.q()]
        T_tool, R_tool = arm.tool(q)
        G = D().grasp
        if args.raw_tool:
            p_h, R_h = T_tool, R_tool
        else:
            p_h, R_h = handle_from_touchoff(T_tool, R_tool, G.inside_top_m)
        data["touchoff"] = dict(
            t=time.time(),
            q_deg=[round(v, 3) for v in q],
            T_tool=T_tool.tolist(),
            R_tool=R_tool.tolist(),
            p_ref_base=p_h.tolist(),
            R_ref_base=R_h.tolist(),
            inside_top_m=[float(v) for v in G.inside_top_m],
            raw_tool=bool(args.raw_tool),
        )
        _save_data(data_path, data)
        print(f"Recorded touch-off: T_tool={np.round(T_tool, 4).tolist()} -> p_handle_ref={np.round(p_h, 4).tolist()}")
    finally:
        robot.close()


def cmd_solve(args) -> None:
    data = _load_data(Path(args.data))
    if not data.get("touchoff"):
        raise SystemExit("ERROR: no touch-off recorded yet (run record-touchoff first)")
    wm_path = Path(args.wrist_mount)
    wm = json.loads(wm_path.read_text())
    t_init = np.asarray(wm["camera_in_tool_m"], float)
    R_init = Rotation.from_quat(wm["rotation_quat_xyzw"]).as_matrix()

    to = data["touchoff"]
    res = solve_mount(
        data["views"],
        p_ref_base=np.asarray(to["p_ref_base"], float),
        t_init=t_init,
        R_init=R_init,
        R_ref_base=None if args.pos_only else np.asarray(to["R_ref_base"], float),
    )

    print(f"\n=== Stationary-Handle Calibration ({res['n_views']} views) ===")
    print(f"  Per-view error BEFORE (mm): {res['per_view_err_mm_before']}  (RMS {res['rms_before_mm']} mm)")
    print(f"  Per-view error AFTER  (mm): {res['per_view_err_mm_after']}  (RMS {res['rms_after_mm']} mm, max {res['max_after_mm']} mm)")
    print(f"  New camera_in_tool_m:       {res['camera_in_tool_m']}  (delta {res['delta_t_mm']} mm)")
    print(f"  New rotation_quat_xyzw:     {res['rotation_quat_xyzw']}  (delta {res['delta_rot_deg']} deg)")

    if args.cameras_yaml and Path(args.cameras_yaml).exists():
        t_tf, R_tf, R_body = tf_mount_in_tool(args.cameras_yaml, tool_from_flange_m=float(args.tool_from_flange))
        t_sol = np.asarray(res["camera_in_tool_m"], float)
        R_sol = Rotation.from_quat(res["rotation_quat_xyzw"]).as_matrix()
        diff_tool_mm = (t_sol - t_tf) * 1000.0
        diff_body_mm = (R_body.T @ (t_sol - t_tf)) * 1000.0
        ang_tf_deg = float(np.degrees(Rotation.from_matrix(R_tf.T @ R_sol).magnitude()))
        print(f"\n=== Comparison vs {args.cameras_yaml} (tool_from_flange={args.tool_from_flange:.3f} m) ===")
        print(f"  Solved - TF in tool frame (mm):      {np.round(diff_tool_mm, 2).tolist()}")
        print(f"  Solved - TF in wrist_cam body (mm):  {np.round(diff_body_mm, 2).tolist()}  (+X is forward out of lens)")
        print(f"  Rotation diff vs TF:                 {ang_tf_deg:.2f} deg")

    out_wm = dict(wm)
    out_wm["camera_in_tool_m"] = res["camera_in_tool_m"]
    out_wm["rotation_quat_xyzw"] = res["rotation_quat_xyzw"]
    out_wm["tool_from_flange_m"] = [0.0, 0.0, float(args.tool_from_flange)]
    out_wm["spread_m"] = round(res["max_after_mm"] / 1000.0, 5)
    out_wm["poses"] = res["n_views"]
    out_wm["t"] = time.time()
    out_wm["note"] = (
        f"calibrated from {res['n_views']} stationary handle views + touch-off "
        f"(RMS {res['rms_before_mm']}->{res['rms_after_mm']} mm, max {res['max_after_mm']} mm)"
    )

    out_path = Path(args.out)
    out_path.write_text(json.dumps(out_wm, indent=1) + "\n")
    print(f"\nWrote candidate mount to {out_path}")

    if args.apply:
        bak = wm_path.with_suffix(f".json.bak_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.copy2(wm_path, bak)
        shutil.copy2(out_path, wm_path)
        print(f"Applied to {wm_path} (backup saved to {bak})")


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate wrist_mount.json from stationary cup handle views + touch-off")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_v = sub.add_parser("record-view", help="Capture 1 handle view at the arm's current pose")
    p_v.add_argument("--data", default="/tmp/handle_cal.json")
    p_v.set_defaults(fn=cmd_record_view)

    p_t = sub.add_parser("record-touchoff", help="Record seated-in-groove touch-off pose")
    p_t.add_argument("--data", default="/tmp/handle_cal.json")
    p_t.add_argument("--raw-tool", action="store_true", help="Use arm tool frame directly without subtracting inside_top_m")
    p_t.set_defaults(fn=cmd_record_touchoff)

    p_s = sub.add_parser("solve", help="Solve 6-DoF wrist mount from recorded views + touch-off")
    p_s.add_argument("--data", default="/tmp/handle_cal.json")
    p_s.add_argument("--wrist-mount", default="/config/wrist_mount.json")
    p_s.add_argument("--cameras-yaml", default="/robot_cfg/transforms/cameras.yaml")
    p_s.add_argument("--tool-from-flange", type=float, default=0.134)
    p_s.add_argument("--pos-only", action="store_true", help="Ignore handle orientation residuals")
    p_s.add_argument("--out", default="/tmp/wrist_mount_calibrated.json")
    p_s.add_argument("--apply", action="store_true", help="Overwrite --wrist-mount after backing up")
    p_s.set_defaults(fn=cmd_solve)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
