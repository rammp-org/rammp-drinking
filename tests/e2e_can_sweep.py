"""The can's pick checked on a robot's own planner for many places on the table (tests/can_sweep.sh): the robot's arm
model from its description node, its RAMMP-CuRobo node with its own config (the chair, the person), and its site's
state folder (local.yaml, kit.yaml, the poses, the fork's stand, the last mouth: the user's boxes). Nothing moves: the
arm is set where each step starts and every path is planned or checked, not run.

For each place: the way in (can.reach: round the fork's stand), the lift's precheck, the arm shape above it, the
planner's path from drink_scan to it (our world pushed: the table, the can, the stand, the user), the straight lines
down to pre, in and up with the can as arm.straight checks them (the arm's links too), and the level carry to
drink_hold. One line per place; the last line the count that passed. The planner's own world is put back as it ends.
On a live robot (tests/can_sweep_live.sh) the shared planner holds our world while the sweep runs.

  python3 tests/e2e_can_sweep.py [x,y ...]       (none: the recorded places and a ring round the fork's stand)
  STANDS="x,y;x,y" python3 tests/e2e_can_sweep.py  (the holder at each in turn, the can to its left and far side --
                                                   +y to +x -- GAPS m clear of it: the demo's layout)"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEEDING = Path(os.environ.get("FEEDING_SRC", "/module_ws/src/rammp_feeding"))
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(FEEDING), str(FEEDING / "tests")]
os.environ["RAMMP_SET"] = "drinking.vessel=can,record.enabled=false" + (
    "," + os.environ["RAMMP_SET"] if os.environ.get("RAMMP_SET") else "")

import numpy as np  # noqa: E402

SCAN = [-4.94, -79.23, 173.96, -75.24, 7.10, -112.71, 78.94]     # drink_scan (WRIST_DET_20261210T083203Z)
RUNS = [(0.567, 0.366), (0.607, 0.344), (0.625, 0.336), (0.508, 0.379), (0.743, 0.360), (0.702, 0.472),
        (0.931, 0.011), (0.777, 0.099), (1.036, -0.064), (0.653, 0.189), (0.567, 0.140), (0.673, 0.101),
        (0.653, 0.136), (0.745, -0.036), (0.692, 0.035), (0.694, 0.050), (0.688, 0.065)]   # Snorlax's 12-07 .. 12-10


def main() -> int:
    from rammp_drinking.config import captured
    from rammp_drinking.mug import Gripper, cup_table, stand_obstacles
    from rammp_feeding.arm import Arm
    from rammp_feeding.geometry import joint_delta
    from rammp_feeding.ros import Robot
    from can_robot import CanRobot, CanScene
    from sim_arm import SimArmRobot

    class SimCan(SimArmRobot, CanRobot):
        """The can's scene on the robot's description and planner."""

    state = Path(os.environ["RAMMP_STATE_DIR"])
    m = state / "last_mouth.json"                        # (the user's boxes: the last mouth, as if just measured)
    if m.exists():
        m.write_text(json.dumps(dict(json.loads(m.read_text()), t=time.time())))
    from rammp_drinking import planner_wait
    ros = planner_wait.install(Robot("can_sweep", roles=()))   # (the shared planner's "busy" waited out, as the node)
    t_end = time.time() + 900                            # (the planner compiles its kernels on a first run)
    while not (ros.robot_description(5.0) and ros.planner_listens()):
        assert time.time() < t_end, "the description or the planner did not come up"
    tz = float(cup_table()[0])
    sc = CanScene()
    sc.table_z = tz
    robot = SimCan(sc, ros, captured("home"))
    arm = Arm(robot, held=Gripper())
    boxes = stand_obstacles()
    print("the table %.3f; the fork's stand: %s" % (tz, ", ".join("%s at (%.3f, %.3f) %s" % (
        b["name"], b["position"][0], b["position"][1], [round(v, 3) for v in b["dims"]]) for b in boxes) or "none"),
        flush=True)

    def at(q):
        robot.raw = np.radians(np.asarray(q, float))

    def total(path) -> float:
        P = np.asarray(path, float)
        return float(np.abs([joint_delta(a, b) for a, b in zip(P, P[1:])]).sum(0).max()) if len(P) > 1 else 0.0

    try:
        if not os.environ.get("STANDS"):
            return _sweep(arm, robot, at, total, boxes, tz, None)
        gaps = [float(v) for v in os.environ.get("GAPS", "0.06,0.08,0.11").split(",")]
        for st in os.environ["STANDS"].split(";"):
            c = [float(v) for v in st.split(",")]
            (state / "utensil_state.json").write_text(json.dumps(dict(holding=False, stand=dict(
                centre=[c[0], c[1], tz + 0.12], long_axis=[0.0, 1.0, 0.0], size_m=[0.03, 0.056], depth_m=0.046,
                notch=[-1.0, 0.0, 0.0]))))
            boxes = stand_obstacles()
            b = boxes[0]
            hx, hy = 0.5 * b["dims"][1], 0.5 * b["dims"][0]  # (its long side along y: dims[0] along it)
            r = 0.0325
            places = []
            for g in gaps:
                for a in np.radians([0.0, 20.0, 40.0, 60.0, 85.0]):    # from straight left (+y) toward the far side (+x)
                    d = np.array([np.sin(a), np.cos(a)])
                    edge = min(hx / max(abs(d[0]), 1e-9), hy / max(abs(d[1]), 1e-9))
                    places.append(tuple(np.round(np.array(c[:2]) + d * (edge + g + r), 3)))
            print("== the holder at (%.3f, %.3f): the can %s m clear of it, left to far side" % (
                c[0], c[1], "/".join("%.2f" % g for g in gaps)), flush=True)
            _sweep(arm, robot, at, total, boxes, tz, places)
        return 0
    finally:
        from rammp_feeding import scene
        scene.restore_world(robot)                       # (the planner's own world back, for its other users)
        print("the planner's own world restored", flush=True)
        ros.close()


def _sweep(arm, robot, at, total, boxes, tz, places) -> int:
    from rammp_drinking import actions, can
    from rammp_drinking.config import captured
    from rammp_drinking.handle import grasp_poses
    from rammp_drinking.mug import Gripper, Mug
    from rammp_feeding.arm import MoveError, PlanError
    at(captured("home"))
    scan = None
    for pose in (False, True):                           # (as actions._to_scan: its joints, else its view)
        try:
            p = arm.travel(SCAN, "home to drink_scan", go=False, pose=pose)
            scan = [float(v) for v in p[-1]]
            print("home -> drink_scan%s: planned, %d waypoints, a joint turns at most %.0f deg in all; it ends at %s" % (
                " (its view)" if pose else "", len(p), total(p), [round(v, 2) for v in scan]), flush=True)
            break
        except PlanError as e:
            print("home -> drink_scan%s: REFUSED %s" % (" (its view)" if pose else "", e), flush=True)
    if scan is None:
        print("PASSED 0: drink_scan not reached", flush=True)
        return 1

    given = places is not None
    places = places or [tuple(float(v) for v in a.split(",")) for a in sys.argv[1:]] or list(RUNS)
    if not given and not sys.argv[1:] and boxes:
        c = np.asarray(boxes[0]["position"][:2])
        places += [tuple(np.round(c + r * np.array([np.cos(a), np.sin(a)]), 3)) for r in (0.13, 0.18)
                   for a in np.radians(np.arange(0, 360, 45))]
    passed = 0
    for xy in places:
        at(scan)
        arm.hold(Gripper())
        row, T = "(%.3f, %+.3f)" % xy, {}

        def lap(name, t=[time.time()]):                  # (each stage's seconds: where the time goes)
            T[name], t[0] = time.time() - t[0], time.time()
        lap("_")
        try:
            turn, ok, how = can.reach(arm, xy, tz, q0=scan, deadline=time.time() + 10.0)
            lap("way in")
            if not ok:
                print("%s REFUSED way in: %s  [%s]" % (row, how, laps(T)), flush=True)
                continue
            h = can.grip_at(xy, tz, turn)
            arm.hold(Gripper(tz, h))
            actions.lift_clear(arm, h, tz)
            P = grasp_poses(h)
            q_above = actions._arm_shape_for_handle(arm, P, h)[0]
            lap("arm shape")
            p = arm.travel(q_above, "above in front of the can", go=False)
            lap("plan above")
            plan = "planned %d waypoints, %.0f deg" % (len(p), total(p))
            q = q_above
            for name, key, inside in (("down to pre", "pre", ("cup",)), ("in", "inside_bottom", ("cup",))):
                path, err, _ = arm.line(q, *P[key], 0.005)
                if path is None:
                    raise MoveError("%s: no straight line (%s)" % (name, err))
                arm.check_world(path, name, inside=inside, links=True)
                q = path[-1]
            arm.hold(Mug(h, tz, kin=arm.kin))
            path, err, _ = arm.line(q, *P["lifted"], 0.005)
            if path is None:
                raise MoveError("lift: no straight line (%s)" % err)
            arm.check_world(path, "lift", inside=("table",), carrying=True, links=True)
            lap("lines")
            at(path[-1])
            c = actions.carry(arm, captured("drink_hold"), "to drink_hold", short_way=True, go=False)
            lap("plan carry")
            passed += 1
            print("%s ok  way in %+.0f deg (bearing %+.0f); scan -> above %s; down, in, lift clear; carry %d waypoints, "
                  "%.0f deg  [%s]" % (row, turn, np.degrees(np.arctan2(xy[1], xy[0])), plan, len(c), total(c), laps(T)),
                  flush=True)
        except (MoveError, PlanError, RuntimeError) as e:
            lap("refused")
            print("%s REFUSED %s  [%s]" % (row, str(e)[:700], laps(T)), flush=True)
    print("PASSED %d of %d places" % (passed, len(places)), flush=True)
    return 0


def laps(T: dict) -> str:
    return ", ".join("%s %.1f s" % (k, v) for k, v in T.items() if k != "_")


if __name__ == "__main__":
    sys.exit(main())
