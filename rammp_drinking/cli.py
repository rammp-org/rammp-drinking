"""rammp-drink: the drinking module's steps by hand (setting up a site, checking it, running any sub-part on its own).
Never alongside sheppy's drinking node: one program commands the arm at a time.

  Setup & inspection (never moves the arm unless noted):
    rammp-drink check                   every node, measurement and capture the module needs; never moves
    rammp-drink state                   where the arm is, the gripper, and the cup this session; never moves
    rammp-drink site show|set ...       inspect or update shared site config (/config/local.yaml); never moves
    rammp-drink capture NAME            capture home | drink_gaze | drink_hold | drink_deliver (levels hold/deliver)
                                        | drink_scan (optional: the can's look over the whole table)
    rammp-drink gripper open|close      open (lock inside handle) or close (release) the fingertips
    rammp-drink find-handle             read-only: detect handle & hole from current pose; never moves

  One-command-per-step drinking flow (run each in order, verify, then run the next):
    1. rammp-drink detect-drink         hover at drink_gaze, segment black handle hole, save pick plan
    2. rammp-drink pickup-drink         move to hole, open grippers to lock grooves, lift & carry to drink_hold
    3. rammp-drink face-user            rotate cup upright to drink_deliver (straw parallel to camera, facing user)
    4. rammp-drink detect-mouth         run MediaPipe open-mouth detection & save 3D mouth position
    5. rammp-drink approach-drink       move straw straight toward user (10 cm stop)
    6. rammp-drink sip-wait             hold at mouth for sip_s (5.0 s) so user can drink
    7. rammp-drink retract-drink        come straight back from mouth & rotate back to drink_hold
    8. rammp-drink place-drink          rotate upright back over table & lower cup onto table
    9. rammp-drink release-drink        close grippers, back off out of handle, and go to home
       (or `rammp-drink putdown-drink` to run steps 8 + 9 together)

  Fine-grained stage control & full cycle:
    rammp-drink pick [--start-at S] [--stop-after S]      gaze | find | above | pre | in | top | hold | lift | carry
    rammp-drink sip [--start-at S] [--stop-after S]       swing | look | wait | approach | sip | back
    rammp-drink put-down [--start-at S] [--stop-after S]  place | lower | release | out | home
    rammp-drink drink                                     full cycle: pick -> sip -> put-down
    rammp-drink home                                      planned path home (gripper empty)
"""

from __future__ import annotations

import argparse
import logging
import sys

from rammp_drinking import config  # noqa: I001  (first: rammp_feeding loads with drinking's defaults)
from rammp_drinking.config import cfg

import numpy as np

log = logging.getLogger("rammp")
# One-command-per-step aliases mapped to (stage, start_at, stop_after)
STEP_ALIASES: dict[str, tuple[str, str, str]] = {
    "detect-drink":   ("pick",     "gaze",     "find"),
    "pickup-drink":   ("pick",     "above",    "carry"),
    "face-user":      ("sip",      "swing",    "swing"),
    "detect-mouth":   ("sip",      "look",     "look"),
    "approach-drink": ("sip",      "approach", "approach"),
    "sip-wait":       ("sip",      "sip",      "sip"),
    "retract-drink":  ("sip",      "back",     "back"),
    "place-drink":    ("put-down", "place",    "lower"),
    "release-drink":  ("put-down", "release",  "home"),
    "putdown-drink":  ("put-down", "",         ""),
}
COMMANDS = (
    "check", "state", "capture", "gripper", "find-handle",
    *STEP_ALIASES.keys(),
    "pick", "sip", "put-down", "drink", "home",
)


class _Ctx:
    """The engine library's action context, by hand: never cancelled (Ctrl-C stops the command)."""

    def cancelled(self) -> bool:
        return False

    def checkpoint(self) -> None:
        pass


def gripper(robot):
    """(grip(position), close()): the gripper through the engine library's ArmInterface, on this command's node."""
    from capability_engine.arm import ArmInterface
    from rammp_drinking import actions
    from rammp_feeding.arm import MoveError
    from rclpy.callback_groups import ReentrantCallbackGroup
    a = ArmInterface(robot.node, ReentrantCallbackGroup(), standalone=True)
    a.begin_action(_Ctx(), bytes(robot.token))

    def grip(position: float, speed: float | None = None, force: float | None = None) -> float | None:
        speed, force = config.grip_args(speed, force)
        if not a.gripper(float(position), float(config.D().grasp.gripper_timeout_s), force=force, speed=speed):
            raise MoveError("the gripper: %s" % (a.last_error or "refused"))
        return actions.fingers(a)
    grip.position = lambda: actions.fingers(a)               # (re-read: the hold judged where the fingers come to rest)
    return grip, a.end_action


def report(robot, arm) -> None:
    q = arm.q()
    T, R = arm.tool(q)
    log.info("  joints  %s", " ".join("%7.2f" % v for v in q))
    log.info("  tool    (%.4f %.4f %.4f); %s %.1f deg off vertical", *T, arm.held_name, arm.tilt(R))
    s = config.session()
    log.info("  cup     %s", "held (picked up at %s)" % np.round(s["handle"]["p"], 3).tolist()
             if s.get("holding") and s.get("handle") else "held" if s.get("holding") else "not held")


def check(robot, arm) -> int:
    """What the module needs from the stack, each as it is served, and from the site. Never moves."""
    from rammp_feeding.config import state_dir
    bad = 0

    def row(ok, name, text, warn=False):
        nonlocal bad
        bad += not ok and not warn
        log.info("  %-4s %-14s %s", "OK" if ok else "WARN" if warn else "FAIL", name, text)
    try:
        report(robot, arm)
        row(not robot.estopped, "arm", "e-stop ENGAGED" if robot.estopped else "joint states streaming, e-stop clear")
    except Exception as e:  # noqa: BLE001
        row(False, "arm", str(e))
    row(True, "robot model", "%s, rooted at %s" % (cfg.ros.robot_description, arm.kin.base))
    for name, client in (("trajectories", robot._exec), ("planner", robot._plan)):
        row(client.wait_for_server(timeout_sec=2.0), name, "action server up")
    from rammp_feeding.scene import world_via
    world = robot.update_scene_client() if world_via() == "update_scene" else robot._world   # (planner.world_via)
    for name, client in (("planner world", world), ("sam3", robot._detect)):
        row(client.wait_for_service(timeout_sec=2.0), name, "service up")
    row(robot.planner_listens(), "planner reset", "the planner listens on %s (its own world back after ours)"
        % cfg.ros.planner_reset)
    missing = config.unmeasured()
    row(not missing, "measured", "the cup, the table and the wrist camera's mount" if not missing else
        "not yet: %s (local.yaml; the wrist camera's mount: rammp_feeding's wrist_mount.json, docs/porting.md)"
        % ", ".join(missing))
    poses = [n for n in cfg.drinking.poses if not (state_dir() / (n + ".json")).exists()]
    row(not poses, "poses", "captured: %s" % ", ".join(cfg.drinking.poses) if not poses else
        "not captured: %s (rammp-drink capture)" % ", ".join(poses))
    for u in config.feeding_config.UNREADABLE:
        row(False, "state file", "unreadable, ignored: %s" % u)
    for role, cam in robot.cameras.items():
        try:
            import time
            cam.frame(wait_s=5.0)
            cam.depth_median(3, time.time() - 1.0, wait_s=5.0, min_frames=1)
            m = robot.camera_model(role)
            row(True, role, "colour + depth streaming; camera_info %dx%d" % (m.colour.width, m.colour.height))
        except Exception as e:  # noqa: BLE001
            row(False, role, str(e))
    return 1 if bad else 0


def main(argv=None) -> int:
    raw_args = sys.argv[1:] if argv is None else list(argv)
    if raw_args and raw_args[0] == "certify":
        from rammp_drinking.certify import main as certify_main
        return certify_main(raw_args[1:])
    if raw_args and raw_args[0] == "site":
        from rammp_feeding.site import main as site_main
        return site_main(raw_args[1:])
    ap = argparse.ArgumentParser(prog="rammp-drink", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    names = list(cfg.drinking.poses) + list(cfg.drinking.get("optional_poses", None) or [])
    ap.add_argument("name", nargs="*", help="capture: " + " | ".join(names) + "; gripper: open | close")
    ap.add_argument("--start-at", default="", help="pick | sip | put-down: step to start at")
    ap.add_argument("--stop-after", default="", help="pick | sip | put-down: step to stop after")
    ap.add_argument("--wait-s", type=float, default=None, help="sip/drink: optional extra wait before approach (default 0.0 s)")
    ap.add_argument("--wait-open", action="store_true", help="sip/drink: require open mouth before approaching (default)")
    ap.add_argument("--no-wait-open", action="store_true", help="sip/drink: approach without requiring open mouth")
    a, _ = ap.parse_known_args(argv)               # (ros2 run appends its own --ros-args)
    from rammp_drinking import actions as _act
    cmd = a.command
    start_at, stop_after = a.start_at, a.stop_after
    if cmd in STEP_ALIASES:
        if start_at or stop_after:
            ap.error("--start-at / --stop-after only apply to pick, sip, put-down")
        cmd, start_at, stop_after = STEP_ALIASES[cmd]
    _stage_map = {"pick": _act.PICK_STEPS, "sip": _act.SIP_STEPS, "put-down": _act.PUT_STEPS}
    if cmd in _stage_map:
        valid = _stage_map[cmd]
        if (start_at and start_at not in valid) or (stop_after and stop_after not in valid):
            ap.error("rammp-drink %s: steps are %s" % (cmd, " | ".join(valid)))
    elif start_at or stop_after:
        ap.error("--start-at / --stop-after only apply to pick, sip, put-down")
    if cmd == "capture" and (len(a.name) != 1 or a.name[0] not in names):
        ap.error("rammp-drink capture " + " | ".join(names))
    if cmd == "gripper" and (len(a.name) != 1 or a.name[0] not in ("open", "close")):
        ap.error("rammp-drink gripper open | close")
    import signal

    def _stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)           # docker stop: as Ctrl-C, the move in flight cancelled
    from rammp_drinking import actions
    from rammp_drinking.mug import Gripper, Mug
    from rammp_feeding import record, scene
    from rammp_feeding.arm import Arm, MoveError
    from rammp_feeding.ros import Robot
    record.setup_logging()
    record.session("drink_" + a.command.replace("-", "_"))
    if record.on():                                  # the stages hand over through runs/latest: on a fresh runs dir
        try:                                         # (no feeding bite yet) start one, else every command stops
            record.latest_bite()                     # with feeding's "no bite yet -- rammp perceive first"
        except FileNotFoundError:
            record.bite()
    from rammp_drinking import planner_wait
    robot = planner_wait.install(Robot(name="rammp_drinking", roles=("camera",)))
    rc, end = 0, None
    try:
        c = cmd
        arm = Arm(robot, held=Gripper(camera=c in ("find-handle", "pick", "sip", "drink")))
        s = config.session()
        if s.get("holding") and not config.unmeasured():
            arm.hold(Mug(*actions._held(s), kin=arm.kin))
        if c in ("gripper", "pick", "sip", "put-down", "drink"):
            grip, end = gripper(robot)
        if c == "check":
            rc = check(robot, arm)
        elif c == "state":
            report(robot, arm)
        elif c == "capture":
            q = arm.q()
            if a.name[0] in ("drink_hold", "drink_deliver"):  # holding the cup: level, as the grasp holds it (the
                from rammp_drinking.handle import _level      # planner's HOLD_LEVEL keeps the tilt it starts with)
                T, R = arm.tool(q)
                Rl = _level(R)
                off = float(np.degrees(np.arccos(np.clip((np.trace(Rl.T @ R) - 1) / 2, -1, 1))))
                if off > float(cfg.drinking.level_tol_deg):
                    raise MoveError("the gripper is %.0f deg from level with the cup upright (at most %.0f): pose it "
                                    "level and capture again" % (off, float(cfg.drinking.level_tol_deg)))
                q = arm.ik(T, Rl, q)
                if q is None:
                    raise MoveError("no joints hold this pose level -- pose it a little differently")
                log.info("  levelled by %.1f deg", off)
            p = config.capture(a.name[0], q)
            log.info("  captured %s -> %s", a.name[0], p)
        elif c == "gripper":
            G = cfg.drinking.grasp
            grip(float(G.gripper_open if a.name[0] == "open" else G.gripper_closed))
        elif c == "find-handle":
            from rammp_drinking.handle import find, grasp_poses
            h = find(robot, arm, record.stage("find"))
            for k, (T, R) in grasp_poses(h).items():
                log.info("    %-14s tool (%.3f %.3f %.3f)%s", k, *T, "" if arm.ik(T, R, arm.q()) else "  OUT OF REACH")
        elif c == "pick":
            log.info("  %s", actions.pick_up(robot, arm, grip, out=record.stage("pick"),
                                             start_at=start_at, stop_after=stop_after))
        elif c == "sip":
            from rammp_feeding.face import Face
            wo = True if a.wait_open else (False if a.no_wait_open else None)
            rc = actions.give_sip(robot, arm, Face(), out=record.stage("sip"), wait_open=wo,
                                  pre_approach_wait_s=a.wait_s, start_at=start_at, stop_after=stop_after,
                                  fingers=grip.position)
        elif c == "put-down":
            log.info("  %s", actions.put_down(robot, arm, grip, start_at=start_at, stop_after=stop_after))
        elif c == "drink":
            from rammp_feeding.face import Face
            wo = True if a.wait_open else (False if a.no_wait_open else None)
            log.info("  %s", actions.pick_up(robot, arm, grip, out=record.stage("pick")))
            rc = actions.give_sip(robot, arm, Face(), out=record.stage("sip"), wait_open=wo,
                                  pre_approach_wait_s=a.wait_s, fingers=grip.position)
            log.info("  %s", actions.put_down(robot, arm, grip))
        elif c == "home":
            if config.session().get("holding"):
                raise MoveError("the gripper holds the cup -- rammp-drink put-down")
            actions.home(robot, arm)
        if c in ("pick", "sip", "put-down", "drink", "home"):
            report(robot, arm)
    except (MoveError, RuntimeError, OSError, ValueError) as e:      # (FileNotFoundError is an OSError)
        log.error("\n  STOPPED: %s", e)
        record.event("stopped", command=a.command, reason=str(e))
        rc = 1
    except KeyboardInterrupt:
        log.error("\n  interrupted -- the move in flight was cancelled")
        rc = 1
    finally:
        if end is not None:
            end()
        if getattr(robot, "world_pushed", False):  # the shared planner's own world back, for its other clients
            try:
                scene.restore_world(robot)
            except Exception as e:  # noqa: BLE001
                log.error("  the planner's own world was not restored (%s): it still holds ours", e)
        robot.close()
    record.event("done", command=a.command, rc=rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
