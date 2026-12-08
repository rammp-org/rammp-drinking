"""The shared planner's "busy" answer waited out, not taken for a path it could not find.

RAMMP-CuRobo plans one request at a time and answers any other that comes meanwhile at once, unsuccessful, with
"planner busy -- one plan at a time"; rammp_feeding.ros reports every unsuccessful answer as "cuRobo found no
collision-free path: <its message>", and Arm.travel raises that as a PlanError. On Snorlax (2026-12-07 05:41 UTC) the
carry to drink_hold failed so while other clients' plans ran back to back (sheppy-planner's log: a plan every 0.6-1.6
s for 9 s, in worlds of 23-24 boxes, not drinking's 27). drinking plans one request at a time itself (Arm.travel's
re-plans each wait for the answer), so the requests it collides with are others'.

install(robot): the robot's plan_pose and plan_joints asked again while the answer is "busy", every retry_s, for at most
drinking.planner_busy_wait_s (10 s; 0: as before), robot.check() between (a cancel ends the wait); still busy, a
RuntimeError that says so (Arm.travel: a PlanError, nothing moved), never "no collision-free path".
"""

from __future__ import annotations

import functools
import logging
import time

log = logging.getLogger("rammp")
BUSY = "busy"
DEFAULT_WAIT_S = 10.0


def busy(e: BaseException) -> bool:
    return BUSY in str(e).lower()


def wait_s() -> float:
    from rammp_drinking.config import D
    v = D().get("planner_busy_wait_s", DEFAULT_WAIT_S)
    return DEFAULT_WAIT_S if v is None else float(v)


def patient(plan, robot, retry_s: float = 0.25, clock=time.monotonic, sleep=time.sleep):
    """plan (a robot's plan_pose / plan_joints) asked again while the planner answers busy (see the module)."""
    @functools.wraps(plan)
    def call(*a, **kw):
        most = wait_s()
        t0, n = clock(), 0
        while True:
            try:
                out = plan(*a, **kw)
            except RuntimeError as e:
                if not busy(e) or most <= 0:
                    raise
                n += 1
                if clock() - t0 >= most:
                    said = str(e).split("collision-free path:", 1)[-1].strip()   # (its own words, not ros.py's frame)
                    raise type(e)("the planner stayed busy with another client's plans for %.0f s (%d asks; it said: "
                                  "%s) -- not a missing path; try again" % (most, n, said)) from e
                if n == 1:
                    log.info("    the planner is busy with another plan: asking again for up to %.0f s", most)
                check = getattr(robot, "check", None)
                if check is not None:
                    check()
                sleep(retry_s)
                repush = getattr(robot, "_repush_world", None)
                if callable(repush):
                    repush()
                continue
            if n:
                from rammp_feeding import record
                log.info("    the planner answered after %d busy answer(s), %.1f s", n, clock() - t0)
                record.event("planner_busy", asks=n, waited_s=round(clock() - t0, 2))
            return out
    call.patient = True
    return call


def install(robot):
    """robot's plan_pose and plan_joints made patient (patient), once. -> robot."""
    for name in ("plan_pose", "plan_joints"):
        f = getattr(robot, name, None)
        if f is not None and not getattr(f, "patient", False):
            setattr(robot, name, patient(f, robot))
    return robot
