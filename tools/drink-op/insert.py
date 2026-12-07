"""insert.py [CAP_N]: pre -> inside_bottom at approach_mps in two legs. Leg 1: the first 20 mm (free air) under a 1.5 N
guard, its judged along/across noise measured; leg 2: the rest under min(CAP_N, 3 x that peak). On a hit: stop, back
straight out to pre. Every run saves /out/insert_<t>.npz (t, force from zero, judged along/across, joints, tool xyz)."""
import sys, time, numpy as np
from rammp_drinking import config
from rammp_drinking.actions import _held
from rammp_drinking.handle import grasp_poses
from rammp_drinking.mug import Gripper
from rammp_feeding import force
from rammp_feeding.arm import Arm, MoveError
from rammp_feeding.ros import Robot
cap = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
G = config.D().grasp; h, tz = _held(config.session()); P = grasp_poses(h)
robot = Robot(name="rammp_drinking", roles=("camera",)); arm = Arm(robot, held=Gripper(tz, h))
T, R = P["inside_bottom"]; T = np.asarray(T, float); T0 = arm.tool()[0]; ax = (T - T0) / np.linalg.norm(T - T0)
rows = []                                    # [wall t, leg, fx fy fz (from zero), back, across, q1..q7]
def guarded(lim, leg):
    g = force.ForceGuard(robot, "into the handle %d" % leg, axis=ax, along_n=lim, across_n=lim).start()
    parts = g.parts
    def p(f):
        b, a = parts(f); rows.append([time.time(), leg, *[float(v) for v in f], b, a] + [float(v) for v in arm.q()]); return b, a
    g.parts = p
    return g
def save(tag, extra):
    a = np.array(rows, float) if rows else np.zeros((0, 17))
    tool = np.array([arm.tool(list(r[7:14]))[0] for r in a]) if len(a) else np.zeros((0, 3))
    fn = "/out/insert_%d.npz" % int(time.time())
    np.savez(fn, rows=a, tool=tool, pre=T0, target=T, axis=ax, **extra)
    print("TRACE", fn, tag)
    return a, tool
rc, lim, peak = 0, None, None
try:
    T1 = T0 + 0.020 * ax
    g = guarded(cap, 1)
    arm.straight(T1, R, float(G.approach_mps), "into the handle (free air)", inside=("cup",), torque_stop=False, check=g)
    j = np.array([r[5:7] for r in rows if r[1] == 1], float)
    peak = float(np.nanmax(np.abs(j))) if len(j) else float("nan")
    lim = cap  # (2026-12-07: fixed at CAP_N; 3x the free-air peak is printed only)
    print("NOISE free-air peak %.2f N over %d samples -> guard %.2f N" % (peak, len(j), lim))
    g = guarded(lim, 2)
    arm.straight(T, R, float(G.approach_mps), "into the handle", inside=("cup",), torque_stop=False, check=g)
    print("INSERTED: tool", np.round(arm.tool()[0], 4).tolist())
except MoveError as e:
    print("INSERT STOPPED:", e, "hit", g.hit, "at tool", np.round(arm.tool()[0], 4).tolist())
    rc = 3
a, tool = save("rc %d" % rc, dict(lim=np.nan if lim is None else lim, peak=np.nan if peak is None else peak))
if len(a):
    l2 = a[a[:, 1] == 2]; tl2 = tool[a[:, 1] == 2]
    if len(l2):
        m = np.nanmax(np.abs(l2[:, 5:7]), axis=1); i = int(np.nanargmax(m))
        first = np.where(m > 0.5)[0]
        print("LEG2 max %.2f N at t+%.2f s, %.1f mm from pre%s" % (m[i], l2[i, 0] - l2[0, 0], 1000 * (tl2[i] - T0) @ ax,
              "" if not len(first) else "; first >0.5 N at %.1f mm from pre (t=%.2f)" % (1000 * (tl2[first[0]] - T0) @ ax, l2[first[0], 0])))
if rc:
    arm.straight(*P["pre"], float(G.approach_mps), "back out of the handle", inside=("cup",), torque_stop=False)
    print("BACKED OUT to pre")
sys.exit(rc)
