import numpy as np
from rammp_drinking import config
from rammp_drinking.actions import _held
from rammp_drinking.handle import grasp_poses
from rammp_drinking.mug import Gripper
from rammp_feeding.arm import Arm, max_step
from rammp_feeding.ros import Robot
G = config.D().grasp
h, tz = _held(config.session()); P = grasp_poses(h)
arm = Arm(Robot(name="claude_chain_best", roles=("camera",)), held=Gripper(tz, h)); q0 = np.array(arm.q())
above = (P["pre"][0] + np.array([0, 0, float(G.rise_m)]), P["pre"][1])
def chain(q):
    ms = [arm.margin(q)]; per = []
    for dz in np.arange(float(G.rise_m) - 0.01, -0.001, -0.01):
        q = arm.ik(P["pre"][0] + np.array([0, 0, dz]), P["pre"][1], q)
        if q is None: return None
        ms.append(arm.margin(q))
    qpre = q
    for k in ("inside_bottom", "inside_top", "lifted"):
        q = arm.ik(*P[k], q)
        if q is None: return None
        ms.append(arm.margin(q))
    return min(ms), qpre, q
rng = np.random.default_rng(1); res = []
seeds = [q0, np.array([41.31, -83.32, 155.36, -95.85, -46.17, -83.47, 83.87])] + [q0 + rng.normal(0, 35, 7) for _ in range(150)]
for sd in seeds:
    qa = arm.ik(*above, list(sd))
    if qa is None: continue
    c = chain(qa)
    if c: res.append((c[0], qa, c[1], c[2]))
res.sort(key=lambda r: -r[0])
seen = []
for m, qa, qp, ql in res:
    if any(max_step(qa, s) < 5 for s in seen): continue
    seen.append(qa); print("min margin %.1f step-from-gaze %.0f above %s pre %s lifted %s" % (m, max_step(list(q0), qa), np.round(qa, 2).tolist(), np.round(qp, 1).tolist(), np.round(ql, 1).tolist()))
    if len(seen) >= 4: break
