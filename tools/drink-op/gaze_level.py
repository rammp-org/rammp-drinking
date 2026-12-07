"""gaze_level.py HX HY HZ [BACK UP SIDE]: a level-camera gaze at the handle; IK from seeds; checks. No motion."""
import sys, json, math, numpy as np
from rammp_drinking import config  # noqa
from rammp_drinking.handle import Handle
from rammp_drinking.mug import Gripper
from rammp_feeding.arm import Arm, MoveError, densify
from rammp_feeding.ros import Robot
from scipy.spatial.transform import Rotation
h = np.array([float(v) for v in sys.argv[1:4]])
back, up, side = (float(v) for v in (sys.argv[4:7] if len(sys.argv) > 6 else (0.22, 0.25, -0.02)))
wm = json.load(open("/config/wrist_mount.json")); c = np.array(wm["camera_in_tool_m"]); Rc = Rotation.from_quat(wm["rotation_quat_xyzw"]).as_matrix()
cam = h + np.array([-back, side, up])
zc = (h - cam) / np.linalg.norm(h - cam)                    # camera optical axis, world
xc = np.cross(zc, [0, 0, 1.0]); xc /= np.linalg.norm(xc)    # image right: horizontal
yc = np.cross(zc, xc)                                       # image down
if yc[2] > 0: xc, yc = -xc, -yc
Rcam = np.column_stack([xc, yc, zc]); R = Rcam @ Rc.T; T = cam - R @ c
STAND = np.array([0.502, 0.040])
z = np.array([-1.0, 0.0, 0.0]); x = np.array([0, 0, 1.0]); cup = Handle(h, np.column_stack([x, np.cross(z, x), z]))
robot = Robot(name="claude_gaze_level", roles=("camera",)); arm = Arm(robot, held=Gripper(0.168, cup, camera=True))
q0 = list(arm.q()); G = config.D().grasp
seeds = [q0, [43.1, -63.23, 159.88, -81.26, -33.36, -79.29, 102.56], [49.455, -71.688, 152.917, -44.14, -41.861, -108.663, 70.46], *G.ik_seeds_deg]
sols = [q for q in (arm.ik(T, R, s) for s in seeds) if q is not None]
print("camera", np.round(cam, 3).tolist(), "axis", np.round(zc, 3).tolist(), "down %.1f deg" % math.degrees(math.asin(-zc[2])), "tool", np.round(T, 3).tolist(), "sols", len(sols))
if not sols: sys.exit(1)
def step(a, b): return max(abs((x - y + 180) % 360 - 180) for x, y in zip(a, b))
q = min(sols, key=lambda s: step(q0, s))
Tq, Rq = arm.tool(q); Rcq = Rq @ Rc
roll = math.degrees(math.asin(np.clip(Rcq[:, 0] @ [0, 0, 1.0], -1, 1)))
print("q", np.round(q, 2).tolist(), "margin %.1f" % arm.margin(q), "image-x tilt from horizontal %.2f deg" % roll)
qs = densify([q0, q], 2.0)
hz = sorted((float(np.hypot(*(arm.tool(s)[0][:2] - STAND))), float(arm.tool(s)[0][2])) for s in qs)[0]
print("direct path closest to stand %.3f m (tool z %.3f), lowest tool z %.3f" % (hz[0], hz[1], min(arm.tool(s)[0][2] for s in qs)))
try: arm.check_world([q0, q], "direct gaze"); print("check_world: OK")
except MoveError as e: print("check_world:", e)
