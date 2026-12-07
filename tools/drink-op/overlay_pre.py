"""overlay_pre.py OUT: wrist frame with the closed fingers line (tool z axis) at the handle face and the window outline (engine geometry) drawn. No motion."""
import sys, time, json, numpy as np, cv2, rclpy
from rammp_drinking import config
from rammp_drinking.actions import _held
from rammp_feeding.arm import Arm
from rammp_feeding.ros import Robot
from rammp_drinking.mug import Gripper
from sensor_msgs.msg import Image, CameraInfo
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
h, tz = _held(config.session())
robot = Robot(name="claude_overlay", roles=("camera",)); arm = Arm(robot, held=Gripper(tz, h))
n = robot.node; g = {}
n.create_subscription(Image, "/wrist_camera/color/image_raw", lambda m: g.__setitem__("im", m), qos_profile_sensor_data)
n.create_subscription(CameraInfo, "/wrist_camera/color/camera_info", lambda m: g.__setitem__("ci", m), qos_profile_sensor_data)
t0 = time.time()
while ("im" not in g or "ci" not in g) and time.time() - t0 < 8: time.sleep(0.1)
m = g["im"]; img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3).copy()
K = np.array(g["ci"].k).reshape(3, 3)
wm = json.load(open("/config/wrist_mount.json")); c = np.array(wm["camera_in_tool_m"]); Rc = Rotation.from_quat(wm["rotation_quat_xyzw"]).as_matrix()
T, R = arm.tool(arm.q()); Rcam = R @ Rc; cam = T + R @ c
def px(p):
    v = Rcam.T @ (np.asarray(p) - cam); u = K @ v / v[2]; return int(round(u[0])), int(round(u[1])), v[2]
W = config.D().handle.window_m; hx, hy, hz = h.R[:, 0], h.R[:, 1], h.R[:, 2]
corners = [h.p + a * W[0] / 2 * hx + b * W[1] / 2 * hy for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
pts = [px(p)[:2] for p in corners]
cv2.polylines(img, [np.array(pts, np.int32)], True, (0, 255, 0), 1)
cw = px(h.p); cv2.drawMarker(img, cw[:2], (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
d_face = float((h.p - T) @ R[:, 2])                         # face depth along the tool axis
fl = px(T + R[:, 2] * d_face); cv2.drawMarker(img, fl[:2], (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
off = h.p - (T + R[:, 2] * d_face)
print("tool", np.round(T, 4).tolist(), "face %.3f m ahead; fingers line at the face vs window centre (engine geometry): up %.1f mm, across (tool x) %.1f mm" % (d_face, 1000 * off @ hx, 1000 * off @ R[:, 0]))
print("window centre px", cw[:2], "fingers line px", fl[:2], "corners px", pts)
raw = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
blue = (hsv[..., 0] > 95) & (hsv[..., 0] < 125) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)
row = min(max(fl[1], 0), m.height - 1)
c = np.where(blue[row])[0]; runs = np.split(c, np.where(np.diff(c) > 1)[0] + 1) if len(c) else []
runs = [r for r in runs if len(r) > 3]
pxmm = (pts[1][0] - pts[0][0]) / (1000 * W[1])
if len(runs) >= 2:
    left_in, right_in = int(runs[0][-1]), int(runs[-1][0])
    wc = 0.5 * (left_in + right_in)
    err = (fl[0] - wc) / pxmm
    print("ROW %d posts inner %d..%d (%.1f mm) window centre px %.1f fingers px %d: fingers %.1f mm to image-RIGHT (-y) of the window centre; %.2f px/mm" % (row, left_in, right_in, (right_in - left_in) / pxmm, wc, fl[0], err, pxmm))
    cv2.line(img, (int(wc), 0), (int(wc), m.height - 1), (255, 0, 255), 1)
else:
    print("ROW %d: posts not found, runs %s" % (row, [(int(r[0]), int(r[-1])) for r in runs]))
cv2.line(img, (fl[0], 0), (fl[0], m.height - 1), (0, 0, 255), 1)
tp = px(T + R[:, 2] * 0.0479); print('TIPPX projected closed-fingertip centre px', tp[:2], 'depth %.3f' % tp[2])
cv2.imwrite(sys.argv[1], img); cv2.imwrite(sys.argv[1].replace(".jpg", "_raw.jpg"), np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3))
