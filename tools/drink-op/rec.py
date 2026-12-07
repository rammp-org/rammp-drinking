"""rec.py OUTDIR SECONDS: passive recorder, no motion. /gripper_state and /ee_state (pose + wrench) every message to CSV,
scene camera (compressed) and wrist camera at ~5 Hz to JPEG. Stops after SECONDS or when OUTDIR/stop exists."""
import sys, os, time, rclpy, numpy as np, cv2
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from rammp_arm_interfaces.msg import GripperState, EeState
out, dur = sys.argv[1], float(sys.argv[2]); os.makedirs(out + "/scene", exist_ok=True); os.makedirs(out + "/wrist", exist_ok=True)
rclpy.init(); n = rclpy.create_node("claude_drink_rec")
gf = open(out + "/gripper.csv", "w"); gf.write("t,position,effort,current\n")
ef = open(out + "/ee.csv", "w"); ef.write("t,x,y,z,qx,qy,qz,qw,fx,fy,fz,tx,ty,tz\n")
last = {"s": 0.0, "w": 0.0}
def g(m): gf.write("%.4f,%.4f,%.4f,%.4f\n" % (time.time(), m.position, m.effort, m.current))
def e(m):
    p, o, f, q = m.pose.position, m.pose.orientation, m.wrench.force, m.wrench.torque
    ef.write("%.4f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n" % (time.time(), p.x, p.y, p.z, o.x, o.y, o.z, o.w, f.x, f.y, f.z, q.x, q.y, q.z))
def s(m):
    t = time.time()
    if t - last["s"] < 0.2: return
    last["s"] = t; open(out + "/scene/%.2f.jpg" % t, "wb").write(bytes(m.data))
def w(m):
    t = time.time()
    if t - last["w"] < 0.2: return
    last["w"] = t; a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)
    if m.encoding.lower().startswith("rgb"): a = a[..., ::-1]
    cv2.imwrite(out + "/wrist/%.2f.jpg" % t, a)
n.create_subscription(GripperState, "/gripper_state", g, qos_profile_sensor_data)
n.create_subscription(EeState, "/ee_state", e, qos_profile_sensor_data)
n.create_subscription(CompressedImage, "/scene_camera/color/image_raw/compressed", s, qos_profile_sensor_data)
n.create_subscription(Image, "/wrist_camera/color/image_raw", w, qos_profile_sensor_data)
t0 = time.time()
while time.time() - t0 < dur and not os.path.exists(out + "/stop"): rclpy.spin_once(n, timeout_sec=0.05)
gf.close(); ef.close(); print("rec done", out)
