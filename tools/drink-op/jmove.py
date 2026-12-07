"""jmove.py plan|move SPEED J1..J7 (deg): continuous joints 1,3,5,7 unwrapped to the nearest turn from the current
joints; plan = cuRobo plan only (report, nothing moves); move = /go_to_joint_config (direct joint interpolation)."""
import sys, math, time, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from rammp_curobo_interfaces.action import PlanToJoints
from rammp_arm_interfaces.action import GoToJointConfig
from rammp_common_interfaces.srv import AcquireControl
mode, speed = sys.argv[1], float(sys.argv[2]); tdeg = [float(x) for x in sys.argv[3:10]]
rclpy.init(); n = Node("claude_drink_jmove"); cur = {}
def js(m):
    d = dict(zip(m.name, m.position))
    try: cur["q"] = [d["joint_%d" % i] for i in range(1, 8)]
    except KeyError: cur.setdefault("names", list(m.name)); cur["q"] = list(m.position[:7])
n.create_subscription(JointState, "/joint_states", js, qos_profile_sensor_data)
t0 = time.time()
while "q" not in cur and time.time() - t0 < 5: rclpy.spin_once(n, timeout_sec=0.1)
q0 = cur["q"]; deg = lambda v: [round(math.degrees(x), 2) for x in v]
tgt = []
for j, t in enumerate(tdeg):
    r = math.radians(t)
    if j in (0, 2, 4, 6):
        r = q0[j] + math.remainder(r - q0[j], 2 * math.pi)
    tgt.append(r)
print("start ", deg(q0)); print("target", deg(tgt)); print("delta ", [round(a - b, 1) for a, b in zip(deg(tgt), deg(q0))])
def run(client, goal, fb=None):
    client.wait_for_server(timeout_sec=5)
    f = client.send_goal_async(goal, feedback_callback=fb); rclpy.spin_until_future_complete(n, f, timeout_sec=10)
    h = f.result()
    if not h or not h.accepted: print("GOAL REFUSED"); return None
    r = h.get_result_async(); rclpy.spin_until_future_complete(n, r, timeout_sec=180); return r.result().result
if mode == "plan":
    g = PlanToJoints.Goal(); g.target_joints = tgt; g.start_joints = q0
    res = run(ActionClient(n, PlanToJoints, "/rammp_curobo/plan_to_joints"), g)
    if res is None: sys.exit(2)
    pts = res.trajectory.points; print("success", res.success, res.message)
    if pts:
        P = [p.positions for p in pts]
        print("plan travel deg", [round(math.degrees(sum(abs(P[i+1][j]-P[i][j]) for i in range(len(P)-1))), 1) for j in range(7)])
else:
    c = n.create_client(AcquireControl, "/acquire_control"); c.wait_for_service(timeout_sec=5)
    rq = AcquireControl.Request(); rq.owner_id = "claude-session"
    f = c.call_async(rq); rclpy.spin_until_future_complete(n, f, timeout_sec=5); a = f.result()
    print("acquire", a.accepted, a.message)
    g = GoToJointConfig.Goal(); g.target_joints = tgt; g.sender_id = "claude-session"; g.token = a.token; g.speed_scale = speed
    t1 = time.time(); res = run(ActionClient(n, GoToJointConfig, "/go_to_joint_config"), g)
    print("wall %.2fs" % (time.time() - t1))
    if res: print("error_code", res.error_code, res.error_string)
    time.sleep(0.5); cur.clear()
    while "q" not in cur: rclpy.spin_once(n, timeout_sec=0.1)
    print("end", deg(cur["q"]))
