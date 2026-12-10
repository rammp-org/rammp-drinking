# rammp-drinking — Operator Cheatsheet

> **Rule #1:** Never run the `rammp-drink` CLI while Sheppy's `drinking` ROS 2 node is running — only one program should command the arm at a time. Keep another terminal ready with `rammp-stop`.

---

## 1. Emergency Stop & Read-Only Checks (Never Moves the Arm)

```bash
rammp-stop                     # cancel any move in flight safely (arm holds position)
rammp-drink check              # verify arm, cuRobo, SAM3, wrist camera, cup config, poses
rammp-drink state              # print current joints, tool XYZ, and whether cup is held
rammp-drink find-handle        # detect black cup handle & opening from current pose
rammp-drink site show          # show current config & captured poses
```

---

## 2. Drinking CLI — One Command Per Step

Run each step in order, verify the arm, then run the next. State persists automatically between commands (`drink_state.json` & `last_mouth.json`). Make sure the gripper is empty before step 1.

| # | Command | What it does | Underlying slice |
|---|---|---|---|
| 1 | `rammp-drink detect-drink` | Close tips, move to `drink_gaze` hover, segment black handle hole (`SAM3`), save pick plan | `pick --start-at gaze --stop-after find` |
| 2 | `rammp-drink pickup-drink` | Move above/into handle, open grippers (`0.0`) to lock grooves, lift upright & carry to `drink_hold` | `pick --start-at above --stop-after carry` |
| 3 | `rammp-drink face-user` | Rotate cup upright to `drink_deliver` (straw parallel to wrist camera, facing user) | `sip --start-at swing --stop-after swing` |
| 4 | `rammp-drink detect-mouth` | Start MediaPipe open-mouth detection & save 3D lip depth (`last_mouth.json`) | `sip --start-at look --stop-after look` |
| 5 | `rammp-drink approach-drink` | Move straw straight toward user (`10 cm` stop) | `sip --start-at approach --stop-after approach` |
| 6 | `rammp-drink sip-wait` | Hold at mouth for `5.0 s` (`drinking.sip_s`) so user can drink | `sip --start-at sip --stop-after sip` |
| 7 | `rammp-drink retract-drink` | Come straight back to `drink_deliver` & retrace to `drink_hold` | `sip --start-at back --stop-after back` |
| 8 | `rammp-drink place-drink` | Rotate upright back over table & lower cup onto table | `put-down --start-at place --stop-after lower` |
| 9 | `rammp-drink release-drink` | Close grippers (`1.0`), back off out of handle & go to `home` | `put-down --start-at release --stop-after home` |

### Shortcuts & Extra-Fine Bring-Up Stops
```bash
# Steps 8 + 9 together:
rammp-drink putdown-drink

# Complete cycle in one CLI command:
rammp-drink drink

# Split step 2 into individual sub-motions to verify alignment before locking:
rammp-drink pick --start-at above --stop-after pre      # hover in front of handle opening
rammp-drink pick --start-at in --stop-after top         # enter window & rise into upper groove notch
rammp-drink pick --start-at hold --stop-after hold      # open tips (0.0) to lock in grooves
rammp-drink pick --start-at lift --stop-after carry     # lift upright & carry to drink_hold

# Optional timed wait instead of open-mouth wait:
rammp-drink sip --no-wait-open --wait-s 5.0

# Manual gripper & home:
rammp-drink gripper open
rammp-drink gripper close
rammp-drink home
```

---

## 3. ROS 2 / Sheppy Interface (`drinking_node`)

Launched by **Sheppy** (`rammp-deployments/december_2026/sheppy-manifest.yaml`) or standalone via `ros2 launch rammp_drinking drinking.launch.py use_orchestrator:=false`.

### Full Drink Cycle — Single ROS 2 Action Goal (`action_id: 'drink'`)
```bash
ros2 action send_goal /drinking/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'drinking', action_id: 'drink', params_json: '{}'}" \
  --feedback
```
*Runs `pick_up_drink` → `give_sip` → `put_down_drink` in one goal. If the user does not open their mouth before timeout, the cup is still placed back on the table and the arm returns to `home`.*

### Stage-by-Stage ROS 2 Action Goals (Standard Orchestrator Flow)
```bash
# 1. Pick up cup & carry to drink_hold
ros2 action send_goal /drinking/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'drinking', action_id: 'pick_up_drink', params_json: '{}'}" --feedback

# 2. Give one sip (repeat as many times as desired while holding cup)
ros2 action send_goal /drinking/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'drinking', action_id: 'give_sip', params_json: '{}'}" --feedback

# 3. Set cup back down, release & return home
ros2 action send_goal /drinking/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'drinking', action_id: 'put_down_drink', params_json: '{}'}" --feedback
```

### Arbitration Token (Required When Arm Enforces Arbitration Under Sheppy)
The orchestrator acquires/releases the token automatically. When sending manual `ros2 action send_goal` commands while arm arbitration is enforced:
```bash
# Before sending ExecuteAction:
ros2 service call /drinking/acquire_control rammp_common_interfaces/srv/AcquireControl \
  "{owner_id: 'drinking', token: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"

# After ExecuteAction finishes:
ros2 service call /drinking/release_control rammp_common_interfaces/srv/ReleaseControl \
  "{token: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"
```

### Status & Diagnostics
```bash
ros2 topic echo /drinking/status           # JSON: state, action, registered, mock
ros2 action list | grep drinking
```

---

## 4. Quick Reconfiguration & Pose Capture

```bash
# Inspect drinking config & poses:
rammp-drink site show

# Tune drinking settings (saves timestamped local.yaml backup automatically):
rammp-drink site set --drink-sip 5.0 --drink-stop 0.10 --drink-rise 0.085 --drink-dz 0.0
rammp-drink site set --cup-prompts "black handle,black cup handle,cup handle,mug handle"

# Re-capture drinking poses (if cup moved):
rammp-drink capture home              # home pose
rammp-drink capture drink_gaze        # cup-handle hover pose
rammp-drink capture drink_hold        # upright carry pose (auto-leveled)
rammp-drink capture drink_deliver     # user-facing delivery pose (auto-leveled)
rammp-drink capture drink_scan        # optional (the can): the wrist camera over the whole table
```
