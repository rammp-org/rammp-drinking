# rammp-drinking — Operator Cheatsheet (`v0.2.52`)

> **Rule #1:** Never run the `rammp-drink` CLI while Sheppy's `sheppy-drinking` ROS 2 node is running — only one program may command the arm at a time. Keep a second terminal ready with `rammp-stop`.
> **Default vessel (`0.2.52`):** `drinking.vessel: can` (round soda cans / cups, closing squeeze `0.35` at `force: 0.0`, `80 mm` grip floor, `0.045 m/s` push, `220 mm` lift, mouth stop `15 cm` short / `-6 cm` Z, `meal_mode` direct handoff, and lazy `/scene_camera` subscriptions). Set `RAMMP_SET=drinking.vessel=mug` (or in `local.yaml`) to switch to the legacy handled-mug mode.

![rammp-drinking End-to-End Pipeline](docs/assets/pipeline.svg)

---

## 1. Emergency Stop & Read-Only Checks (Never Moves the Arm)

```bash
rammp-stop                     # cancel any move in flight safely (arm holds position)
rammp-drink check              # verify arm, cuRobo, SAM3, wrist camera, cup config, poses
rammp-drink state              # print current joints, tool XYZ, and whether vessel is held
rammp-drink find-handle        # READ-ONLY: detect active vessel (can or mug handle) from current pose
rammp-drink site show          # show current config & captured poses
```

---

## 2. Vessel Mode Quick Reference (`can` vs `mug`)

| Setting | `drinking.vessel: can` (Default, `0.2.52`) | `drinking.vessel: mug` (Handled Cup) |
| --- | --- | --- |
| Primary look | `drink_scan` (or skipped via `meal_direct` inside `meal_mode`) | `drink_gaze` / tracked-cup computed gaze |
| Perception | `SAM3` + `round_fit` silhouette (far + close `can_pre` check `≤60 mm`) | `model_sam3` (local ONNX + SAM3) + close-up `pre_recal` |
| Grip height | `max(70% H, 80 mm)`, capped at `H - 25 mm` | `table_z + mug.handle_centre_above_bottom_m` |
| Grasp action | **Close** fingers to `0.35` (`force: 0.0`, `0.045 m/s`, `15 N` guard) | **Open** fingers to `0.0` inside handle opening |
| Release action | **Open** fingers to `0.0` | **Close** fingers to `1.0` |
| Lift clearance | `220 mm` (clears `190 mm` fork holder + `20 mm` cuRobo pad) | `grasp.lifted_m` (`233 mm`) |
| Mouth delivery | `stop_m: 0.15` (`15 cm` short), `aim_dz_m: -0.06` (`6 cm` below) | `stop_m: 0.15`, `aim_dz_m: -0.06` (site-tunable) |

![Can Grasp Geometry](docs/assets/can_grasp_geometry.svg)

---

## 3. Drinking CLI — One Command Per Step

Run each step in order, verify the arm, then run the next. State persists in `/srv/rammp_feeding/config/drink_state.json` & `last_mouth.json`. Ensure the gripper is empty before step 1.

| # | Command | What it does | Underlying slice |
| --- | --- | --- | --- |
| 1 | `rammp-drink detect-drink` | Move to `drink_scan` (or `drink_gaze`), locate can/handle, choose stand-clear approach, save pick plan | `pick --start-at gaze --stop-after find` |
| 2 | `rammp-drink pickup-drink` | Move `above` → `pre` → close recal → reach `in` → squeeze/lock → lift & carry level to `drink_hold` | `pick --start-at above --stop-after carry` |
| 3 | `rammp-drink face-user` | `HOLD_LEVEL` swing from `drink_hold` to `drink_deliver` facing user | `sip --start-at swing --stop-after swing` |
| 4 | `rammp-drink detect-mouth` | MediaPipe open-mouth detection & save 3D lip depth (`last_mouth.json`) | `sip --start-at look --stop-after look` |
| 5 | `rammp-drink approach-drink` | Move vessel straight toward mouth (`15 cm` short, `-6 cm` Z) | `sip --start-at approach --stop-after approach` |
| 6 | `rammp-drink sip-wait` | Hold steady at mouth for `5.0 s` (`drinking.sip_s`) | `sip --start-at sip --stop-after sip` |
| 7 | `rammp-drink retract-drink` | Straight back to `drink_deliver` & retrace to `drink_hold` | `sip --start-at back --stop-after back` |
| 8 | `rammp-drink place-drink` | `HOLD_LEVEL` carry back over table & lower vessel straight onto table | `put-down --start-at place --stop-after lower` |
| 9 | `rammp-drink release-drink` | Release gripper, back straight out, rise `+20 cm` & return `home` | `put-down --start-at release --stop-after home` |

### Shortcuts & Fine-Grained Bring-Up Stops

```bash
# Combine steps 8 + 9:
rammp-drink putdown-drink

# Complete cycle in one CLI command:
rammp-drink drink

# Switch temporarily to mug mode for one run:
RAMMP_SET="drinking.vessel=mug" rammp-drink drink

# Split pickup into individual sub-motions to verify alignment before squeezing:
rammp-drink pick --start-at above --stop-after pre      # hover in front of can / handle
rammp-drink pick --start-at in --stop-after top         # reach round can (or enter handle window)
rammp-drink pick --start-at hold --stop-after hold      # squeeze can (0.35) / open in handle (0.0)
rammp-drink pick --start-at lift --stop-after carry     # lift upright & carry level to drink_hold

# Timed wait instead of open-mouth wait:
rammp-drink sip --no-wait-open --wait-s 5.0

# Manual gripper & home:
rammp-drink gripper open
rammp-drink gripper close
rammp-drink home
```

---

## 4. ROS 2 / Sheppy Interface (`drinking_node`)

Launched by **Sheppy** (`rammp-deployments/december_2026/sheppy-manifest.yaml` — `rammp_drinking_docker` pinned to `0.2.52`, `rammp_drinking_latest` on `:latest`) or standalone via `ros2 launch rammp_drinking drinking.launch.py use_orchestrator:=false`.

On the touchscreen (with `drinking.sip.panel.use: true`), an empty gripper shows only **`drink`** (beside feeding's `meal_mode` and `reset_meal`); `give_sip` and `put_down_drink` appear only while a drink is held.

### Full Drink Cycle — Single ROS 2 Action Goal (`action_id: 'drink'`)

```bash
ros2 action send_goal /drinking/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'drinking', action_id: 'drink', params_json: '{}'}" \
  --feedback
```

*Runs `pick_up_drink` → `give_sip` → `put_down_drink` in one goal. If the user does not open their mouth before timeout, the vessel is safely returned to the table and the arm returns `home`.*

### Stage-by-Stage ROS 2 Action Goals (Standard Orchestrator Flow)

```bash
# 1. Pick up drink & carry to drink_hold
ros2 action send_goal /drinking/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'drinking', action_id: 'pick_up_drink', params_json: '{}'}" --feedback

# 2. Give one sip (repeatable while holding the drink)
ros2 action send_goal /drinking/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'drinking', action_id: 'give_sip', params_json: '{}'}" --feedback

# 3. Put drink back on table, release & return home
ros2 action send_goal /drinking/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'drinking', action_id: 'put_down_drink', params_json: '{}'}" --feedback
```

### Arbitration Token (Required When Sending Manual Goals Under Sheppy)

```bash
# Before ExecuteAction:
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
docker logs --tail 50 sheppy-drinking      # live container logs on robot
```

---

## 5. Quick Reconfiguration & Pose Capture

```bash
# Inspect drinking config & captured poses:
rammp-drink site show

# Tune drinking settings (writes timestamped local.yaml backup automatically):
rammp-drink site set --drink-sip 5.0 --drink-stop 0.15 --drink-rise 0.085 --drink-dz -0.06

# Override any yaml key for a single CLI test (no file edits):
RAMMP_SET="drinking.can.grip.squeeze_to=0.35,drinking.can.grip_min_m=0.080" rammp-drink drink

# Capture / update poses (state stored in /srv/rammp_feeding/config/):
rammp-drink capture home              # shared home pose
rammp-drink capture drink_scan        # high table overview for can finding (recommended)
rammp-drink capture drink_gaze        # closer drink gaze (fallback / mug mode)
rammp-drink capture drink_hold        # upright carry pose (auto-leveled)
rammp-drink capture drink_deliver     # user-facing delivery pose (auto-leveled)
```
