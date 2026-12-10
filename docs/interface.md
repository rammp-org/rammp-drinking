# rammp_drinking: interface

**Rung:** ad-hoc · **Tier:** experimental

## What it does

One node, a capability engine (`rammp-kitchen-capability-engines`' `CapabilityEngine`, engine id `drinking`). It
registers with the orchestrator and moves the arm only in an action the orchestrator starts, at the user's request:
pick the cup up, give one sip, put the cup down. Nothing moves when it starts, and nothing moves between actions.

## Publishes

| Topic | Type | Rate | Meaning |
| --- | --- | --- | --- |
| `/drinking/status` | `std_msgs/String` | 1 Hz and on change | Health: JSON `state` (idle, executing, paused), `action`, `instance_id`, `mode`, `registered`, `mock` |
| `/setpoint/gripper` | `rammp_arm_interfaces/GripperSetpoint` | 50 Hz while it moves the fingers | The gripper, through the engine library (`self.arm.gripper`): 1 closed (into the handle, and letting go), 0 open (holding it from inside) |
| `/reset` | `std_msgs/Empty` | once per action | The planner's own world back, as each action ends |

## Subscribes

Only while an action runs (each action's subscriptions are destroyed as it ends).

| Topic | Type | Required | Meaning |
| --- | --- | --- | --- |
| `/arm/robot_description` | `std_msgs/String` | yes | The arm's model, rooted at `arm_mount` |
| `/joint_states` | `sensor_msgs/JointState` | yes | `arm_joint_1..7` |
| `/control_status` | `rammp_common_interfaces/ControlStatus` | yes | The e-stop |
| `/gripper_state` | `rammp_arm_interfaces/GripperState` | yes | The fingers, while the gripper moves |
| `/ee_state` | `rammp_arm_interfaces/EeState` | only with a force switch on (below) | The driver's estimate of the force on the tool; stale or NaN: the move that needs it is refused |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | yes | The wrist camera's frames |
| `/wrist_camera/color/image_raw`, `.../depth/image_rect_raw`, `.../color/camera_info` | `sensor_msgs/Image`, `CameraInfo` | yes | The wrist camera (topics: the selected camera profile) |

## Calls

| Name | Type | Served by | Use |
| --- | --- | --- | --- |
| `/execute_joint_trajectory` | `rammp_arm_interfaces/action/ExecuteJointTrajectory` | `arm` | Every move, in position control; cancelled to stop. In joint impedance only with `delivery.hold.use` (or `approach_impedance`) |
| `/set_contact_thresholds` | `rammp_arm_interfaces/srv/SetContactThresholds` | `arm` | Only with `delivery.sensitive_contact`: SENSITIVE for the approach and the sip, DEFAULT after (on an error or a cancel too) |
| `/rammp_curobo/plan_to_joints` | `rammp_curobo_interfaces/action/PlanToJoints` | `planner` | Free-space paths with the gripper empty |
| `/rammp_curobo/plan_to_pose` | `rammp_curobo_interfaces/action/PlanToPose` | `planner` | Every path that carries the cup, `HOLD_LEVEL` |
| `/rammp_curobo/set_world` | `rammp_curobo_interfaces/srv/SetWorld` | `planner` | Our world while an action plans: `/config/drink_world.yaml`, read by the planner at `/feeding/drink_world.yaml`. Legacy path with `planner.world_via: file` |
| `/rammp_curobo/update_scene` | `rammp_curobo_interfaces/srv/UpdateScene` (RAMMP-CuRobo 2.1) | `planner` | The same boxes with rammp_feeding's `planner.world_via: update_scene`, the default: the whole list each push, names prefixed `drinking_` but `pedestal`; no file, no mount; `/reset` clears them |
| `/perception/sam3/detect` | `rammp_perception_interfaces/srv/Detect` | `sam3` | The cup's handle (boxes and masks) |

## Force switches

rammp-feeding's force switches (its `docs/interface.md`, "Force switches") apply to the drink through
`drinking.delivery`, plus drinking's own below. All are off by default: with every one off nothing reads `/ee_state`
and the drink runs as before. None has been tried on a robot yet.

| Setting | Default | On |
| --- | --- | --- |
| `drinking.set_down.use` | `false` | Setting the cup down: the force back up the way down over `along_n` (2.5 N) within `landed_within_m` (15 mm) of where it stood = landed (it lets go there; the fingers come out of the handle that much higher); higher, or across over `across_n` (3 N): stopped, the cup still held, reported |
| `drinking.set_down.touch` | `false` | The set-down by touch (needs no other switch): fast to `slow_last_m` (30 mm) above a `window_m` (35 mm) round where the cup should land (where it stood + the hang the lift measured, 0 without `touch_bar`), then at `slow_mps` (10 mm/s) by rammp-feeding's `force.touch`: landed where the force back up changes by `weight_fraction` (0.5) x `mug.weight_n` (else `along_n` 2.5 N) over a few mm (the moving baseline; the fast part's guard against its force 0.05-0.1 s before, `fast_baseline_s`). Logs "the cup landed N mm from where its hang puts it". Then the fingers lowered to `release_m` (6 mm) under where they held the bar (however low the cup hung) before they close; the session's handle where it now stands. Met above the window, across, or nothing by `window_m` under it: stopped, still held |
| `drinking.set_down.yaw_back_deg`, `offset_m` | `0.0`, `[0, 0]` | Applied with or without the switches above: the set-down turned this far about the vertical through the handle and moved this far (base x, y), against the cup's walk per cycle. `rammp kit calc cup-walk` proposes them from the handle found before and after a set-down |
| `drinking.touch_bar.use` | `false` | The closed fingers up from `inside_bottom` to the handle's top bar by touch (at most `extra_m` 20 mm past `inside_top`; met more than `within_m` 25 mm short: refused), stopped where the force back down changes by `weight_fraction` x `mug.weight_n` (else `along_n` 1 N), backed off `back_off_m` (3 mm): the fingers open there and the session's handle moves to it (the found one kept as `found_handle`). The lift then starts by touch: its travel until the cup's weight is carried (at most `hang_max_m` 40 mm) is the hang, kept for the set-down |
| `drinking.lift_check` | `use: false` | Now the lift starts by touch (rammp-feeding's `force.touch`, its moving baseline) at `mps` (10 mm/s) for at most `probe_m` (40 mm): the cup's weight coming onto the fingers is a change down on the tool of `weight_fraction` x `mug.weight_n` (else `min_n` 1.5 N) over a few mm, at least the opened fingers' push on the handle (read at the hold's pose before and after they open) + `push_margin_n` (0.5 N). Not felt: stopped there, still held, reported. No longer a level compared before and after the whole lift: the estimate's bias changes with the pose (Snorlax: ~0.1 N per mm on one vertical descent, 0.008-0.017 N per mm between holds in a bag fit, mostly horizontal; the cause not settled), up to several newtons over 150-185 mm. Its travel is the hang, kept for the set-down. `settle_s` is gone |
| `drinking.handle.z_from_table` | `false` | The found handle moved up its own face to the table's height + `mug.handle_centre_above_bottom_m` (refused without the table's height); across and its turn as found |
| `drinking.grasp.release_position`, `release_speed` | `null` | Letting go after the set-down: the fingers to this position at this speed (null: `gripper_closed` at the gripper's own speed) |
| `drinking.release_check.use` (+ `max_n` 1 N) | `false` | After the set-down, the fingers backed out in front of the handle: the force on the tool against the empty fingers' reading at the same place before the pick (no pose drift between the two). More than `max_n` apart: the cup still hangs on them, stopped there, reported (`rammp kit eval drink`: "cup let go") |
| `drinking.grasp.hold_settle` | `window_s: 0.5`, `band: 0.01`, `timeout_s: 3.0` | **On by default** (not a force switch: it only reads the fingers' position). The hold is judged where the fingers come to rest after they open in the handle, not where the gripper's loop ended: still moving after `timeout_s`, a miss (closed, backed out). `window_s: 0` judges the one reading, as before |
| `drinking.grasp.held_check` | `use: true`, `tol: 0.05`, `put_down: true` | **On by default** (reads only the fingers' position). The fingers against the hold value kept at the pick (`held_at`; rammp-feeding's `utensil.pick.held_check` rule): more than `tol` off, or open within `lock_margin`, the action fails (`CupLost`, event `cup_held`). Checked at the end of the lift, before the swing to the user, before the approach and, with `put_down`, before the set-down moves (refused there, nothing moved; the session no longer holds the cup: pick_up_drink again). Open: the session no longer holds the cup. No position served: not checked, logged |
| `drinking.mug.weight_n` | `null` | The cup's weight on the arm (N): the thresholds above as fractions of it |
| `drinking.mug.straw_radius_m` | `0.006` | A bent straw: its part from the cup's axis out to `tip_in_tool_m`, where the tip is outside the cup's cylinder, carried as spheres this thick (+ `padding_m`) in every check and in the stand's growth (`null`: none) |
| `drinking.stand.grow_carried` | `false` | While the cup is carried, the planner's copies of the fork's stand and its column grown by the cup's reach from the tool (`Mug.reach`). On a plan failure, `actions.carry` runs a three-step fallback cascade (full growth trimmed for start/goal arm spheres → half growth with arm clearance → ungrown; our own carried-cup check `Mug.boxes` stays on every path). Off by default: in the 2026-12-07 trajectory campaign the grown world refused 61 of 108 carry plans, and none of the 47 ungrown carries was refused by `Mug.boxes` |
| `drinking.grasp.turn_ok_deg` | `[-25, 5]` | No arm shape in front of the handle: a handle turned outside this from facing straight back is told to turn back, else to move nearer the front of the arm |
| `drinking.delivery.guard_approach` | `false` | The approach stops on contact (4 N), backs off 30 mm, and the cup is taken back |
| `drinking.delivery.guard_back_off` | `false` | The way back from the mouth waits while the cup is held (5 N), then goes on or stops there |
| `drinking.delivery.sensitive_contact` | `false` | The driver's SENSITIVE contact thresholds for the approach and the sip |
| `drinking.delivery.hold.use` | `false` | The arm compliant at the mouth for the sip (`sip_s`; there is no sip detector); pushed past 40 mm: it stops there and the cup is taken back. Not advised with a cup: a full one (7 N) offsets the soft spring ~4 deg, and any error in that weight sags the rim 10-20 mm/N |

## Motion switches

rammp-feeding's `motion.free_space.retime` (its `docs/interface.md`, "Motion switches") applies to every planned move of
the drink: off by default, and with it off every planned move is timed as before. Untried on a robot.

| Setting | Default | On |
| --- | --- | --- |
| `motion.free_space.retime.use` | `false` | Every planned path keeps its waypoints but is re-timed so each stretch runs as fast as 61 deg/s and 45 deg/s^2 allow there, instead of the planner's timing stretched evenly until its worst point fits; a numerical failure times it as before, logged. The moves carrying the cup (to `drink_hold`, to `drink_deliver`, back over where it stood) run under `carrying_dps` (45 deg/s) and `carrying_accel_dps2` (30 deg/s^2): a drink spills under acceleration, so set these lower here before trying it with a full cup |
| `motion.spline.use` | `false` | Sends C4 quintic B-spline trajectories carrying `(positions, velocities, accelerations)` to `/execute_joint_trajectory` so `kinova-gen3-ros2` runs its quintic Hermite interpolator instead of piecewise linear (`rammp_feeding/spline.py`). Replaces `time_scale` on straight moves (handle insert, lift, approach, set-down) and bang-bang `optimal_timing` on planned carries with jerk-limited asymmetric S-curves (`carrying_dps: 45`, `carrying_accel_dps2: 30`, `carrying_decel_ratio: 0.70`, `carrying_jerk_dps3: 120`, or lower via `rammp-feeding`'s `spline-cup` preset: `32 deg/s`, `18 deg/s^2`, `80 deg/s^3` jerk for a full cup) |

Feeding's other motion switch, `delivery.swing_to_joints`, is the fork's swing and does nothing here.

## Orchestrator interface

Served under `/drinking/`, types from `rammp_orchestrator_interfaces`: `activate`, `execute_action`, `control`,
`hibernate`; and `acquire_control`, `release_control` (`rammp_common_interfaces/srv/AcquireControl`,
`ReleaseControl`). It registers through `/rammp_orchestrator/register_engine`. Activated by the perception classes
`drink cup` (rammp-perception's label for a cup or mug), `cup` and `mug`. Locks the `arm` and the `gripper`. Running
it from the touchscreen: [Drinking from the UI](ui-runbook.md).

| Action | Label | Available | Result payload |
| --- | --- | --- | --- |
| `pick_up_drink` | Pick up the drink | the gripper holds no cup | `holding`, `cup_xyz_m` |
| `give_sip` | Take a sip | the gripper holds the cup | `sip_given`, `sips` (when choice is on); `declined` when the user did not open their mouth; `put_down` if Put the cup down was tapped |
| `put_down_drink` | Put the drink down | the gripper holds the cup | `put_down` |
| `drink` | Give a drink (full cycle) | the gripper holds no cup | `sip_given`, `put_down`, `cup_xyz_m` (`declined` if mouth never opened; cup still put down); `sips` with `drinking.sip.panel.use` (several sips) |

A goal whose `params_json` has `"meal": true` (rammp-feeding's `meal_mode`, which sends these actions between its own
panels with its session token) ends without the closing Done notice, so the meal's menu follows at once. Failure and
Stop notices are unchanged.

### The meal's drink: straight to the can (`drinking.meal_direct`)

A `drink` or `pick_up_drink` goal with `"meal": true` may also carry the can meal_mode measured from its `meal_look`
pose. With it, the pick goes from where the arm is (the meal's look, the gripper empty) straight above in front of
that can: no move home first, no look over the table (`drink_scan`), no SAM3 search from afar. The close look from in
front of the can (`can.centre`) still places the grip before the fingers go in. The put-down (in `drink`, `give_sip`
or `put_down_drink`, each with `"meal": true`) ends where the pick's way back ends, not at home: after a direct pick
that is the meal's look itself (the pick's path from it, reversed).

`params_json`, what feeding sends:

```json
{"meal": true,
 "drink": {"xyz": [0.559, 0.158, 0.285], "frame": "arm_mount", "t": 1796919790.2,
           "radius_m": 0.033, "height_m": 0.130, "label": "soda can", "how": "depth",
           "instance_id": "meal_drink_2"}}
```

| Key | Required | Meaning |
| --- | --- | --- |
| `drink.xyz` | yes | `meal_look.Item.xyz` as measured: the can's centre x, y and its top z (m), in `frame`. z may be `null` (placed by its foot) |
| `drink.frame` | yes | Must be the arm's base frame (`arm.base_frame`, `arm_mount`); a leading `/` is ignored. Anything else: not used |
| `drink.t` | yes | When the look measured it (`time.time()`, epoch s, the same host's clock). Older than `max_age_s` (3600 s: feeding keeps one look for the whole meal; the close look checks the place), or more than `future_s` (5 s) ahead: not used |
| `drink.height_m` | no | Its top over the table (m). Used for the grip's height and the carried can's model where within `drinking.can.size_tol` (0.75-1.3) of the can's 130 mm; else (or `null`/missing: from `xyz`'s top z, then) the can's own |
| `drink.radius_m` | no | Logged and shown; the grip uses the can's own radius |
| `drink.label`, `drink.how`, `drink.instance_id` | no | Logged and in the run record (event `meal_direct`) |

Not used, and the pick runs as without it (home first, the look over the table, SAM3 from afar), when: `drink` is
missing or not an object, the frame differs, `xyz` is not three values with x and y numbers, `t` is missing, stale or
ahead, x/y is outside `drinking.gaze_from_selection.reach_m` (0.25-1.05 m from the base) or off the cup's table
(`drinking.table`, else `workspace`), the top z is not between 3 cm under and 40 cm over the table, the vessel is not
the can, or `drinking.meal_direct.use` is false. Taken, the direct path is given up for today's search from where the
arm is (the arm clear of the can, the fingers closed and empty) when no way in reaches the can from the meal's place
(nothing moved), the planner refuses the way above it (nothing moved), or the close look at pre does not see the can
within `max_off_m` (40 mm) of the meal's place (the arm first moves up out of the way). A "Try again" after a missed
pick searches as today. The log says which, and the run record has events `meal_direct` (`used`, `stage`, `why`).

Whether the gripper holds the cup is `drink_state.json` in the state folder: written as the gripper takes the cup,
removed as it lets go, so a restarted node still knows. An action refuses on it before anything moves
(`already_holding`, `not_holding`). "Available" above is the gating `availability()` reports from the world state
(`gripper.holding`, the held object's `perception_class` one of ours) when the orchestrator's
`world_state_checking_bypass` is false. With it true (its default), every action is offered; with
`drinking.sip.panel.use` (off by default), `give_sip` and `put_down_drink` are offered unconditionally, while `drink`
and `pick_up_drink` still require an empty gripper (`not holding`, matching `rammp-feeding` so a second pick is never
offered while the gripper holds a fork or cup).

World state: `gripper.holding` is the tapped cup's `instance_id` after a pick and `null` after a put-down. It is also
written as the session changes in an action that fails or is stopped part way (the cup taken, or let go or lost),
so the orchestrator surfaces the held cup, or stops surfacing one that is on the table.

UI: each action shows a progress panel with Stop. It ends with a Done panel in plain words (`rammp_drinking/ui_text.py`).
From 0.2.25 every failure, refusal, Stop and pick-up or sip retry question has five lines:

```
I missed the cup handle.
Source: gripper
During: gripping the cup handle. The gripper is empty and the arm backed clear of the cup.
Details: fingers at 0.00; code pickup_failed
Try picking up the cup again, or cancel?
```

The first and last lines are for the user; Source (a fixed list, `ui_text.SOURCES`, set where the error is raised:
`ui_text.at`/`tag`, else by its class, code or stage, never by reading the message), During (the step, nothing moved,
the cup held, near the face) and Details (the key numbers and their limits, the setting, the planner's status, the
code) are for the team. The raw error is whole in the node's log (`[<action>] failed at <step> (<code>, source:
<source>): ...`), the run record (events `action_failed`, `pick_retry_prompt`, `sip_failed`, each with `source`) and the
failed result's payload (`{"source", "stage", "detail"}`). A sip takes `drinking.sip_s` at the mouth; the wait for an open
mouth is bounded (`node.open_mouth_timeout_s`). Error codes: `cup_not_found`, `cup_placement` (the cup too close to the fork's holder
to lift: refused before the fingers go in, or let go where it stands if the lift is refused in the handle; the
message says which way and how far to move the cup), `pickup_failed`, `delivery_failed`,
`presentation_refused`, `putdown_failed`, `move_failed`, `robot_unavailable`, `not_set_up`, `already_holding`,
`not_holding`, `unknown_action`; `exception` (from the engine library) for a bug. A cancel stops the move in flight and waits for the arm to settle; the next action first backs away from
the user, or out of the handle. `put_down_drink` after a stop, from where the arm was left (0.2.18): stopped mid-lift
or mid-set-down, straight up to the lift's top first (`drinking.put_down_up_first_m`, 0.03: within that across of
where the cup stood); a way over where the cup stood refused from where it was left (stopped coming back from the
mouth), by `drink_hold` and back the way the pick came.

## Parameters

| Name | Default | Meaning |
| --- | --- | --- |
| `use_orchestrator` | `true` | `false`: standalone (drive it with `ros2 action send_goal /drinking/execute_action ...`) |
| `mock` | `false` | No hardware: every action answers at once, nothing moves |
| `state_dir` | `/config` | The state folder shared with rammp-feeding (below) |
| `runs_dir` | `/runs` | The run record's folder |
| `record` | `false` | The run record: a debug setting. `true` turns it on; `false` leaves it to the config layers (`record.enabled`, e.g. a kit preset). Each action keeps its own folder, `<time>_drink_<pick / sip / put_down / drink>`, as the CLI's commands do, for `rammp kit eval drink` |
| `camera_profile` | `oak_d_pro` in the fragment | rammp_feeding's `config/camera/<name>.yaml`: the wrist camera |
| `config` | `""` | Any other setting from `config/drinking.yaml` or rammp_feeding's, as `"a.b=1,c=[1, 2]"` |

## Arbitration

The orchestrator hands its execution token to `/drinking/acquire_control` before it starts an action and takes it back
through `/drinking/release_control` once the action ends. Every arm goal and gripper setpoint of the action carries that
token and the engine's id (`drinking`).

## Files (in the container, shared with rammp-feeding)

| Path | Contents |
| --- | --- |
| `/config/local.yaml` | The site file: the table (`workspace.table_extent_m`, `workspace.table_height_m`; the cup's own: `drinking.table`), the profiles, the cup (`drinking.mug`) |
| `/config/wrist_mount.json` | The wrist camera's mount (rammp-feeding's `rammp calibrate-wrist`) |
| `/config/{home,drink_gaze,drink_hold,drink_deliver}.json` | Captured poses (`home` is rammp-feeding's) |
| `/config/drink_state.json` | The cup this session: where it was picked up, while the gripper holds it |
| `/runs/` | The run record, with `record` on |

Host networking and IPC; run as the owner of `/config` and `/runs`; CPU only.
