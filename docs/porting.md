---
title: Deployment checklist
---

# Deployment checklist

On a robot already set up for rammp-feeding (its deployment checklist: the Jetson, the network, the arm stack, the
wrist camera's mount), in order. Drinking shares feeding's state folder, `/srv/rammp_feeding/config` (`/config` in the
container): the site file, the table, the wrist camera's mount and the home pose are set once for both.
- Positions are metres in `arm_mount`, the arm model's gravity-aligned root (x forward, y left, z up).
- Keep someone at the e-stop for every command that moves the arm.
- The gripper must be empty for drinking. Take the fork out by hand before, and put it back after (then check
  feeding's 10 mm hover: a re-seated fork moves its tip).

## 1. The image and the manifest
```bash
docker pull ghcr.io/rammp-org/rammp-drinking:latest
```
- Save this as `rammp-drink` on the robot (e.g. `~/rammp-drink.sh`), make it executable, and never run it while
  sheppy's `drinking` node is up. It runs the CLI as the manifest runs the node: the fleet's DDS settings, the shared
  state, and the deployment's `task_worlds` folder for the world it hands the planner (the `rammp-deploy` group, 1004 on
  Snorlax, so uid 1000 can write there):
  ```bash
  #!/usr/bin/env bash
  tty=-i; [ -t 0 ] && tty=-it
  deploy=/home/snorlax/rammp-deployments/december_2026
  worlds=planner.world_file=/planner_worlds/drink_world.yaml,planner.world_file_in_planner=/config/robot/curobo/task_worlds/drink_world.yaml
  exec docker run --rm $tty --label rammp-cli=1 --network host --ipc host --user 1000:1000 --group-add 1004 \
    -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    -e CYCLONEDDS_URI=file:///etc/cyclonedds/fleet.xml,file:///etc/cyclonedds/robot.xml \
    -e HOME=/tmp -e RAMMP_SET="$worlds${RAMMP_SET:+,$RAMMP_SET}" \
    -v $deploy/config/robots/current/cyclonedds.xml:/etc/cyclonedds/robot.xml:ro \
    -v $deploy/config/dds/cyclonedds-fleet.xml:/etc/cyclonedds/fleet.xml:ro \
    -v /srv/rammp_feeding/config:/config -v /srv/rammp_feeding/runs:/runs \
    -v "$deploy/config/robots/current/curobo/task_worlds:/planner_worlds" \
    ghcr.io/rammp-org/rammp-drinking:latest /module_ws/install/rammp_drinking/lib/rammp_drinking/rammp-drink "$@"
  ```
- rammp-deployments' manifest: the `drinking` node, copied from this repo's `rammp-alternative.yaml`. Our world goes
  into the folder both `curobo_planner` alternatives already mount at `/feeding`. It replaces the planner's boot
  `world.yaml` while an action plans, and the layers that file lists go with it. On Snorlax and flatbot that is the
  floor. Our world lists it again from `planner.base_layers` (rammp-feeding's setting, shared through `local.yaml`; from
  rammp-feeding #33 on, its default is `[/config/robot/curobo/layer_mebot_floor.yaml]`, the path as the planner's
  container sees it). On a robot whose planner has no such file, set it to `[]`: a layer the planner cannot find fails
  every planned move. `planner.world_via=update_scene` is the default (from 0.2.28; a planner at RAMMP-CuRobo 2.1.0
  or later): the boxes go over `/rammp_curobo/update_scene`, with no `task_worlds` mount, no world paths in `RAMMP_SET`,
  and no `base_layers` (the planner's boot world and its floor stay beside our boxes). Set `planner.world_via=file` to
  fall back to the legacy world file (rammp-deployments #271).

## 2. The site file
Add to `/srv/rammp_feeding/config/local.yaml` (from [`config/machines/template.yaml`](../config/machines/template.yaml)):

| Key | How |
| --- | --- |
| `workspace.table_height_m` | Tape from the arm's base to the table's top (z). Feeding uses it too. Unset, the cup's handle gives it. |
| `drinking.table.height_m`, `extent_m` | Only when the cup stands on a table of its own: its top and edges (its near edge clear of the arm's base) |
| `drinking.mug.tip_in_tool_m` | Ruler, the cup in the gripper as picked up: the tool frame (between the finger pads; y up, z toward the user) to what goes to the mouth (the straw's end, or the rim nearest the user) |
| `drinking.mug.radius_m`, `height_m` | Ruler |
| `drinking.mug.handle_centre_above_bottom_m` | The handle's centre above the cup's bottom: to the point `rammp-drink find-handle` reports (its opening's centre, where it finds one) |
| `drinking.mug.handle_to_axis_m` | Ruler: the handle's centre to the cup's axis behind its face; for a handle beside the cup (its opening toward the camera), `[x, y, z]` in the handle's frame (x up, y right to left, z out of its face) |
| `drinking.grasp.inside_bottom_m`, `inside_top_m`, `lifted_m` | The fingers' depth in the handle (z: 0.008 puts their tips about 4 cm past its face) and how far up under its top bar they open (x) |
| `drinking.handle.window_m` | Ruler: the window inside the handle, `[height, width]` (the demo cup: `[0.107, 0.064]`). Set, the handle's plane is fitted through its front face only and the window placed from its top edge and nearer side (from above, the sill's top face hides its bottom: unset, the aim sits 6-13 mm high on the demo cup), and a mask with no such window is refused. Then z is from the front face: z = (closed fingertips past the tool frame) - (how far past the face they should go) |
| `drinking.grasp.seat.stop_min`, `stop_max` | Where the fingers stop when they open seated in this cup's handle (0.49-0.545 on Snorlax's blue-handled cup, `gripper_closed` 0.9): run `pick --stop-after hold` with the seat check off (`grasp.seat.use=false`), read "the fingers stopped at", and set the band round the seated readings. Another cup or gripper needs its own band |
| `drinking.grasp.centre_check.camera_offset_m` | The wrist camera's projection error across the handle at pre: at pre with the fingers visibly centred, the logged "measured" across error (Snorlax: 6 mm). `centre_check.use=false` on a handle with no coloured posts |
| `drinking.lift_check.use` | After the lift, the cup's weight on the arm's force estimate (/ee_state), else the pick stops there (fingers stopped by something other than the handle); `rammp-drink put-down` then sets it back |
| `drinking.mug.weight_n` | Optional: the cup as it will be carried on a kitchen scale, x 9.81 (N). The lift's check, the bar's touch and the set-down's landing then take half of it as their threshold |
| `drinking.touch_bar.use`, `set_down.touch` | Contact as the datum (docs/interface.md, "Force switches"): one at a time with rammp-feeding's kit presets `drink-touch-bar`, `drink-set-down-touch` |
| `drinking.set_down.yaw_back_deg`, `offset_m` | After two or more cycles with a `rammp-drink find-handle` after each set-down: `rammp kit calc cup-walk` |

`drinking.handle.prompts` are SAM3's words for the handle (a coloured handle: name its colour first). The fingers aim at
the opening inside the handle's outline; `handle.inlier_m` must take in the whole handle (a C 17 cm tall: 0.12).
On Snorlax the cup is a white tumbler with black straps and a blue handle, and the fork's stand on the same table is
blue too. A mask whose points' centre is within `handle.reject_stand_m` (0.12 m, across the table) of the stand's
opening in feeding's `utensil_state.json` is passed over as the stand, as is any mask whose face is level (the
stand's top, a lid). `handle.min_size_m` (`[high, across]`, off by default) also passes over a mask smaller than
the handle. Stand the cup further than that from the stand.

Near the user (rammp-feeding's force switches, through the shared files): the approach stops on the force back
along the straw (the tool's z) over `delivery.approach_along_n` or across it over `approach_across_n` (rammp-feeding
0.8.10). `drinking.sip_guard` keeps that guard on for the 5 s at the mouth, against its zero there. The swing to
`drink_deliver` plans with the user's boxes round the last measured mouth (`drinking.user_boxes`), dropped as the
sip ends. The fork's stand, and the fork standing in it, are in the planner's world and in the carried
cup's checks wherever feeding's `utensil_state.json` places the stand (`drinking.stand`: `fork_above_rim_m` is how far
the standing fork reaches over its rim).

## 3. Capture
`sheppy up <robot>`, without `drinking`; the gripper empty.
1. `rammp-drink capture drink_gaze`: the wrist camera on the cup where the operator puts it, about 0.2 m in front of
   its handle and 0.25 m above it, the whole handle in view. `rammp-drink find-handle` from there shows what it finds
   and whether the grasp's poses are in reach. The gripper goes into the handle level, so where the handle faces
   decides the reach: on an arm leaning forward on its mount, a handle facing the arm's base is out of reach; turn it to
   face the arm's side (the side away from the user).
2. Put the cup in the gripper by hand: `rammp-drink gripper close`, the handle over the closed fingers,
   `rammp-drink gripper open`. Then `rammp-drink capture drink_hold` (the cup upright, clear of the table and of the
   user) and `rammp-drink capture drink_deliver` (the cup upright facing the seated user from in front of them,
   the wrist camera on their face: the planner has no path to a look that reaches over the robot's model of its
   occupant). Both are levelled exactly as they are captured (`drinking.level_tol_deg`). Then take the cup out:
   `rammp-drink gripper close`.
3. `rammp-drink check`: every row OK. Until all of `drinking.poses` are captured, the node's start lists the missing
   ones ("not yet captured") and every action refuses with `not_set_up` before the gripper or the arm moves.

## 4. Verify, then drink
1. `rammp-drink pick`, with the cup at its place. Watch the fingers go into the handle and lift it.
2. `rammp-drink sip`, seated facing `drink_deliver`. The cup's tip stops `delivery.stop_m` (`drinking.delivery`)
   short of the mouth.
3. `rammp-drink put-down`. Then the node: rammp-deployments' `gen_1_5_full` profile runs it with the orchestrator and
   the touchscreen ([Drinking from the UI](ui-runbook.md)). Standalone (`use_orchestrator:=false`):
   `ros2 action send_goal /drinking/execute_action rammp_orchestrator_interfaces/action/ExecuteAction
   '{engine_id: drinking, action_id: pick_up_drink}'`, then `give_sip`, `put_down_drink`.

The force switches ([interface](interface.md#force-switches)) are all off and untried on a robot: switch one on at a
time, first with no one in the chair. So is the planned moves' re-timing ([interface](interface.md#motion-switches)):
first with the cup empty, then with water.

## When the setup changes

| Change | Redo |
| --- | --- |
| A different cup | `drinking.mug.*`, then `rammp-drink check` |
| Where the cup is put | `rammp-drink capture drink_gaze` (with `drinking.gaze_from_selection.use`, on by default since 0.2.24: the look computed from the tapped cup, `drink_gaze` its orientation; since 0.2.27 `drink_gaze` is the look only when the tracker has no place for the tapped cup, said on the screen before the arm moves -- a tracked cup is never left for it unless `drinking.gaze_from_selection.captured_fallback`) |
| The user's seat | `rammp-drink capture drink_deliver` |
| The table | `workspace.*` (shared with feeding) |
| The wrist camera moved | rammp-feeding's `rammp calibrate-wrist` (with the fork) |

## Robot sessions

rammp-feeding's session kit (its `docs/session-kit.md`) covers drinking too, through the shared state folder:
- `rammp kit apply drink-set-down` (and the other `drink-*` presets) writes into `kit.yaml`, which drinking reads over `local.yaml` from this pin on; `rammp kit revert` undoes it.
- `rammp kit eval drink` judges a drink's run.
- Snorlax's drinking values as of 2026-12-07, and what its commissioning found (the seat's stop bands, the force estimate's swing, the layout): [Snorlax's site values](snorlax-site.md). The hand-run bench scripts behind them are in `tools/drink-op/`.
- Development code: `<state>/dev/rammp_feeding/` (feeding's modules) and `<state>/dev/rammp_drinking/` (this package's) are imported in place of the image's. Every start then prints `DEVELOPMENT CODE`. `RAMMP_NODES="feeding drinking" rammp-dev restart` restarts both nodes; `rammp-dev off` turns it off.
