---
title: Snorlax's site values
---

# Snorlax's site values (2026-12-07)

These are the `drinking:` values in Snorlax's `/srv/rammp_feeding/config/local.yaml` when the touchscreen's
"Pick up the drink" picked, lifted, carried and put down the blue-handled cup on 2026-12-07. The engine ran #30's
pick checks from the development overlay.

They are a record. The robot's state folder is still the live source, and nothing reads this page. Start a new
robot from [`config/machines/template.yaml`](../config/machines/template.yaml) ([Deployment checklist](porting.md), section 2).
rammp-feeding's `config/machines/snorlax.yaml` holds the rest of the site file.

## The values

| key | value | why |
|---|---|---|
| `drinking.grasp.pre_m` | `[0.0343, 0.0067, 0.145]` | Pre is at the seated height (x), so the push in is one straight line. The across value (y) is the centring found at pre. |
| `drinking.grasp.inside_bottom_m`, `inside_top_m` | `[0.0343, 0.0067, 0.012]` (both) | The two are equal, so the `top` straight is skipped. z 0.012 is the seated depth with the cup at x ≈ 0.62 (below). |
| `drinking.grasp.lifted_m` | `[0.3373, 0.0067, 0.012]` | |
| `drinking.grasp.gripper_closed` | 0.9 | At 0.9 the foam pads meet without loading the fingers. This is the default since 0.2.9. |
| `drinking.grasp.open_force`, `open_speed` | 0.2, 0.2 | The fingers open in the handle without tipping the cup. |
| `drinking.grasp.gripper_force`, `gripper_speed`, `release_speed` | 0.2, 0.2, 0.2 | |
| `drinking.grasp.approach_mps` | 0.010 | |
| `drinking.grasp.rise_m` | 0.20 | |
| `drinking.grasp.seat.max_up_n` | 10.0 | The upward-push reading rejected good grasps at the earlier 3.0. The default is now null (not judged): seated picks read −1.6 to +4.1 N by insert depth. The stop band decides the seat, `lift_check` (still) the carry. |
| `drinking.lift_check.use` | false | Off until the `still` variant (#30) has been validated on the robot. |
| `drinking.set_down.use` | true | |
| `drinking.stand` | `{use: true, fork_above_rim_m: 0.20, fork_radius_m: 0.012, padding_m: 0.0}` | A padded keep-out refused a put-down once the holder stood nearer. |
| `drinking.handle.prompts` | `[blue handle, blue cup handle, blue mug handle, cup handle, mug handle]` | |
| `drinking.handle.inlier_m` | 0.12 | |
| `drinking.handle.window_m` | `[0.107, 0.064]` | |
| `drinking.mug` | radius 0.0445, height 0.226, handle centre 0.15 above the bottom, `handle_to_axis_m [0, -0.0853, 0]`, `tip_in_tool_m [-0.0853, 0.0713, 0.135]` | **Wrong for the cup in use; change to height 0.170 and handle centre 0.058** (below). The 0.226 / 0.15 came from the CAD of another cup (the black tumbler, `Cup_Assembly_(1).stp`). |
| `drinking.delivery` | `wait_open true`, `pre_approach_wait_s 0`, `stop_m 0.10`, `aim_dz_m 0`, `approach_mps 0.05`; `sip_s` 5.0 | |

## What a later operator needs to know

- **Depth is judged by the opening's stop value, not by geometry.** This is the gripper position where the opened
  fingers stop in the handle (`gripper_closed` 0.9, this cup):

  | stop | meaning | next try |
  |---|---|---|
  | about 0.82 | too deep: the mount block is on the ribs | 4 mm shallower |
  | about 0.75 | too shallow | 4 mm deeper |
  | 0.58 to 0.70 | on a flank | jiggle, then a small step |
  | 0.49 to 0.545 | seated | |

  `drinking.grasp.seat` holds these bands, and its `retry` does the stepping.
- **The seated depth depends on where the cup stands.** It was z 0.022 with the handle at x ≈ 0.58, and z 0.012 at
  x ≈ 0.62. Re-check it when the cup's place changes.
- **The wrist camera projects the fingers 6.0 mm toward −y.** The fingertips were seen at px 333 and projected at
  349. The real across error is the measured value less 6.0 mm (`centre_check.camera_offset_m`).
- **The force estimate swings about ±1 N while the arm moves.** The swing lasts 1.3 to 1.7 s, and the estimate holds
  under 0.1 N at rest. Guards set under about 2 N trip with nothing touched: 1.5 N tripped in free air, and 2.5 N held.
- **Layout.** The fork holder must stand at about (0.59, 0.01) in `arm_mount`, and the bowl at about (0.48, −0.18).
  Otherwise the fork pick takes about 20 s and the bowl is out of reach. Feeding's state at the end of the night had
  the stand at (0.584, 0.016) and the bowl at (0.546, −0.161), refined by the wrist camera from the tapped container.
- **The bench tools.** The hand-run sequence that proved these values is in
  [`tools/drink-op/`](../tools/drink-op/README.md). The engine's pick replaces it since #30.
- **The handle fit.** [`handle_fit/cup_frame_fingers.html`](handle_fit/cup_frame_fingers.html) is an interactive 3D
  page of the cup's handle frame and the fingertips, built from CAD only.

## The cup's height and handle, measured (2026-12-07)

The blue-handled cup in use is not the CAD cup the `drinking.mug` values came from. Its wrist depth frame at the
pick's look (`carry1/meal_pick/depth.npy`, 640 x 400, the OAK-D Pro's K fx 398.4, cx 338.0, fy 398.3, cy 203.2), the
table fitted as a plane through 68 % of the points, heights above it:

| What | Height above the table | Relative to the handle point the finder reports |
| --- | --- | --- |
| The cup's rim / lid top (99th percentile, max) | 0.142 / 0.144 m | +0.086 m |
| The handle frame's top bar, upper face / lower face (the window's top) | 0.128 / 0.111 m | |
| The window's sill (its bottom, seen past the frame) | 0.008-0.012 m | |
| The window's centre (`handle.window`: the top edge less half of `window_m` 0.107) | 0.058 m | 0 (the handle point) |
| The bent straw's end (`tip_in_tool_m`, through the grasp) | (0.164 m) | +0.106 m, 0.123 m out from the cup's axis |

No straw shows above 0.145 m in that frame (a 6 mm straw often drops out of stereo depth), so the straw is taken from
`tip_in_tool_m`. The engine's model was the cup from 0.150 m under the handle point to 0.076 m over it: 92 mm too
low at the bottom, and the planner's table under the carried cup raised by its hang (0.194 m, not 0.102 m). The bent
straw, 0.07 m outside the cylinder, was in no check.

Set: `drinking.mug.handle_centre_above_bottom_m 0.058`, `drinking.mug.height_m 0.170` (the rim 0.144 measured, plus
the straw's rise to its bend at the tip's height, 0.164, plus 6 mm), and the straw beyond the cylinder carried as
spheres (`drinking.mug.straw_radius_m` 0.006, the default) to the tip. Margin kept over the real cup: `padding_m`
0.01 all round in our checks, the planner's own 0.02; the cylinder 26 mm over the rim. Nothing in the model is smaller
than the cup plus straw.

    ~/rammp-drink.sh site set --set drinking.mug.handle_centre_above_bottom_m=0.058 --set drinking.mug.height_m=0.170

One thing this does not settle: the handle point is 0.093-0.103 m over `workspace.table_height_m` (0.168) in the base
frame on every 12-07 find, against 0.058 m over the table in the camera's own depth. Either the table under the cup
is about 0.035 m higher than 0.168 or the wrist camera's z is off by that much. A touch on the table beside the cup
settles it.


## The can (2026-12-10)

The drink in use from 2026-12-10 is a 12 oz soda can, 130 x 65 mm (`drinking.can`). A cup as wide at the grip's
height (30% down from its top, at least 80 mm over the table) is gripped the same way. In the 08:30 wrist recordings, a
Starbucks cup was 68-70 mm across there and 158 mm tall.

- **Pick the can.** Set `drinking.vessel: can` in `local.yaml`. "Pick up the drink" and "Give a drink" then pick the
  can.
- **Capture the scan.** Capture `drink_scan` (`rammp-drink capture drink_scan`) to make the first look a view over the
  whole table. From the 08:32 recording, this is the camera at (0.15, -0.02, 0.70) looking 47 deg down. It sees the
  table from x 0.3 to 1.4 m, across y -0.4 to +0.4 at the near edge.
- **Fingers.** They open fully at pre and close toward 0.35 (`can.grip.squeeze_to`, from 0.2.48: the fridge task's can grab's close) under
  `can.grip.force` 0.0. They stop on the can's side.
- **How the can is placed.** Its place comes from its outline (`round_fit`), not the depth's points. On 12-08 the depth
  put the same can 36-41 mm apart between the look and pre. The OAK-D Pro read the can, 0.26 m away, as 0.31 m. From
  the outline, the two agree within 15 mm, and pre's one look is the one kept.
- **The fork's holder** is one box about its opening (`drinking.stand.outline_m`). The holder's body is 95 x 60 mm and
  130 mm high, and the Fjork's thin handle rises to 190 mm at one end, so the box covers the footprint up to 190 mm.
  The holder is in the world for every can pick (`drinking.can.stand.in_world`). A way in to the can is taken only
  where, seen from above, the open fingers and the wrist (`can.stand.half_width_m` 0.055 m either side, back to
  `can.stand.back_m` 0.20 m past pre) keep clear of it. The 0.2 m column straight up over the opening
  (`fork_above_rim_m`) is the reason `drinking.stand.use` was off. It is not drawn while `outline_m` is set: the
  Fjork's fork points down into the holder.
