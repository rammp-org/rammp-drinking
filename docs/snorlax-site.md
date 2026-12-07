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
| `drinking.mug` | radius 0.0445, height 0.226, handle centre 0.15 above the bottom, `handle_to_axis_m [0, -0.0853, 0]`, `tip_in_tool_m [-0.0853, 0.0713, 0.135]` | |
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
