---
title: Drinking from the UI
---

# Drinking from the UI

How to run drinking from the chair's touchscreen on Snorlax, through the orchestrator, and what each panel means.
This page follows box opening's `docs/DEMO_TESTING.md` (rammp-kitchen-capability-engines), "With the UI". The robot
must already be set up for drinking ([Deployment checklist](porting.md): site file, captured poses, `rammp-drink check`
all OK, and one pick, sip and put-down from the command line).

**Attended only.** Someone stays at the e-stop for every button that moves the arm.

## Bring-up

1. The gripper is empty: the fork is out (by hand, or feeding's put-back where it hangs on a stand).
2. The cup stands at its place (where `drink_gaze` was captured), its handle in view of the wrist camera.
3. The user sits facing `drink_deliver`.
4. The planner keeps its floor while drinking's world is loaded. Drinking's world lists `planner.base_layers`
   (rammp-feeding's setting, default the floor from rammp-feeding #33 on). Do not set it to `[]` in the shared
   `local.yaml` on Snorlax ([Deployment checklist](porting.md), section 1).
5. Start the stack (rammp-deployments, `december_2026/profiles/gen_1_5_full.yaml`; it runs drinking's `:latest`):
   ```bash
   cd ~/rammp-deployments && sheppy up gen_1_5_full --manifest december_2026/sheppy-manifest.yaml
   ```
   Do not also run `rammp-drink` (the CLI) while sheppy's `drinking` node is up: both would command the arm.
6. Check the node is up: its log (sheppy's container for the `drinking` node, e.g. `docker logs sheppy-drinking`) shows
   `drinking up` and `reply retry installed`. Its first lines also list the state folder's files. A missing pose
   or an unmeasured value shows up there first, and later as "Drinking isn't set up on this robot yet".

Try the buttons first with the mock (`drinking_mock` in the profile, or the node's `mock:=true`): nothing moves. Each
action shows its progress panel, then "Mock: ... No arm motion."

## What to tap

Tap the cup (the scene segmenter's `drink cup`; `cup` and `mug` work too). Note that the deployed orchestrator labels each button with its **action id** (`pick_up_drink`, `give_sip`, `put_down_drink`, `drink`) rather than the human label below, in the order listed:

| Action id (shown on screen) | Label | Needs | Ends with |
| --- | --- | --- | --- |
| `pick_up_drink` | Pick up the drink | the gripper empty | the cup held upright at `drink_hold` |
| `give_sip` | Take a sip | the cup in the gripper | interactive sip loop (**Give me a sip** / **Another sip** / **Put the cup down**); auto-puts down after `timeout_s` (120 s) |
| `put_down_drink` | Put the drink down | the cup in the gripper | the cup where it was picked up, the arm home (no-op Done if already down) |
| `drink` | Give a drink (full cycle) | the gripper empty | pick up, one sip, the cup back on the table, arm home; with `drinking.sip.panel.use`, the sip loop below |

### The new panels (off by default)

`drinking.sip.panel.use` and `drinking.wrist_view.use` are both **false** in `config/drinking.yaml`: with both off the
touchscreen flow is as before rammp-drinking#37. Switch them on in the robot's own config to rehearse them.

- `drinking.wrist_view.use`: the wrist camera streams live on the touchscreen while finding and grasping the cup (green
  handle tint from the handle find's mask, yellow target window), closed before the carry.
- `drinking.sip.panel.use`: the carry/mouth panel below; the pick's **Try again** / **Cancel** after a clean
  empty-gripper miss; `drink` brings the first sip immediately and offers **Another sip** / **Put the cup down** after
  each; and, even when `world_state_checking_bypass` is true (orchestrator default), `drink` and `pick_up_drink` hidden
  whenever the orchestrator has `gripper.holding` set (matching feeding's `start_meal`).

## While it runs

Each action shows a progress panel with **Stop**; with `drinking.sip.panel.use`, plus live interactive buttons during delivery:

| Action | Steps & interactive buttons |
| --- | --- |
| Pick up (`drink` / `pick_up_drink`) | Getting the arm ready; Looking for the cup *(live wrist view opens)*; Finding the cup's handle; Moving in front of the handle; Lining up with the handle; Reaching into the handle; Gripping the handle *(Adjusting grip on retries)*; Lifting the cup; Bringing the cup to ready position *(wrist view closes)*. Clean empty-gripper misses offer **Try again** / **Cancel** in-action. |
| Carry & Sip (`drink` / `give_sip`) | Single in-place panel from swing through sip: **Cancel sip** + **Stop** during carry/approach; updates at the mouth to **Done sipping** (default, ends hold early) + **Not now** + **Stop**. Auto-retracts after `drinking.sip_s` (5 s) if nothing is tapped. **Cancel sip** takes the cup back to `drink_hold`: mid-swing back along the part of the swing already run (no mouth, no new plan), else the normal take-back; then **Another sip** / **Put the cup down**. |
| Put down (`put_down_drink` / end of loop) | Taking the cup back to the table; Lowering the cup onto the table; Letting go of the cup; Backing away from the cup; Going home |

"Waiting for an open mouth": the user opens their mouth to say yes. With no open mouth within
`node.open_mouth_timeout_s` (25 s), the drink is taken back and nothing is wrong. The cup is held at the mouth for
`drinking.sip_s` (5 s), then taken back; there is no sip detector.

## What the final messages mean

Every action ends with a message and **Done** (it waits at most 60 s). The log and the run record keep the raw
error: the node's `[<action>] failed at <step> (<code>): ...` line, and the run record's `action_failed` event.

| Message | What happened | What to do |
| --- | --- | --- |
| The cup is in the gripper. Tap Take a sip when you are ready. | Pick done | Take a sip |
| Done. The arm has taken the drink back and still holds the cup. | Sip done | Another sip, or Put the drink down |
| No open mouth was seen in time, so the drink was taken back. | No sip (not an error) | Try again when ready |
| The cup is back on the table and the arm is home. | Put-down done | |
| The camera couldn't find the cup's handle. | `cup_not_found`: SAM3 found no handle | Stand the cup at its place, handle in view |
| The cup is too close to something to lift it safely. Move the cup about N cm ... | `cup_placement`: the lift checked before the fingers go in (actions.lift_clear) | Move the cup as it says |
| The cup was too close to something to lift it, so the arm let go of it and backed away. ... | `cup_placement`: a lift refused in the handle; the cup let go where it stands, the session not holding (actions.let_go_in_place) | Move the cup as it says |
| The fingers missed the cup's handle. ... | The gripper did not close on the handle; it closed again and backed out | Check the cup, try again |
| The cup slipped in the gripper or fell out of it. | The fingers moved after the hold (held check) | Look for the cup; take it out of the fingers by hand if it hangs there |
| The cup is out of the arm's reach. | The handle is too far away or faces the wrong way | Move the cup nearer the front of the arm |
| The cup is out of the arm's reach. Turn the cup about N degrees clockwise ... | No arm shape reaches in front of a handle turned more than `drinking.grasp.turn_ok_deg` | Turn the cup as it says |
| The cup is back on the table and the arm has let go of it. The arm could not go home from there ... | Put-down done; the way home refused after the fingers were out of the handle (not an error) | Send the arm home from the app |
| The arm couldn't see your mouth, so it didn't bring the drink closer. | `presentation_refused` | Face the camera, Take a sip again |
| The arm felt a push at your mouth and stopped the sip. | A force switch at the mouth | |
| The arm felt something under the cup on its way down and stopped. | Set-down force guard | Clear the cup's place |
| Drinking isn't set up on this robot yet. | `not_set_up`: a site value or pose is missing | [Deployment checklist](porting.md) |
| Part of the robot's software didn't respond. | `robot_unavailable` | Check the arm driver, planner and cameras are running |
| The emergency stop is pressed, ... / The planner couldn't find a safe path ... | The arm driver's or planner's own failure (shared wording) | As the message says |

"The cup is still in the gripper." is added whenever the action ended with the cup held. "Nothing moved." is added
when it was refused before moving.

## How to stop

| How | Effect |
| --- | --- |
| **Stop** on the panel | Cancels the action: the move in flight stops and the arm holds. The panel then says "Stopped. The arm is holding still where it was." (and "The cup is still in the gripper." if it is). The next drinking action first backs away from the user, or out of the handle. |
| Software e-stop | The arm holds where it is, powered (box opening's `docs/DEMO_TESTING.md`, "How to stop the robot", has the commands). |
| Physical e-stop | Last resort: it cuts power and the arm drops, with the cup. |

After a Stop with the cup in the gripper: **Put the drink down** sets it back where it was picked up. A cup that hangs
crooked or that a held check reported lost: take it out of the fingers by hand, stand it at its place, then **Pick up
the drink** again.

## Known gaps

- The orchestrator cancels an action after 120 s with no progress (`execute_timeout`). Drinking reports progress at
  every step and before each final message. No step is expected to come near 120 s on its own, but this has not been
  timed on the robot.
- The buttons show action ids until the orchestrator uses the registered labels.
- None of this page has been run on Snorlax yet with the real orchestrator and the arm moving. Only the mock flow
  has (2026-12-05, off-robot in Docker).
