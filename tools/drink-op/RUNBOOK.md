## Fast cycle (2026-12-07): one command, no decisions in between
`~/drink-op/cycle.sh [--no-carry] [--carry-dps 20] [--depth Z] [--across Y] [--stop-after STAGE] [--dry]` from the level gaze pose,
cup upright in reach. Stages: gripper find(x2, 3 mm) chain above pre overlay(6.0 mm offset, <=2 auto across corrections) insert(2.5 N)
open(0.49-0.545) lift [carry hold] putdown gaze; one verdict line each; a failed check does the safe exit for that stage, exit non-zero.
rec.py records the whole cycle to /tmp/drinksnap/cycle_<utc>/ (frames may show people: copy to the Mac, delete here). Overrides
go through RAMMP_SET, config untouched. Table-only run 05:19 UTC: 152 s, stop 0.53, no slip. Carry not yet run on the robot.

# Drink grip on Snorlax by CLI (proven 2026-12-07 04:55 UTC, empty cup, try 4)

Preconditions: `sheppy-feeding` and `sheppy-drinking` STOPPED (by name, only when idle: no ui_bridge press for 2 min and the
node's last action line a result). Fork in its holder (`utensil_state.json` holding false). Someone on the e-stop.
Nothing here moves toward the chair. Cup EMPTY, standing with its blue handle frame facing the arm's base, handle near
x 0.55-0.60, y 0.45-0.50 in arm_mount (reach map: y >= 0.45 at x 0.55-0.60; y 0.30-0.40 is out of reach).

Tools (all on the robot, in the operator account's home):
- `~/rammp-drink.sh` the drinking CLI (image ghcr.io/rammp-org/rammp-drinking:latest 0.2.8 + the dev overlay
  /srv/rammp_feeding/config/dev/rammp_drinking = rammp-drinking branch robot/drink-1207 + the 0.9-closed change).
- `~/drink-op/leg.sh NAME j1..j7`  planner check (cuRobo plan_to_joints) then a direct joint move at speed 0.2.
- `~/drink-op/chain_best.py`       IK search for an arm shape that keeps >= ~29 deg from every joint limit from above
  the handle down to it, in, and lifted (the engine's default branch can come within 1.4 deg). Needs the session handle
  (run `pick --stop-after find` first).
- `~/drink-op/overlay_pre.py OUT`  at the pre pose: wrist snap with the window posts found by colour, prints
  "fingers X mm to image-RIGHT (-y) of the window centre". The projected finger line is 6.0 mm too far toward -y
  (fingertips seen at px 333 vs projected 349), so REAL error = printed - 6.0 mm.
- `~/drink-op/insert.py N`         the "into the handle" straight with the engine's ForceGuard (N along/across);
  on a hit it stops and backs straight out to pre.
- `~/drink-op/open.sh`             insert.py 2.0, then `pick --start-at top --stop-after hold` (the open), prints the stop.
- `~/drink-op/gaze_level.py HX HY HZ` a level-camera gaze for a handle position (IK from seeds, world check).
Run python tools as in the commands below: `R=...` is the docker prefix.

```bash
deploy=/home/<robot-account>/rammp-deployments/december_2026
R="docker run --rm --network host --ipc host --user 1000:1000 -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e HOME=/tmp \
 -e CYCLONEDDS_URI=file:///etc/cyclonedds/fleet.xml,file:///etc/cyclonedds/robot.xml \
 -v $deploy/config/robots/current/cyclonedds.xml:/etc/cyclonedds/robot.xml:ro -v $deploy/config/dds/cyclonedds-fleet.xml:/etc/cyclonedds/fleet.xml:ro \
 -v /srv/rammp_feeding/config:/config -v $HOME/drink-op:/drink-op:ro -v /tmp/drinksnap:/out \
 --entrypoint /ros_entrypoint.sh ghcr.io/rammp-org/rammp-drinking:latest python3"
```

## Config in force (local.yaml `drinking.grasp`, set with `~/rammp-drink.sh site set --set KEY=VALUE ...`)
- pre_m `[0.0343, 0.0067, 0.145]`  (x up the handle, y across, z out of its face; insert at the seated height)
- inside_bottom_m and inside_top_m `[0.0343, 0.0067, 0.022]`  (same: one straight push, no sub-2 mm rise to skip)
- lifted_m `[0.3373, 0.0067, 0.022]`
- gripper_closed 0.9, open_force 0.2, open_speed 0.2, gripper_force 0.2, gripper_speed 0.2, release_speed 0.2,
  approach_mps 0.010, rise_m 0.20; handle prompts blue; inlier_m 0.12; lift_check and set_down on; stand in the world.
Depth is found by the STOP VALUE, not geometry (z = depth out of the face; smaller = deeper):
0.81-0.83 mount block on the ribs = too deep (go shallower 4 mm); 0.74-0.78 = too shallow (deeper 4 mm);
0.58-0.70 on a flank (1.5 mm toward the previous reading's side); 0.49-0.545 with < 2 N up = SEATED.
Try 4: z 0.026 -> 0.74; z 0.022 -> 0.53 SEATED (confirmed by the owner).

## Sequence
1. Gaze (level camera, captured in drink_gaze.json; joints 47.64 -82.8 151.39 -78.96 -50.72 -89.93 71.4):
   from home: `~/drink-op/leg.sh gaze 47.64 -82.8 151.39 -78.96 -50.72 -89.93 71.4`
   (gaze <-> drink_hold direct passes 85 mm from the stand: go through home). Gripper to 0.9: `~/rammp-drink.sh gripper close`.
2. Detect: `~/rammp-drink.sh pick --stop-after find`  -> "the handle at (x y z) ...". If the cup is elsewhere, solve a
   new gaze: `$R /drink-op/gaze_level.py X Y Z`, `leg.sh` to its q, `~/rammp-drink.sh capture drink_gaze`, find again.
3. Arm shape: `$R /drink-op/chain_best.py` -> pick the "above [...]" with min margin >= 28 and the smallest step;
   `~/drink-op/leg.sh above <its 7 joints>`.
4. Pre: `~/rammp-drink.sh pick --start-at above --stop-after pre`.
5. Sideways check: `$R /drink-op/overlay_pre.py /out/pre.jpg` -> real error = printed - 6.0 mm. If |real| > 2 mm, add it
   to the across (2nd) component of all four grasp keys (+ = toward image-left = +y), `pick --start-at pre --stop-after pre`, re-check;
   the error must shrink (sign check).
6. Insert + open: `~/drink-op/open.sh` -> "INSERTED", then "the fingers stopped at P". Judge P by the key above.
   Not seated: `~/rammp-drink.sh gripper close`, `site set` the new depth on inside_bottom/inside_top/lifted, `~/drink-op/open.sh` again
   (at most 4 opens; the cup must not have moved > 5 mm: else back out (step 9) and re-detect).
7. Lift: `~/rammp-drink.sh pick --start-at lift --stop-after lift` (expect "the cup onto the fingers met ~10 mm along (~1.8 N)",
   "the cup in the fingers at the end of the lift: at 0.53 (held at 0.53)").
8. Put down: `~/rammp-drink.sh put-down --stop-after out` (place, set down by force, release to 0.9, down/back out/up).
   NEVER `put-down --start-at release` after a REFUSED put-down with the cup lifted: take the cup by hand.
9. Back out without lifting (failed open): `~/rammp-drink.sh put-down --start-at release --stop-after out`
   (closes to 0.9, marks the cup not held, down, straight out, up 0.20 m). Then step 1's gaze `leg.sh`.

## 2026-12-07 05:00 UTC carry attempt 1: STOPPED at the open, cup knocked over (no carry run)
gripper close; pick --stop-after find -> handle (0.577 0.460 0.261), window 107 x 64 mm (try 4 had 129 x 87);
chain_best -> leg.sh above 36.68 -79.46 118.57 -93.66 27.79 -34.29 7.58; pick --start-at above --stop-after pre;
overlay_pre printed 5.8 mm -> real -0.2 mm; open.sh -> INSERTED (tool 0.5544 0.4653 0.295, guard 2 N not tripped), then
"missed the handle: the fingers opened fully (0.00)", engine closed and backed out; the watcher saw the cup knocked over.
No force trace exists for the insert (insert.py runs without a record run, so g.save() writes nothing) or the open:
which of the two tipped it is not known. Before the next try, record the insert guard trace and the gripper during the open.
Planned for the carry (not run): RAMMP_SET=motion.free_space.dps=20 ~/rammp-drink.sh pick --start-at carry --stop-after carry
(default free-space cruise is 61 deg/s; put-downs place retraces the carrys timing).
- 05:10 pre stills try 4 vs attempt 1 compared: blue frame px x 266-408 / 265-408, y 293-391 both, posts within 1 px:
  the pre pose relative to the frame was the same, so pre height/depth was not the cause. ("107 x 64" is config window_m.)
- `~/drink-op/rec.py OUT SECONDS` (rpy.sh-style docker, mount /tmp/drinksnap:/out): passive recorder, gripper ~20 Hz,
  /ee_state ~50 Hz to CSV, scene + wrist JPEG ~5 Hz; touch OUT/stop to end early. The scene camera does NOT see the cup.

## 2026-12-07 05:22 UTC attempt 2 (can in the cup, instrumented): insert guard FALSE TRIP, no open
rec.py running (see above); find x2 -> (0.605 0.456 0.260) both; chain_best -> leg.sh above 47.01 -79.15 118.64 -79.62
21.24 -47.31 11.35; pick --start-at above --stop-after pre; overlay real -0.2 mm; frame bbox 265-408 x 290-391 (try4 266-408
x 293-391); open.sh (now insert.py 1.5: leg 1 = 20 mm free air at 1.5 N, noise peak measured, leg 2 at min(1.5, 3x peak)).
Free-air peak 0.97 N -> 1.5 N guard; tripped 72.5 mm into 123 mm on 1.7 N across. Trace = a ~1.3 s, +-1 N oscillation of the
/ee_state estimate the whole way (0.9-1.7 N peaks at 33, 37, 43, 61, 72 mm), no contact (wrist frame: fingers well short).
At 0.010 m/s the observer noise is ~1.7 N peak: a guard <= 1.5 N cannot run. Back: leg.sh above, leg.sh gaze. Cup untouched.
insert_v1.py = the old 2 N single-leg version. insert traces saved to /tmp/drinksnap/insert_<t>.npz (open.sh mounts /out).

## 2026-12-07 05:13 UTC attempt 3 (owner watching, can in cup): pick OK, carry SKIPPED, put-down OK
find x2 (0.605 0.457 0.260); above as attempt 2; pre; overlay 4.6 -> -1.4 mm; open.sh (insert.py 2.5): INSERTED (free-air
peak 1.53 N, leg-2 max 1.81 N, no trip); stop 0.53, push -0.3 N; `pick --start-at lift --stop-after lift`: weight met 28 mm
up (1.6 N), gripper 0.5284 before/after; scene still showed a person seated at the table beside the chair, typing (in reach,
not on the e-stop): carry skipped per the coordinator rule; `put-down --stop-after out`: landed 2 mm high (4.5 N); leg.sh
above, gaze. Cup re-found at (0.598 0.456 0.264). Carry command (not run): RAMMP_SET=motion.free_space.dps=20
~/rammp-drink.sh pick --start-at carry --stop-after carry. /ee_state at rest: <0.1 N p2p; the ~1 N, 1.3-1.7 s swing is in motion only.
05:19 UTC `cycle.sh --no-carry`: all stages OK in 152.5 s (see Fast cycle at the top).
