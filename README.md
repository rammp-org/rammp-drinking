# rammp_drinking

Robot-assisted drinking on the Kinova Gen3, as a RAMMP module: it picks the user's cup up by its handle, brings it to
their open mouth, holds it there for a sip, and sets it back where it stood. It is the drinking skill of the earlier
RAMMP system (empriselab/RAMMP: pick_drink, transfer_drink, stow_drink), on the December platform.

It runs as a capability engine (rammp-kitchen-capability-engines' `CapabilityEngine`, engine id `drinking`): the
orchestrator starts its actions, `pick_up_drink`, `give_sip` (one sip) and `put_down_drink`, and nothing moves otherwise
([interface](docs/interface.md)). The `rammp-drink` command runs the same steps by hand, for setting up a site.

It is built on rammp-feeding's image and uses its code as it is: the guarded arm (every move checked as it runs), the
shared planner's paths checked for what the gripper holds, the wrist camera, MediaPipe's face and the presentation at
the mouth. It shares feeding's state folder: one site file, one table, one wrist camera mount, one home pose. Drinking
needs the gripper empty: the fork comes out first (by hand, or by rammp-feeding's put_down_fork where it hangs on a
stand) and goes back after (pick_up_fork).

**Version 0.2.12:** `ghcr.io/rammp-org/rammp-drinking:0.2.12` (GHCR, arm64; also `:latest` and `:sha-<commit>`), with
rammp-feeding's source at the Dockerfile's `FEEDING_REF` vendored in, for the arm stack's 2.0 generation
(kinova-gen3-ros2 2.0.0, rammp-curobo 2.1.0's interfaces). CI tags each merge to main with package.xml's version, so every PR that
changes the image bumps it (package.xml and setup.py), or the merge overwrites the previous version's tag.

**The vessel (0.2.28):** `drinking.vessel` picks what the drink is in. `can` (the default) is a standard 12 oz soda can
standing upright: SAM3 finds it in the wrist camera, its axis comes from the seen front and the known 66 mm diameter,
and the grip is 75% of its height above the table. The fully open fingers come in level round its side, close toward a
55 mm gap under the gripper's lowest force (whichever comes first), and open again to set it down
(`rammp_drinking/can.py`, `drinking.can`). `mug` is the cup with a handle as before: the closed fingers go into its
loop and open to hold it. On a robot, `drinking: {vessel: can}` in `local.yaml` is all the can needs; the mug's
measured values stay in the file for `vessel: mug`.

## How a drink goes
Run the entire drinking flow one sub-part at a time (verify each step, then run the next):

| Step | Command | What it does |
| --- | --- | --- |
| 1 | `rammp-drink detect-drink` | Close tips, move to `drink_gaze`, segment the black handle hole (`SAM3`), save pick plan |
| 2 | `rammp-drink pickup-drink` | Move above & into handle, open grippers fully (`0.0`) to lock grooves, lift upright & carry level to `drink_hold` |
| 3 | `rammp-drink face-user` | Rotate cup upright to `drink_deliver` (straw rotated `+90°` parallel to wrist camera, facing user) |
| 4 | `rammp-drink detect-mouth` | Run MediaPipe open-mouth detection & save 3D mouth depth (`last_mouth.json`) |
| 5 | `rammp-drink approach-drink` | Move straw straight toward the user (`drinking.delivery.stop_m = 0.10 m` = 10 cm stop) |
| 6 | `rammp-drink sip-wait` | Hold at mouth for `drinking.sip_s` (`5.0 s`) so the user can drink |
| 7 | `rammp-drink retract-drink` | Come straight back to `drink_deliver` & retrace to `drink_hold` |
| 8 | `rammp-drink place-drink` | Rotate upright back over table & lower cup onto table |
| 9 | `rammp-drink release-drink` | Close grippers (`1.0`), back off out of handle, and go to `home` |

- **Combine steps 8 + 9:** `rammp-drink putdown-drink` (or `rammp-drink put-down`).
- **One-command full cycle:** `rammp-drink drink`.
- **Fine-grained stage slicing:** `rammp-drink pick|sip|put-down [--start-at S] [--stop-after S]` (`pick`: `gaze|find|above|pre|in|top|hold|lift|carry`; `sip`: `swing|look|wait|approach|sip|back`; `put-down`: `place|lower|release|out|home`).
- **Reconfigure between experiments:** `rammp-drink site show` / `rammp-drink site set --drink-sip 5.0 --drink-stop 0.10 --drink-rise 0.085 --cup-prompts "black handle,cup handle"`. See `rammp/docs/flatbot_runbook.md` for the complete operator test sequence.

Every path that carries the cup is the shared planner's `HOLD_LEVEL` path (its tilt held all the way) round the arm's
base the short way, and we check it again for the cup's tilt and its shape against the table and the user before it
runs. Every way back retraces its way out, so no joint winds up (the wrist camera's cable).

## Getting started
On a robot already set up for rammp-feeding:
1. **Site file:** add the `drinking:` section of [`config/machines/template.yaml`](config/machines/template.yaml) to
   `/srv/rammp_feeding/config/local.yaml`. Measure the cup with a ruler, and set `workspace.table_height_m`, which
   feeding uses too.
2. **Poses:** take the fork out of the gripper. Then `rammp-drink capture drink_gaze`, `drink_hold` and `drink_deliver`
   (place the cup in the gripper by hand for the last two: `rammp-drink gripper close`, the handle over the fingers,
   `rammp-drink gripper open`).
3. **Check:** `rammp-drink check`. Then `rammp-drink pick`, `sip` and `put-down` by hand; under the orchestrator, the
   `drinking` node's actions.

The [deployment checklist](docs/porting.md) has the details.

## Layout
```
rammp_drinking/  engine.py (the node)  cli.py (the rammp-drink command)  actions.py (pick_up, give_sip, put_down)
                 handle.py (the handle and the grasp)  mug.py (the cup and the planner's world)  config.py
                 vessel.py (drinking.vessel: can | mug)  can.py (the soda can: found, squeezed, let go)
config/          drinking.yaml (every tuned value), machines/template.yaml
launch/  tests/
tools/drink-op/  the hand-run Snorlax pick's bench scripts (2026-12-07; replaced by the engine's pick since #30)
```

## Build and test
Tests run on an arm64 Docker host (a Jetson), not on a laptop:
```bash
docker build -t rammp_drinking:dev .
# another base image (the default is the arm64 Jetson one): docker build --build-arg BASE=<image> -t rammp_drinking:dev .
docker run --rm -v "$PWD:/work" -w /work rammp_drinking:dev bash tests/offline.sh   # unit tests (unit_force: the force switches) + the whole drink (fake robot)
ROBOT=<rammp-deployments config/robots/<robot>> tests/test_e2e.sh                   # the node's actions through the real 2.0
                                                                                     # driver, description and planner (a CUDA
                                                                                     # host); then the node as sheppy starts it
```
Both run on two test sites (`tests/fixture.py`): the arm level on its mount (the default) and `RAMMP_TEST_SITE=tilt30`,
rammp-feeding's arm leaning 30 deg (for the end to end, a robot folder of such an arm).
To release: bump `<version>` in package.xml and merge to main. CI publishes `ghcr.io/rammp-org/rammp-drinking:<version>`
and `:latest`; the manifest follows `:latest`, so sheppy pulls it at the next start.
