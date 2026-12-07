# drink-op: the hand-run Snorlax pick (bench tools, one robot)

These are the operator scripts that picked up, lifted, carried and put down the cup on Snorlax on 2026-12-07, run
from the robot's shell one stage at a time. They are bench tools for that one robot. Paths, joint values, the
gaze pose and the thresholds in them are Snorlax's. Since #30, the engine's own `pick_up_drink` runs the same checks:
arm shape, insert guard, seat check and re-seat, the still lift check, and waiting while the planner is busy.
The engine's pick replaces these scripts. They are kept for debugging a pick stage by stage.

- `RUNBOOK.md`: the sequence, the config in force and each attempt's notes. Read it before running anything.
- `cycle.sh`: the whole cycle in one command, with one verdict line per stage.
- `insert.py`, `open.sh`: the guarded insert, then the engine's open.
- `overlay_pre.py`, `chain_best.py`, `gaze_level.py`: the across check at pre, the arm-shape search and a level gaze.
- `leg.sh`, `jmove.py`, `rpy.sh`: a planner-checked joint move, and the docker wrapper for the python tools.
- `rec.py`: a passive recorder (gripper, `/ee_state`, camera frames).

Setup:
- The scripts expect to sit in `~/drink-op` on the robot.
- The shell scripts read the deployment checkout from `RAMMP_DEPLOY`, for example
  `/home/<robot-account>/rammp-deployments/december_2026`.
- `~/rammp-drink.sh` must be the CLI wrapper from docs/porting.md.

Safety:
- The scripts move the arm. Keep someone at the e-stop.
- Stop `sheppy-drinking` and `sheppy-feeding` first, as the runbook says.
- `rec.py` saves camera frames, which may show people. Keep them on the robot or an operator's machine and never
  commit them.
