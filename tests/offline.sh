#!/usr/bin/env bash
# Everything that runs without the arm or ROS, in the module's image (rammp_feeding's source and test pieces at
# /module_ws/src/rammp_feeding, FEEDING_SRC): the unit tests and the whole drink against tests/cup_robot.py, on both
# test sites (rammp_feeding's tests/fixture.py: level, and tilt30).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
fail=0
echo "== unit tests"; $PY -W ignore tests/unit_test.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_test.py; fail=1; }
echo "== collision injection fixes"; $PY -W ignore tests/unit_collision_fixes.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_collision_fixes.py; fail=1; }
echo "== give_sip's own buttons (sip / put the cup down)"; $PY -W ignore tests/unit_sip_choice.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_sip_choice.py; fail=1; }
echo "== drinking UI parity (wrist view, sip panel, pick retry)"; $PY -W ignore tests/unit_ui_parity.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_ui_parity.py; fail=1; }
for site in level tilt30; do                    # the force switches: rammp_feeding's force.py, drinking's set-down and sip
  echo "== the force switches, $site"; RAMMP_TEST_SITE=$site $PY -W ignore tests/unit_force.py 2>&1 | tail -1 | grep -q OK \
    || { RAMMP_TEST_SITE=$site $PY -W ignore tests/unit_force.py; fail=1; }
done
echo "== the pick's checks (arm shape, centre, insert guard, seat)"; $PY -W ignore tests/unit_pick_checks.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_pick_checks.py; fail=1; }
echo "== the look at the tapped cup (drinking.gaze_from_selection)"; $PY -W ignore tests/unit_gaze.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_gaze.py; fail=1; }
echo "== fully open on the handle (drinking.grasp.open_hold)"; $PY -W ignore tests/unit_open_hold.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_open_hold.py; fail=1; }
echo "== the soda can (drinking.vessel can: found, squeezed, missed, put down; the mug's settings untouched)"; $PY -W ignore tests/unit_can.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_can.py; fail=1; }
echo "== the can's reach before the look, Snorlax's arm (the two cans refused on 2026-12-08 pass; a far one refused fast)"; $PY -W ignore tests/unit_can_reach.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_can_reach.py; fail=1; }
echo "== C4 quintic B-spline trajectories (motion.spline.use)"; $PY -W ignore tests/unit_spline.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_spline.py; fail=1; }
printf "== drink "; $PY tests/test_drink.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || { $PY tests/test_drink.py; fail=1; }
printf "== tilt30 drink "                       # rammp_feeding's tilt30 site: the arm leaning 30 deg, the user to its right
RAMMP_TEST_SITE=tilt30 $PY tests/test_drink.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== drink, the planner's boxes over update_scene "  # rammp_feeding's planner.world_via
RAMMP_TEST_SET=planner.world_via=update_scene $PY tests/test_drink.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
[ $fail = 0 ] && echo "OFFLINE OK" || { echo "OFFLINE FAILED"; exit 1; }
