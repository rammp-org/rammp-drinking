#!/usr/bin/env bash
# Fast parallel offline test suite for rammp_drinking (no arm or ROS required).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
JOBS=${JOBS:-6}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

run_job() {
  local id="$1"; shift
  local label="$1"; shift
  local log="$TMP/$id.log"
  local t0=$SECONDS
  "$@" < /dev/null >"$log" 2>&1
  local rc=$?
  local dt=$((SECONDS - t0))
  if [ $rc -eq 0 ]; then
    printf "  PASS (%2ds) %s\n" "$dt" "$label"
  else
    printf "  FAIL (%2ds) %s (rc=%d)\n" "$dt" "$label" "$rc"
    tail -n 30 "$log" | sed 's/^/    /'
    echo 1 > "$TMP/$id.fail"
  fi
}

pids=()
queue() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 0.1; done
  run_job "$@" &
  pids+=($!)
}

echo "== drinking unit tests & scenarios (parallel, jobs=$JOBS)"
n=0
for t in \
  tests/unit_test.py \
  tests/unit_collision_fixes.py \
  tests/unit_sip_choice.py \
  tests/unit_ui_parity.py \
  tests/unit_pick_checks.py \
  tests/unit_gaze.py \
  tests/unit_reachability.py \
  tests/unit_spline.py \
  tests/unit_handle_pre_recal.py \
  tests/unit_can.py \
  tests/unit_meal_direct.py \
  tests/unit_take_back.py \
  tests/unit_round_fit.py; do
  n=$((n + 1))
  queue "u$n" "$t" "$PY" -W ignore "$t"
done
queue "f1" "unit_force.py [level]" env RAMMP_TEST_SITE=level "$PY" -W ignore tests/unit_force.py
queue "f2" "unit_force.py [tilt30]" env RAMMP_TEST_SITE=tilt30 "$PY" -W ignore tests/unit_force.py
queue "d1" "test_drink.py [level]" "$PY" -W ignore tests/test_drink.py
queue "d2" "test_drink.py [tilt30]" env RAMMP_TEST_SITE=tilt30 "$PY" -W ignore tests/test_drink.py
queue "d3" "test_drink.py [update_scene]" env RAMMP_TEST_SET=planner.world_via=update_scene "$PY" -W ignore tests/test_drink.py
queue "d4" "test_drink.py [file fallback]" env RAMMP_TEST_SET=planner.world_via=file "$PY" -W ignore tests/test_drink.py

for p in "${pids[@]}"; do wait "$p"; done

if ls "$TMP"/*.fail >/dev/null 2>&1; then
  echo "OFFLINE FAILED"
  exit 1
fi
echo "OFFLINE OK"
