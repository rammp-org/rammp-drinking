#!/usr/bin/env bash
# leg.sh NAME J1..J7: planner check, then a direct joint move at 0.2 (one retry on a refusal).
name=$1; shift
p=$(~/drink-op/rpy.sh jmove.py plan 0.2 "$@" 2>&1 | grep -E "^success|travel")
echo "[$name] plan: $p" | tr "\n" " "; echo
echo "$p" | grep -q "^success True" || { echo "[$name] PLAN FAILED, not moving"; exit 3; }
for i in 1 2; do
  out=$(~/drink-op/rpy.sh jmove.py move 0.2 "$@" 2>&1 | grep -E "error_code|^end|REFUSED")
  echo "[$name] $out" | tr "\n" " "; echo
  echo "$out" | grep -q "error_code 0" && exit 0
  docker logs --since 30s sheppy-arm 2>&1 | grep -i "e-stop" | tail -2; sleep 3
done
exit 4
