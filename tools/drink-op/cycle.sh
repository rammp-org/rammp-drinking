#!/usr/bin/env bash
# cycle.sh [--no-carry] [--carry-dps N] [--depth Z] [--across Y] [--stop-after STAGE] [--dry]
# The proven drink cycle in one command: gripper find chain above pre overlay insert open lift [carry hold] putdown gaze.
# One verdict line per stage; on a failed check the stage's safe exit, then exit non-zero. Nothing toward drink_deliver.
# --depth/--across: the grasp keys for this run only (RAMMP_SET); the config is not edited.
set -u
CARRY=1; DPS=20; DEPTH=""; ACROSS=""; STOP=""; DRY=0
while [ $# -gt 0 ]; do case $1 in
  --no-carry) CARRY=0;; --carry-dps) DPS=$2; shift;; --depth) DEPTH=$2; shift;; --across) ACROSS=$2; shift;;
  --stop-after) STOP=$2; shift;; --dry) DRY=1;; *) echo "unknown $1"; exit 2;; esac; shift; done
GAZE="47.64 -82.8 151.39 -78.96 -50.72 -89.93 71.4"; LO=0.49; HI=0.545; GUARD=2.5; OFFSET=6.0; SLIP=0.02
deploy="${RAMMP_DEPLOY:?set RAMMP_DEPLOY to the deployment checkout, e.g. /home/<robot-account>/rammp-deployments/december_2026}"
worlds=planner.world_file=/planner_worlds/drink_world.yaml,planner.world_file_in_planner=/config/robot/curobo/task_worlds/drink_world.yaml
U=$(date -u +%Y%m%d_%H%M%S); OUT=/tmp/drinksnap/cycle_$U; T0=$(date +%s.%N); HOLDING=0; STAGE=start; OV=""; ABOVE=""
CLI=~/rammp-drink.sh; LEG=~/drink-op/leg.sh
now() { date +%s.%N; }
dt() { python3 -c "print('%.1f' % ($(now) - $1))"; }
cmp() { python3 -c "import sys; sys.exit(0 if ($1) else 1)"; }
dockr() { docker run --rm --network host --ipc host --user 1000:1000 --group-add 1004 -e ROS_DOMAIN_ID=0 \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e HOME=/tmp -e RAMMP_SET="$worlds${OV:+,$OV}" \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds/fleet.xml,file:///etc/cyclonedds/robot.xml \
  -v $deploy/config/robots/current/cyclonedds.xml:/etc/cyclonedds/robot.xml:ro \
  -v $deploy/config/dds/cyclonedds-fleet.xml:/etc/cyclonedds/fleet.xml:ro -v /srv/rammp_feeding/config:/config \
  -v /srv/rammp_feeding/runs:/runs -v $deploy/config/robots/current/curobo/task_worlds:/planner_worlds \
  -v $HOME/drink-op:/drink-op:ro -v /tmp/drinksnap:/out --entrypoint /ros_entrypoint.sh \
  ghcr.io/rammp-org/rammp-drinking:latest "$@"; }
py() { dockr python3 "$@"; }
# the CLI with this run's overrides (extra: more RAMMP_SET items)
cli() { if [ $DRY = 1 ]; then echo "  DRY: RAMMP_SET=$OV${EXTRA:+,$EXTRA} rammp-drink.sh $*" >&2; return 0; fi
  local s="$OV"; [ -n "${EXTRA:-}" ] && s="${s:+$s,}$EXTRA"
  RAMMP_SET="$s" $CLI "$@" 2>&1 | grep -vE "pybullet|wrist_mount|^!!!|^\{\"|^\s*$"; }
leg() { if [ $DRY = 1 ]; then echo "  DRY: leg.sh $*" >&2; echo "error_code 0"; else $LEG "$@"; fi; }
grip() { [ $DRY = 1 ] && { echo 0.53; return; }; dockr ros2 topic echo --once /gripper_state 2>/dev/null | awk '/^position/{print $2}'; }
stage() { STAGE=$1; TS=$(now); [ $DRY = 1 ] || echo "$TS $1" >> $OUT/stages.txt; }
ok() { printf "%-8s OK   %6s s  %s\n" "$STAGE" "$(dt $TS)" "$*"; [ "$STOP" = "$STAGE" ] && finish 0; return 0; }
fail() { printf "%-8s FAIL %6s s  %s\n" "$STAGE" "$(dt $TS)" "$*"; safe; finish 1; }
safe() {  # holding: put it down where it was picked (the engine's put-down), then gaze. Not holding: up and gaze
  echo "  safe exit from $STAGE (holding $HOLDING)"   # (insert.py backs out to pre itself; a missed open backs out itself)
  if [ $HOLDING = 1 ]; then cli put-down --stop-after out | grep -E "landed|REFUSED|STOPPED|rror|done"; fi
  case $STAGE in gripper|find|chain) ;; *) [ -n "$ABOVE" ] && leg above $ABOVE >/dev/null; leg gaze $GAZE | tail -1;; esac; }
finish() {
  local pk="na"
  if [ $DRY = 0 ]; then touch $OUT/stop; sleep 2
    pk=$(python3 - "$OUT" <<'PY'
import csv, sys, math
o = sys.argv[1]; st = [l.split() for l in open(o + "/stages.txt")]
r = [[float(v) for v in x.values()] for x in csv.DictReader(open(o + "/ee.csv"))]
out = []
for i, (t, n) in enumerate(st):
    t = float(t); e = float(st[i + 1][0]) if i + 1 < len(st) else 1e18
    w = [x for x in r if t <= x[0] < e]
    if w:
        f0 = w[0][8:11]; out.append("%s %.1f" % (n, max(math.dist(x[8:11], f0) for x in w)))
print(", ".join(out))
PY
); fi
  printf "SUMMARY reached %s exit %s | stop %s | gripper pre-lift %s lifted %s carried %s held %s | tilt %s deg | peak |dF| N: %s | total %s s | rec %s\n" \
    "$STAGE" "$1" "${STOPV:-na}" "${G0:-na}" "${G1:-na}" "${G2:-na}" "${G3:-na}" "${TILT:-na}" "$pk" "$(dt $T0)" "$OUT"
  exit $1; }
# --- this run's grasp keys
if [ $DRY = 1 ]; then read GX GY GZPRE GZ GLX <<< "0.0343 0.0067 0.145 0.022 0.3373"; else
read GX GY GZPRE GZ GLX < <(py -c "from rammp_drinking import config as c; G = c.D().grasp; print(G.pre_m[0], G.pre_m[1], G.pre_m[2], G.inside_bottom_m[2], G.lifted_m[0])" 2>/dev/null | tail -1); fi
setov() { OV="drinking.grasp.pre_m=[$GX, $Y, $GZPRE],drinking.grasp.inside_bottom_m=[$GX, $Y, $Z],drinking.grasp.inside_top_m=[$GX, $Y, $Z],drinking.grasp.lifted_m=[$GLX, $Y, $Z]"; }
Y=${ACROSS:-$GY}; Z=${DEPTH:-$GZ}; [ -n "$ACROSS$DEPTH" ] && setov
echo "cycle $U  across $Y depth $Z  carry $CARRY (dps $DPS)  rec $OUT"
if [ $DRY = 0 ]; then mkdir -p $OUT; chmod 777 $OUT
  docker run --rm -d --name claude_rec_$U --network host --ipc host --user 1004:1006 -e ROS_DOMAIN_ID=0 \
   -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e HOME=/tmp -e CYCLONEDDS_URI=file:///etc/cyclonedds/fleet.xml,file:///etc/cyclonedds/robot.xml \
   -v $deploy/config/robots/current/cyclonedds.xml:/etc/cyclonedds/robot.xml:ro -v $deploy/config/dds/cyclonedds-fleet.xml:/etc/cyclonedds/fleet.xml:ro \
   -v $HOME/drink-op:/drink-op:ro -v /tmp/drinksnap:/out --entrypoint /ros_entrypoint.sh \
   ghcr.io/rammp-org/rammp-drinking:latest python3 /drink-op/rec.py /out/cycle_$U 3600 >/dev/null; fi

stage gripper; cli gripper close >/dev/null; ok "closed to 0.9"

stage find
if [ $DRY = 1 ]; then cli pick --stop-after find; h1="0.605 0.457 0.260"; h2=$h1; else
  h1=$(cli pick --stop-after find | grep -oP "handle at \(\K[^)]+"); h2=$(cli pick --stop-after find | grep -oP "handle at \(\K[^)]+"); fi
[ -n "$h1" ] && [ -n "$h2" ] || fail "no handle found"
cmp "max(abs(a - b) for a, b in zip([$(echo $h1 | tr ' ' ,)], [$(echo $h2 | tr ' ' ,)])) <= 0.003" || fail "detections disagree: ($h1) vs ($h2)"
ok "handle ($h2), twice"

stage chain
if [ $DRY = 1 ]; then echo "  DRY: chain_best.py" >&2; ABOVE="47.01 -79.15 118.64 -79.62 21.24 -47.31 11.35"; else
ABOVE=$(py /drink-op/chain_best.py 2>&1 | python3 -c '
import sys, re
c = [(float(m[1]), float(m[2]), m[3]) for l in sys.stdin for m in [re.match(r"min margin ([\d.]+) step-from-gaze ([\d.]+) above \[([^]]+)\]", l)] if m]
c = [x for x in c if x[0] >= 28]
print(" ".join(min(c, key=lambda x: x[1])[2].replace(",", " ").split()) if c else "")'); fi
[ -n "$ABOVE" ] || fail "no arm shape with margin >= 28"
ok "above [$ABOVE]"

stage above; leg above $ABOVE | grep -q "error_code 0" || fail "joint move refused"; ok

stage pre; o=$(cli pick --start-at above --stop-after pre)
[ $DRY = 1 ] || echo "$o" | grep -q "step_end.: .pre" || fail "$(echo "$o" | grep -E "STOPPED|REFUSED|rror" | head -1)"; ok

stage overlay; prev=""
for k in 0 1 2; do
  if [ $DRY = 1 ]; then echo "  DRY: overlay_pre.py /out/cycle_$U/pre_$k.jpg" >&2; e=5.8; else
    e=$(py /drink-op/overlay_pre.py /out/cycle_$U/pre_$k.jpg 2>&1 | grep -oP "fingers \K-?[0-9.]+(?= mm to image-RIGHT)"); fi
  [ -n "$e" ] || fail "posts not found in the wrist frame"
  real=$(python3 -c "print(round($e - $OFFSET, 1))")
  [ -z "$prev" ] || cmp "abs($real) < abs($prev)" || fail "across error did not shrink ($prev -> $real mm)"
  cmp "abs($real) <= 2" && break
  [ $k = 2 ] && fail "across error $real mm after 2 corrections"
  Y=$(python3 -c "print(round($Y + $real / 1000, 4))"); setov; prev=$real
  echo "  across error $real mm: across -> $Y, back to pre"; cli pick --start-at pre --stop-after pre >/dev/null
done
ok "real across error $real mm (across $Y)"

stage insert
if [ $DRY = 1 ]; then echo "  DRY: insert.py $GUARD" >&2; o="INSERTED (dry)"; else
  o=$(py /drink-op/insert.py $GUARD 2>&1 | grep -E "^INSERT|^NOISE|^LEG2|^TRACE"); fi
echo "$o" | grep -q "^INSERTED" || fail "$(echo "$o" | tr '\n' ' ')"
ok "$(echo "$o" | grep -E "^NOISE|^LEG2" | tr '\n' ' ')"

stage open
o=$(cli pick --start-at top --stop-after hold); [ $DRY = 1 ] && o="the fingers stopped at 0.53 push -0.3 N"
echo "$o" | grep -qE "missed|STOPPED" && fail "$(echo "$o" | grep -E "missed|STOPPED" | head -1)"
STOPV=$(echo "$o" | grep -oP "stopped at \K[0-9.]+" | head -1)
[ -n "$STOPV" ] || fail "no stop value"
if ! cmp "$LO <= $STOPV <= $HI"; then
  cli gripper close >/dev/null; cli put-down --start-at release --stop-after out >/dev/null
  fail "stop $STOPV outside $LO-$HI: closed and backed out"; fi
HOLDING=1; ok "stop $STOPV, push $(echo "$o" | grep -oP "push \K[-+0-9.]+ N")"

stage lift; G0=$(grip); o=$(cli pick --start-at lift --stop-after lift); G1=$(grip)
[ $DRY = 1 ] || echo "$o" | grep -q "step_end.: .lift" || fail "$(echo "$o" | grep -E "STOPPED|REFUSED|rror|did not" | head -1)"
cmp "abs($G1 - $G0) <= $SLIP" || fail "gripper moved $G0 -> $G1"
ok "gripper $G0 -> $G1; weight met $(echo "$o" | grep -oP "met \K[^,]*,? ?\([^)]*\)" | head -1)"

if [ $CARRY = 1 ]; then
  stage carry; EXTRA="motion.free_space.dps=$DPS"; for n in 1 2 3 4; do o=$(cli pick --start-at carry --stop-after carry); echo "$o" | grep -q "planner busy" || break; echo "  planner busy, carry retry $n"; sleep 2; done; EXTRA=""; G2=$(grip)
  [ $DRY = 1 ] || echo "$o" | grep -q "step_end.: .carry" || fail "$(echo "$o" | grep -E "STOPPED|REFUSED|rror|Plan" | head -1)"
  cmp "abs($G2 - $G0) <= $SLIP" || fail "gripper moved $G0 -> $G2"
  ok "gripper $G2; $(echo "$o" | grep "drink_hold" | grep -oE "planned: [0-9]+ waypoints.*|re-timed: [0-9.]+ s|done in [0-9.]+ s" | tr '\n' ' ')"
  stage hold; [ $DRY = 1 ] || sleep 5; G3=$(grip)
  TILT=$( [ $DRY = 1 ] && echo 0.0 || cli state | grep -oP "the drink \K[0-9.]+(?= deg off vertical)")
  cmp "abs($G3 - $G0) <= $SLIP" || fail "gripper moved $G0 -> $G3 in the hold"
  ok "5 s, gripper $G3, the drink $TILT deg off vertical"
fi

stage putdown; o=$(cli put-down --stop-after out)
[ $DRY = 1 ] || echo "$o" | grep -q "put_down.: True" || fail "$(echo "$o" | grep -E "STOPPED|REFUSED|rror|miss" | head -1)"
HOLDING=0; ok "$(echo "$o" | grep -oP "landed .*|set the cup down +done in [0-9.]+ s" | head -1)"

stage gaze; leg gaze $GAZE | grep -q "error_code 0" || fail "gaze move refused"; ok
finish 0
