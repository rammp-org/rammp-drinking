#!/usr/bin/env bash
# open.sh: guarded insert to inside_bottom (insert.py), then the engine's open (pick top..hold); prints the stop.
deploy="${RAMMP_DEPLOY:?set RAMMP_DEPLOY to the deployment checkout, e.g. /home/<robot-account>/rammp-deployments/december_2026}"
docker run --rm --network host --ipc host --user 1000:1000 --group-add 1004 -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e HOME=/tmp \
  -e RAMMP_SET=planner.world_file=/planner_worlds/drink_world.yaml,planner.world_file_in_planner=/config/robot/curobo/task_worlds/drink_world.yaml \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds/fleet.xml,file:///etc/cyclonedds/robot.xml -v $deploy/config/robots/current/cyclonedds.xml:/etc/cyclonedds/robot.xml:ro \
  -v $deploy/config/dds/cyclonedds-fleet.xml:/etc/cyclonedds/fleet.xml:ro -v /srv/rammp_feeding/config:/config -v /srv/rammp_feeding/runs:/runs \
  -v $deploy/config/robots/current/curobo/task_worlds:/planner_worlds -v $HOME/drink-op:/drink-op:ro -v /tmp/drinksnap:/out \
  --entrypoint /ros_entrypoint.sh ghcr.io/rammp-org/rammp-drinking:latest python3 /drink-op/insert.py 2.5 2>&1 | grep -E "^INSERT|^BACKED|^NOISE|^TRACE|^LEG2" | tee /tmp/insert_out.txt; ok=$(grep ^INSERTED /tmp/insert_out.txt)
[ -n "$ok" ] || exit 3
~/rammp-drink.sh pick --start-at top --stop-after hold 2>&1 | grep -E "against|stopped at|push|STOPPED|REFUSED|missed|tool  "
