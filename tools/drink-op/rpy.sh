#!/usr/bin/env bash
# python3 /drink-op/SCRIPT ARGS in the drinking image, with the CLI wrapper's DDS settings.
deploy="${RAMMP_DEPLOY:?set RAMMP_DEPLOY to the deployment checkout, e.g. /home/<robot-account>/rammp-deployments/december_2026}"
exec docker run --rm -i --label rammp-cli=1 --network host --ipc host --user 1000:1000 \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds/fleet.xml,file:///etc/cyclonedds/robot.xml -e HOME=/tmp \
  -v $deploy/config/robots/current/cyclonedds.xml:/etc/cyclonedds/robot.xml:ro \
  -v $deploy/config/dds/cyclonedds-fleet.xml:/etc/cyclonedds/fleet.xml:ro \
  -v $HOME/drink-op:/drink-op:ro --entrypoint /ros_entrypoint.sh \
  ghcr.io/rammp-org/rammp-drinking:latest python3 /drink-op/"$@"
