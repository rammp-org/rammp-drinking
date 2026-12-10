#!/usr/bin/env bash
# tests/e2e_can_sweep.py on a running robot's own stack (its description node and its shared planner, as sheppy runs
# them), plan only: no trajectory is sent, the arm never moves. A throwaway container of the deployed drinking image on
# the host network with the robot's DDS files, this checkout at /work, a COPY of the site's state folder (the sweep
# rewrites its last_mouth.json's time). Run on the robot:
#   tests/can_sweep_live.sh [x,y ...]
# DEPLOY: the robot's rammp-deployments december_2026 folder; IMG: the drinking image the node runs.
set -euo pipefail
cd "$(dirname "$0")/.."
DEPLOY=${DEPLOY:-/home/snorlax/rammp-deployments/december_2026}
IMG=${IMG:-ghcr.io/rammp-org/rammp-drinking:latest}
SITE=$(mktemp -d)
trap 'rm -rf "$SITE"' EXIT
cp -a /srv/rammp_feeding/config/. "$SITE/" 2>/dev/null || true
rm -rf "$SITE/engines"
docker run --rm --network host --ipc host --user "$(id -u):$(id -g)" \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds/fleet.xml,file:///etc/cyclonedds/robot.xml \
  -v "$DEPLOY/config/dds/cyclonedds-fleet.xml:/etc/cyclonedds/fleet.xml:ro" \
  -v "$DEPLOY/config/robots/current/cyclonedds.xml:/etc/cyclonedds/robot.xml:ro" \
  -v "$PWD:/work:ro" -w /work -v "$SITE:/site" -e RAMMP_STATE_DIR=/site -e HOME=/tmp -e STANDS -e GAPS $IMG \
  bash -c ". /opt/ros/humble/setup.sh && . /ros2_ws/install/setup.sh && . /module_ws/install/setup.sh && \
  python3 -W ignore tests/e2e_can_sweep.py $*"
