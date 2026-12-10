#!/usr/bin/env bash
# The can's pick on a robot's own planner for many places (tests/e2e_can_sweep.py), in a ROS domain of its own (any
# other stack on the host is left alone): its description node (kinova-gen3-ros2, the robot's mount.yaml), its
# RAMMP-CuRobo node with the robot's curobo/planner.yaml (the chair and the person in every world), and the module's
# image running the sweep against a copy of the robot's state folder. Nothing moves.
#   ROBOT=<rammp-deployments config/robots/<robot>> SITE=<a copy of its /srv/rammp_feeding/config> tests/can_sweep.sh
#   [x,y ...]
# A CUDA host (the planner); the first run compiles the planner's kernels (kept in curobo_kernel_cache).
set -euo pipefail
cd "$(dirname "$0")/.."
IMG=${IMG:-rammp-drinking:can-round-fit}
ARM=${ARM:-ghcr.io/rammp-org/kinova-gen3-ros2:2.3.1}
PLANNER=${PLANNER:-ghcr.io/rammp-org/rammp-curobo:2.1.0}
ROBOT=${ROBOT:?a robot config folder: mount.yaml and curobo/}
SITE=${SITE:?a copy of the robot state folder}
D="-e ROS_DOMAIN_ID=${SWEEP_DOMAIN:-78}"
DOM=${SWEEP_DOMAIN:-78}
names="rammp-can-sweep-model-$DOM rammp-can-sweep-planner-$DOM"
docker rm -f $names >/dev/null 2>&1 || true
trap 'docker rm -f $names >/dev/null 2>&1 || true' EXIT
docker run -d --name rammp-can-sweep-model-$DOM $D -v "$ROBOT:/config/robot:ro" $ARM \
  ros2 launch kinova_gen3_description description.launch.py mount_file:=/config/robot/mount.yaml >/dev/null
PARAMS=$(mktemp -d)
printf 'rammp_curobo:\n  ros__parameters:\n    config: /config/robot/curobo/planner.yaml\n    world: ""\n' > "$PARAMS/planner.yaml"
docker run -d --name rammp-can-sweep-planner-$DOM --network container:rammp-can-sweep-model-$DOM $D --runtime nvidia \
  -v "$ROBOT:/config/robot:ro" -v curobo_kernel_cache:/root/.cache -v "$PARAMS/planner.yaml:/params.yaml:ro" $PLANNER \
  /opt/rammp_curobo/rammp_curobo_ros/lib/rammp_curobo_ros/planner_node --ros-args --params-file /params.yaml >/dev/null
docker run --rm --network container:rammp-can-sweep-model-$DOM $D -v "$PWD:/work:ro" -w /work -v "$SITE:/site" \
  -e RAMMP_STATE_DIR=/site -e STANDS -e GAPS $IMG bash -c ". /opt/ros/humble/setup.sh && . /ros2_ws/install/setup.sh && \
  . /module_ws/install/setup.sh && python3 -W ignore tests/e2e_can_sweep.py $*" \
  || { echo "--- the planner's log"; docker logs --tail 40 rammp-can-sweep-planner-$DOM; exit 1; }
