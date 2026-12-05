# syntax=docker/dockerfile:1
# rammp_drinking as a standalone RAMMP module image: the drinking engine (capability_engine.CapabilityEngine) and the
# rammp-drink CLI, on rammp_feeding's guarded arm, path checks, cameras, MediaPipe face and the engine contract, which
# this module uses as they are (the version pinned below). CPU only: SAM3 and cuRobo are their own nodes.
#
# rammp_feeding's source (and everything it in turn vendors -- capability_engine/capability_ui,
# rammp_curobo_interfaces) is vendored into this image's own workspace at build time,
# the same way rammp_feeding vendors those from their own repos, instead of this image being FROM rammp_feeding's
# published one. That keeps this repo's image self-contained: it builds and publishes independently of whether
# rammp-feeding's own image has been published, and the two are not coupled at pull time.
# The base carries all seven rammp-interfaces-ros2 packages at v2.3.0, the release every RAMMP module image compiles.
ARG BASE=ghcr.io/rammp-org/rammp-base:2.4.0-jp6
FROM ${BASE}

# numpy's BLAS on one thread: rammp_feeding's depth medians and path checks otherwise take every core of the Jetson
ENV OPENBLAS_NUM_THREADS=1
WORKDIR /module_ws

# rammp_feeding.arm's self.arm plans and checks poses on a PyBullet model; PyPI ships no arm64 wheel, so it compiles
# here (the version capability_engine's goldens were recorded with). Its own layer, before the sources.
RUN pip3 install --no-cache-dir pybullet==3.2.7

# MediaPipe's face landmarker (CPU, for rammp_feeding.face) and its model; OpenCV (contrib: ArUco's CharucoDetector,
# >= 4.7) for the handle/ChArUco vision code, pinned to what mediapipe 0.10.15 resolves with numpy < 2
RUN pip3 install --no-cache-dir "mediapipe==0.10.15" "numpy<2" "opencv-contrib-python==4.11.0.86" \
    && mkdir -p /opt/models && curl -fsSL -o /opt/models/face_landmarker.task \
       https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# rammp_feeding's own source, pinned to a commit of rammp-feeding; and everything that repo's own Dockerfile
# vendors the same way (the planner's interfaces and the engine contract) -- keep these three ARGs in sync with
# rammp-feeding/Dockerfile's own pins. The rammp_ui_bridge_interfaces capability_ui's RunUI needs and the
# ExecuteAction token capability_engine reads come with the base (interfaces v2.1.0 and later).
# (OpenCV and MediaPipe need libGL and GLib, below; the rest comes from rosdep.)
ARG FEEDING_REF=cf6699be9eb0c3c086265bdae4782aa04212b157
# UpdateScene lets drinking send collision boxes directly to the planner.
ARG CUROBO_REF=v2.1.0
ARG ENGINES_SHA=6bf729f4f2db281a85d793208079aee9386b6c9b
ADD https://github.com/rammp-org/rammp-feeding/archive/${FEEDING_REF}.tar.gz /tmp/feeding.tar.gz
ADD https://github.com/rammp-org/RAMMP-CuRobo/archive/refs/tags/${CUROBO_REF}.tar.gz /tmp/curobo.tar.gz
ADD https://github.com/rammp-org/rammp-kitchen-capability-engines/archive/${ENGINES_SHA}.tar.gz /tmp/engines.tar.gz
RUN mkdir -p src/rammp_feeding \
    && tar -xzf /tmp/feeding.tar.gz -C src/rammp_feeding --strip-components=1 \
    && tar -xzf /tmp/curobo.tar.gz -C src --strip-components=1 --wildcards '*/rammp_curobo_interfaces' \
    && tar -xzf /tmp/engines.tar.gz -C src --strip-components=1 --wildcards '*/capability_engine' '*/capability_ui' \
    && rm /tmp/feeding.tar.gz /tmp/curobo.tar.gz /tmp/engines.tar.gz

COPY . /module_ws/src/rammp_drinking/
RUN . /opt/ros/humble/setup.sh \
    && . /ros2_ws/install/setup.sh \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rosdep update --rosdistro humble \
    && rosdep install --from-paths src --ignore-src -y \
    && rm -rf /var/lib/apt/lists/* \
    && colcon build \
    && rm -rf /module_ws/build /module_ws/log

# `ros2 launch` on Humble has no SIGTERM handler: as PID 1 it would ignore docker stop's SIGTERM until SIGKILL. On SIGINT
# it stops its node, which cancels the action in flight and lets the arm settle first.
STOPSIGNAL SIGINT
CMD ["ros2", "launch", "rammp_drinking", "drinking.launch.py"]
