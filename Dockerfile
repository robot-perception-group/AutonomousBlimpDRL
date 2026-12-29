# Residual-RL blimp control (IROS 2022): simulator, SITL firmware and released policy.
#
# Build (from the repository root):
#   docker build -t blimp_drl:demo .
# Run the default demo (about 6 min, headless, no GPU, no training):
#   docker run --rm --cpus=3 --shm-size=2g blimp_drl:demo
# Robustness evaluation of the paper (Table 3): see docker/REPLICATION_LOG.md, "How to reproduce".
FROM osrf/ros:noetic-desktop-full

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
# Parallel compile jobs: docker build --build-arg JOBS=8 ...
ARG JOBS=3

# snapshots.ros.org answers 403 Forbidden: use packages.ros.org with the current key.
RUN rm -f /etc/apt/sources.list.d/ros1-snapshots.list /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-noetic-octomap-ros ros-noetic-octomap-msgs ros-noetic-control-toolbox \
        ros-noetic-mavlink ros-noetic-mavros-msgs ros-noetic-gazebo-ros-control \
        ros-noetic-effort-controllers ros-noetic-joint-state-publisher ros-noetic-joy \
        libgoogle-glog-dev protobuf-compiler libprotobuf-dev libyaml-cpp-dev \
        qtbase5-dev qt5-qmake build-essential git screen bc psmisc procps python3-pip \
    && rm -rf /var/lib/apt/lists/*

# The authors' scripts expect ~/catkin_ws and the LibrePilot Makefile refuses to run as root.
# LibrePilot's version script needs Python 2; the simulator's nodes start with "env python"
RUN apt-get update && apt-get install -y --no-install-recommends python2 python-is-python3 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -s /bin/bash blimp && mkdir -p /run/screen && chmod 1777 /run/screen
USER blimp
WORKDIR /home/blimp

# Simulator, branch abcdrl, at the commit of the day test_agent.py was finished (9 March 2022).
# Its next commit moves LibrePilot to a version with a geofence (default +-30 m, 2-20 m high):
# outside it the firmware ignores /actuatorcommand, so no policy can fly at the 100 m used here.
RUN mkdir -p catkin_ws/src && cd catkin_ws/src \
    && git clone -q -b abcdrl https://github.com/Ootang2019/airship_simulation.git \
    && cd airship_simulation && git checkout -q bb06d13 \
    && git submodule update --init --recursive --depth 1

# LibrePilot firmware for software in the loop (no ground-station GUI needed).
RUN cd catkin_ws/src/airship_simulation/LibrePilot \
    && make -j$JOBS fw_simposix

RUN source /opt/ros/noetic/setup.bash && cd catkin_ws && catkin_make -j$JOBS -DCMAKE_BUILD_TYPE=Release

# Python packages of the checkpoint (ray 1.9.0, December 2021)
RUN python3 -m pip install --user --no-cache-dir "pip<24" "setuptools<60" wheel \
    && python3 -m pip install --user --no-cache-dir torch==1.10.1+cpu \
        -f https://download.pytorch.org/whl/cpu/torch_stable.html \
    && python3 -m pip install --user --no-cache-dir "ray[rllib]==1.9.0" gym==0.18.0 numpy==1.19.5 \
        "pandas<1.3" "protobuf<3.21" "aioredis<2" "redis<4" "opencv-python-headless<4.6" "scikit-image<0.19" \
        line_profiler==3.5.1 transforms3d==0.3.1 stable-baselines3==1.1.0

# The scripts hard-code ~/catkin_ws/src/AutonomousBlimpDRL. The packages are used through
# PYTHONPATH, as the README suggests, because both setup.py files install nothing importable.
COPY --chown=blimp:blimp . /home/blimp/catkin_ws/src/AutonomousBlimpDRL
RUN source /opt/ros/noetic/setup.bash && cd catkin_ws && catkin_make -j$JOBS --pkg path_planner

ENV GAZEBO_SPEED=1
USER blimp
CMD ["/home/blimp/catkin_ws/src/AutonomousBlimpDRL/docker/run_demo.sh"]
