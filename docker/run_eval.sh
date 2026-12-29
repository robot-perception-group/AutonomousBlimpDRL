#!/bin/bash
# Usage: run_eval.sh <out dir> [eval_blimp.py options]
# Optional: GAZEBO_SPEED (default 1) scales real_time_update_rate of the authors' world.
#           MIXER_PATCH=1 runs a copy of test_agent.py with docker/mixer_param.patch.
OUT=$1; shift
mkdir -p "$OUT"
source "$HOME/catkin_ws/devel/setup.bash"
REPO="$HOME/catkin_ws/src/AutonomousBlimpDRL"
export PYTHONPATH="$PYTHONPATH:$REPO/blimp_env:$REPO/RL"
export RAY_DISABLE_MEMORY_MONITOR=1
SPEED=${GAZEBO_SPEED:-1}
WORLD="$HOME/catkin_ws/src/airship_simulation/blimp_description/worlds/basic.world"
sed -i "s#<real_time_update_rate>.*</real_time_update_rate>#<real_time_update_rate>$((150 * SPEED))</real_time_update_rate>#" "$WORLD"
EXTRA=()
if [ "${MIXER_PATCH:-0}" = 1 ]; then
    COPY=$(mktemp -d)/test_agent.py
    patch -s -o "$COPY" "$REPO/RL/rl/rllib_script/test_agent/test_agent.py" "$REPO/docker/mixer_param.patch" || exit 1
    EXTRA=(--test-agent "$COPY")
fi
# A start in which the fin controllers were not loaded (exit status 4, checked before the first scored
# step) is thrown away and the simulation is started again, at most three times.
for TRY in 1 2 3; do
    python3 "$REPO/docker/eval_blimp.py" --out "$OUT" "${EXTRA[@]}" "$@" 2>&1 | tee "$OUT/eval.log"
    STATUS=${PIPESTATUS[0]}
    [ "$STATUS" = 4 ] || break
    cp "$OUT/eval.log" "$OUT/eval_broken_start_$TRY.log"
    ray stop --force > /dev/null 2>&1
    for NAME in screen roslaunch rosmaster gzserver fw_simposix.elf librepilot_node; do pkill -9 -x "$NAME"; done
    pkill -9 -f "/opt/ros/noetic|catkin_ws/devel/lib|catkin_ws/src/airship_simulation"
    sleep 5
    rm -rf "$HOME/.ros/log"
    screen -wipe > /dev/null 2>&1
done
echo "exit status $STATUS" >> "$OUT/eval.log"
exit "$STATUS"
