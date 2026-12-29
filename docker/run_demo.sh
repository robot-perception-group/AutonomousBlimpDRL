#!/bin/bash
# Short demo: the released policy flies the square of the paper for 240 s of simulated time.
# PASS = it reaches at least three way-points and stays within 30 m of the desired altitude.
OUT=$(mktemp -d)
HERE=$(cd "$(dirname "$0")" && pwd)
"$HERE/run_eval.sh" "$OUT" --arm "${ARM:-drrl}" --traj square --sim-seconds 240 --wall-limit 500 \
    | grep --line-buffered -E "^\[eval\]"
python3 "$HERE/check_demo.py" "$OUT/robot_0.csv"
