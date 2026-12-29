---
venue: IROS
year: 2022
repo: robot-perception-group__AutonomousBlimpDRL
url: https://github.com/robot-perception-group/AutonomousBlimpDRL
commit: a10a88b
paper: Deep Residual Reinforcement Learning based Autonomous Blimp Control
languages: Python, C++ (simulator and LibrePilot firmware in C)
ros: ROS 1 Noetic (Gazebo 11)
upstream_docker: none
replication_files: Dockerfile, docker/eval_blimp.py, docker/run_eval.sh, docker/run_demo.sh, docker/check_demo.py, docker/score_blimp.py, docker/mixer_param.patch
base_image: osrf/ros:noetic-desktop-full
gpu_required: "no"
data: bundled (trained policy checkpoint-1080 in the repository); the simulator is cloned from Ootang2019/airship_simulation
demo: the released residual policy flies the 80 m square of the paper for 240 s of simulated time (Gazebo and LibrePilot firmware in the loop) and prints PASS or FAIL
run_command: docker build -t blimp_drl:demo . && docker run --rm --cpus=3 --shm-size=2g blimp_drl:demo
result: partial
result_detail: "Released policy runs in the full simulator without training; 4 of the 8 cells of Table 3 (those run have buoyancy 1.0), DRRL and PID, 2 simulations of 20 min each: DRRL r_success within 35 % and r_track within 0.08 of the paper in 3 of 4 cells (not coil with wind 0.5), but DRRL beats PID in total reward in only 1 of the 3 cells tested for it; criterion fixed before the runs: FAIL, 10 of 15 sub-checks"
fixes: "simulator pinned to bb06d13 (the next version has a firmware geofence that ignores commands at 100 m); python2 and python-is-python3 added; new ROS apt key; old versions of ray, torch, gym, numpy; training loop replaced by sampling only; leftover firmware processes removed at start-up"
image_size: 7.36 GB
build_minutes: 10
work_minutes: 460
date: "2026-12-29"
---

## Summary

The repository trains and evaluates a PPO policy with an LSTM that adds its action to a PID controller of a blimp
(DRRL, "deep residual reinforcement learning"). The image builds the simulator, the LibrePilot firmware (software in the
loop) and the old Python stack, and runs the authors' `test_agent.py` with their released policy. Nothing was trained.

The policy flies the square trajectory at about the level of the paper. The claim that DRRL is better than the PID
controller was **not** confirmed in the released code: it held in total reward in one of three cells. The pass
criterion, fixed before the first scored run, gives **FAIL** (10 of 15 sub-checks), so the result is `partial`.

## Repository

Branch `v2.0`, commit `a10a88b` (21 March 2022). Experiments 1 and 2 of the README are trainings (not started).
Experiment 3 is the robustness evaluation (Table 3 of the paper): `RL/rl/rllib_script/test_agent/run.sh` starts
`test_agent.py` with 7 parallel simulations. The simulator is a second repository, `Ootang2019/airship_simulation`.

## Steps

1. `Dockerfile` on `osrf/ros:noetic-desktop-full` with the current ROS apt key: simulator, firmware `fw_simposix`, ray
   1.9.0, torch 1.10.1 (CPU), gym 0.18.0, numpy 1.19.5. The LibrePilot build needs `python2`; two simulator nodes
   start with `env python`, so without `python-is-python3` all poses stayed at zero.
2. The README configures the firmware in the ground-station GUI. This is not needed: the saved settings are shipped in the
   LibrePilot folder (Always Armed, flight mode position 1 = ROSControlled).
3. The blimp first ignored the commands and sank. The LibrePilot version at the current head of the simulator has a geofence (default
   30 m around the origin, 2 to 20 m high) that ignores ROS commands outside it, and the evaluation flies at 100 m.
   The simulator moved to that version on 21 March 2022; commit `bb06d13` (9 March 2022) is without it and is used here.
4. `docker/eval_blimp.py` runs `test_agent.py` unmodified, but replaces `PPOTrainer.train()` (called upstream with learning
   rate 0 and 0 SGD iterations) by pure sampling, and writes a CSV line per policy step.
5. **Batch 1** (Gazebo at "double speed", as `run.sh` says): one complete run, square without wind, DRRL. It failed (r -0.0046,
   r_success 0.0013). The state reached the policy only 1.9 times per simulated second, because the firmware drops
   messages when the CPUs are saturated. The batch was stopped and an amendment written: Gazebo speed 1 (the value in the
   released world file), 12000 instead of 18000 scored steps, and at least 5.5 state updates per second for a valid run.
   The score of batch 1 was known then. The pass thresholds were not changed.
6. **Batch 2**: ten runs. Two were invalid and were repeated once:
   - square, no wind, PID: 2.6 state updates per second. `spawn_blimp()` starts the blimp again when roslaunch dies, and
     the second and third firmware process could not bind their ports and used 40 % of a CPU each. Stopped after about
     4000 steps; `eval_blimp.py` now removes such processes.
   - coil, no wind, PID: in one of the two simulations the position was frozen during the whole run. This was found
     **after** scoring, and a rule for it was added then. See "Result" for the scores with and without this run.

## Result

Mean of two simulations, 12000 policy steps (20 min simulated) each, after 1200 steps of warm-up; buoyancy 1.0. "PID" is the
arm that `run.sh` calls `run_pid`, as released.

| Cell | Arm | r ours / paper | r_success ours / paper | r_track ours / paper | r_act ours / paper | r_bonus ours / paper |
| --- | --- | --- | --- | --- | --- | --- |
| square, wind 0 | DRRL | 0.0016 / 0.0017 | 0.0021 / 0.0027 | -0.149 / -0.214 | -0.460 / -0.431 | -0.012 / -0.011 |
| | PID | 0.0028 / -0.0055 | 0.0023 / 0.0030 | -0.142 / -0.407 | -0.434 / -0.418 | -0.012 / -0.011 |
| square, wind 1 | DRRL | 0.0007 / 0.0022 | 0.0020 / 0.0026 | -0.154 / -0.193 | -0.457 / -0.430 | -0.011 / -0.011 |
| | PID | -0.0008 / -0.0077 | 0.0020 / 0.0022 | -0.195 / -0.360 | -0.433 / -0.444 | -0.011 / -0.013 |
| coil, wind 0 | DRRL | 0.0083 / 0.0189 | 0.0065 / 0.0082 | -0.475 / -0.425 | -0.503 / -0.633 | -0.014 / -0.010 |
| | PID | 0.0046 / 0.0282 | 0.0063 / 0.0106 | -0.545 / -0.489 | -0.497 / -0.576 | -0.014 / -0.012 |
| coil, wind 0.5 | DRRL | -0.0114 / 0.0451 | 0.0031 / 0.0118 | -0.538 / -0.245 | -0.523 / -0.617 | -0.009 / -0.012 |
| | PID | -0.0032 / 0.0363 | 0.0052 / 0.0118 | -0.590 / -0.444 | -0.510 / -0.573 | -0.016 / -0.012 |

| Criterion | square w0 | square w1 | coil w0 | coil w0.5 |
| --- | --- | --- | --- | --- |
| C1: r of DRRL > PID | FAIL | pass | not a criterion | FAIL |
| C2: r_track of DRRL > PID | FAIL | pass | pass | pass |
| C3: DRRL r_success within 35 % of the paper | pass | pass | pass | FAIL |
| C3: DRRL r_track within 0.08 of the paper | pass | pass | pass | FAIL |

- With two simulations per arm the differences between DRRL and PID are of the size of the differences between two
  simulations of the same arm (square, wind 0: DRRL 0.0025 and 0.0006, PID 0.0015 and 0.0042). The runs can not decide
  which is better on the square; they only do not show the advantage of the paper.
- With the first, partly frozen run of "coil, wind 0, PID" (r -0.0057, r_track -0.404) C2 fails in that cell and the total is
  9 of 15. The verdict is FAIL in both cases.
- In the coil the blimp flew far below the way-points in both arms (mean 57 to 103 m; way-points are triggered by the planar
  distance only) with the elevator near its limit. In one DRRL simulation with wind 0.5 it circled for 20 minutes without
  reaching the first way-point, which explains much of that cell. (Later finding: this simulation had a broken start, its fins did not move; see
  "Test of this branch".)
- The policy itself was loaded correctly (weights checked). Its training log in the repository ends at a mean reward of 0.93 per
  episode of 800 steps, 0.0012 per step; ours is 0.0016 for the square without wind.
- Real-time factor of batch 2: 0.97 to 0.99, 5.8 to 6.4 state updates per simulated second. Batch 1: 1.64 to 1.66.

**The PID arm of the released script is not a pure PID.** `test_agent.py` sets `beta: 0` for `run_pid`, but the environment
reads the weight from `mixer_param` since commit `f5028c1` (10 February 2022), so `beta` has no effect: the policy stays
active with weight 0.7 and only the thrust-vectoring servo is disabled. For the same reason the DRRL arm uses 0.7, not the 0.5
written in the script. Before that commit the key was valid. Whether Table 3 was made with the
old or the new behaviour is a question for the authors. As an extra arm (no pass condition), the weight was really set to 0:

| Cell | Arm | r | r_success | r_track | r_act |
| --- | --- | --- | --- | --- | --- |
| square, wind 0 | pure PID (weight 0) | 0.0030 | 0.0020 | -0.103 | -0.475 |
| coil, wind 0.5 | pure PID (weight 0) | 0.0150 | 0.0048 | -0.140 | -0.511 |

In these two cells the pure PID was the best of the three arms, and it kept the altitude in the coil (mean error 5 m).

Output of the default demo:

```
[eval] arm drrl mixer (0.5, 0.7)
[eval] firmware process 1611 sockets 3
[eval] fragment 6/6 steps 400 mean reward 0.0071
[eval] finished
[demo] 2400 policy steps, real-time factor 1.00
[demo] way-points reached 6, largest altitude error 7.4 m, mean reward 0.0067
[demo] RESULT: PASS
```

The PASS of the demo only means that the released policy flies; it is not the criterion above.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/robot-perception-group__AutonomousBlimpDRL.git
cd robot-perception-group__AutonomousBlimpDRL
docker build -t blimp_drl:demo .
docker run --rm --cpus=3 --shm-size=2g blimp_drl:demo      # about 6 minutes

# one cell of Table 3, two simulations, about 25 minutes; <out> must be writable by user id 1000
docker run --rm --cpus=3 --shm-size=2g -v <out>:/out blimp_drl:demo \
  /home/blimp/catkin_ws/src/AutonomousBlimpDRL/docker/run_eval.sh /out/square_w0_drrl \
  --arm drrl --traj square --wind 0 --robots 2 --sim-seconds 1320 --wall-limit 1750
# arms: drrl, pid_released (folder ..._pidrel), pid_only (..._pidonly); cells square_w0, square_w1, coil_w0, coil_w05
python3 docker/score_blimp.py <out>
```

On a machine with many cores add `--cpuset-cpus` with three cores (Gazebo starts one worker per core it sees).

## Limitations / notes

- Not run: square with wind 0.5, coil with wind 1, both buoyancy cells (0.93, 1.07), and the whole "Baseline" column (no script
  for it in the repository). No training.
- 2 simulations per cell instead of 7, and 20 minutes instead of 30. Gazebo at speed 1 instead of 2.
- The simulator (`bb06d13`) is built in Release mode. `score_blimp.py` and the last validity rule were completed after the runs.
- Possible reasons for the lower coil results that were not separated: the state feedback (about 6 per second, with gaps up to 7 s),
  the simulator version, the few simulations.
- Data loss: the CSV files of the invalid run "coil, wind 0, PID" were overwritten by its repeat (a failed move was
  not noticed). Its scores and console log are kept. The CSV files of all valid runs are kept.
- The computer was shared with other jobs (load 4 to 26 on 16 threads); the containers were pinned to three cores.
- `docker/mixer_param.patch` was added later, for this branch; see "Test of this branch".

## Reviewer note (2026-12-29)

- Recomputed from the CSV files of all 20 counted simulations with a separate script: every score, way-point count and real-time
  factor above agrees, and the paper values agree with its Table 3.
- Altitude, mean over the scored steps, against way-points at about 113 m: in the coil the DRRL arm flew at 20 to 47 m and the
  released PID arm at 11 to 33 m; with the policy weight really 0 it flew at 118 m.
- Checked in the source: commit `f5028c1` (10 February 2022) replaced `beta` by `mixer_param` in the environment, `test_agent.py`
  still sets only `beta`, and the released checkpoint is of 21 February 2022, after that change.
- The protocol was changed once after a failed run (slower simulation, shorter runs, a minimum state rate) and one validity rule was
  added after scoring. The thresholds did not change and the verdict is FAIL with either version. The result stays **partial**.

## Test of this branch

2026-12-29, image built from a fresh clone of this branch (first build without cache: 6 minutes with 2 compile jobs, base image already
present; 7.4 GB), CPU only, 3 cores, 24 GB memory limit. The computer was shared with other jobs. The scored table above and its verdict (FAIL, 10 of 15)
are not changed by these runs.

Changes against the replicated files: `check_demo.py` prints each criterion (same limits); `JOBS` build argument; `MIXER_PATCH=1` in
`run_eval.sh` runs a temporary copy of `test_agent.py` with `docker/mixer_param.patch`; `score_blimp.py --patched`; detection and
restart of broken starts (below).

**Default demo**, final image: PASS (5 way-points, at least 3 needed; largest altitude error 14.9 m, less than 30 m needed; mean reward 0.0031;
real-time factor 1.00). Two earlier runs of the default demo also passed (5 and 6 way-points; 19.0 and 13.6 m).

**Broken starts: a correction to the result above.** One demo with the pure PID ended with FAIL: no way-point, 171 m too high. The reason was the start of
the simulation, not the controller. When `spawn_blimp()` of `blimp_script.py` starts the blimp a second time, the new
`controller_spawner` reports "Failed to load" and the fins do not follow the commands; the motors still work. It happened in 1 of 12 short test starts, the only
one with a second launch, and stopping the first roslaunch on purpose gave the same fault.
- In such a flight the tail command does not turn the blimp: the correlation between tail command and yaw change is -0.16 to -0.17. In all other long simulations
  it is -0.38 to -0.59. Three of the first 38 long simulations are of this kind: **one of the scored runs** (coil, wind 0.5, DRRL, the simulation that never reached a
  way-point), and two of the runs below.
- `run_eval.sh` now finds this in the log of the spawner before the first scored step, and starts the simulation again (at most three times). Tested with the
  provoked fault: found, started again, demo PASS. It was also found once without provoking it.
- `score_blimp.py` has a new validity rule (correlation below -0.3; `--max-steering 1` switches it off). **This rule was added after all scores
  were known.** The limits of C1 to C3 did not change. The two affected cells were repeated once.
- With the repeated cell in place of the one with the broken simulation, the released script has 11 of 15 checks (C1 for coil, wind 0.5, passes: DRRL 0.0103, PID -0.0032).
  C3 still fails there, so the verdict is **FAIL** with and without the rule.

**Which weight is used.** The paper mixes the PID and the policy with the weight beta (Eq. 8 to 10), and its Table 2 gives (alpha, beta) = (0.5, 0.5) for the blimp
task. The released `test_agent.py` writes 0.5 for DRRL and 0 for `run_pid`, but under the key `beta`, which the environment does not read. The environment uses
`mixer_param` from the checkpoint (`params.json`: hybrid, (0.5, 0.7)). So both arms really run with 0.7. The logged actions confirm it: in the simulations tested of both arms
all 13200 steps follow the hybrid mixer exactly with 0.7 (largest difference 0), and not with 0 or 0.5 (largest differences 1.05 and 0.30). With the patch the
weights are 0.5 and 0, also confirmed. `test_agent/test_agent.py` was added on 25 February 2022, two weeks after the change of the key; in the five versions checked from
10 February on, the environment reads only `mixer_param`. Which weights were used for Table 3 can not be decided from the repository.

**Repeats and patched script** (2 simulations of 20 minutes per row):

| Cell | Arm | weight | r | r_success | r_track | mean altitude of the 2 simulations (way-points) |
| --- | --- | --- | --- | --- | --- | --- |
| square, wind 0 | DRRL, released (repeat) | 0.7 | 0.0027 | 0.0023 | -0.148 | 112, 112 m (100) |
| | DRRL, patched | 0.5 | 0.0041 | 0.0023 | -0.116 | 108, 108 m |
| | PID, patched | 0 | 0.0038 | 0.0022 | -0.101 | 98, 100 m |
| square, wind 1 | DRRL, patched | 0.5 | 0.0006 | 0.0020 | -0.151 | 114, 113 m (100) |
| | PID, patched | 0 | 0.0024 | 0.0018 | -0.096 | 100, 100 m |
| coil, wind 0 | DRRL, patched, one broken start | 0.5 | -0.0005 | 0.0035 | -0.339 | 99, 49 m (100 to 128) |
| | DRRL, patched (repeat) | 0.5 | 0.0252 | 0.0069 | -0.147 | 105, 107 m |
| | PID, patched | 0 | 0.0216 | 0.0060 | -0.135 | 117, 118 m |
| coil, wind 0.5 | DRRL, released, one broken start | 0.7 | -0.0179 | 0.0032 | -0.702 | 26, 351 m (100 to 128) |
| | DRRL, released (repeat) | 0.7 | 0.0103 | 0.0057 | -0.351 | 56, 74 m |
| | DRRL, patched | 0.5 | 0.0164 | 0.0052 | -0.160 | 98, 108 m |

- The repeat of the square agrees with the scored table.
- A first attempt of the last released repeat was cut by a shutdown of the computer before any policy step was recorded. It is not scored.
- C1 to C3 with the same limits, for the patched script (with the logged "pure PID" run for coil, wind 0.5): **FAIL, 6 of 15** (5 of 15 with the broken
  simulation). C1 passes in 2 of 3 cells, C2 in none, C3 in 4 of 8 checks. Four of these cells were added after the first patched result was seen.
  The checks fail partly because the tracking is better than in the paper. So the patch does not bring the results closer to Table 3.
- The paper reports that PID "continues to sink" on the coil: here this is true for `run_pid` as released, not with the weight 0.
- Real-time factor 0.97 to 1.00, 6.1 to 6.5 state updates per simulated second.
- Wind: `_sample_wind_state()` draws each horizontal component between -wind_speed and +wind_speed, about 20 to 27 times during a run. In
  the runs of "coil, wind 0.5" the horizontal wind speed was therefore between 0.01 and 0.69 m/s, not constant.
