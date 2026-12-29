#!/usr/bin/env python3
"""Run the authors' test_agent.py (robustness evaluation, Table 3) without any training.

The upstream script is executed unmodified with runpy. It builds the whole configuration
(noise, wind, buoyancy, way-points) and then calls PPOTrainer.train() in a loop, with learning
rate 0 and 0 SGD iterations. Here PPOTrainer is replaced by a thin wrapper which restores the
same checkpoint and only samples the environment, so no optimiser code is ever called. The
environment is the authors' class plus one CSV line per policy step.

Arms:
  drrl          test_agent.py with run_pid = False
  pid_released  test_agent.py with run_pid = True, exactly as released
  pid_only      the same, with the mixer weight beta really set to 0

The released script sets the weight with the key "beta", which the environment does not read; with
--test-agent a copy with docker/mixer_param.patch can be run instead (run_eval.sh, MIXER_PATCH=1)
"""
import argparse
import csv
import glob
import os
import runpy
import signal
import subprocess
import sys
import time

import numpy as np
import ray
import rospy
from blimp_env.envs import ResidualPlanarNavigateEnv
from ray.rllib.agents import ppo

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_AGENT = os.path.join(
    os.path.dirname(HERE), "RL", "rl", "rllib_script", "test_agent", "test_agent.py"
)
FIELDS = (
    ["wall", "sim", "step", "wp"]
    + ["x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "airspeed"]
    + ["gx", "gy", "gz", "r", "r_success", "r_track", "r_act", "r_bonus"]
    + ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3", "j0", "j1", "j2", "j3"]
    + ["c0", "c1", "c2", "c3", "wind_x", "wind_y", "wind_z", "new_episode"]
)


class LoggedEnv(ResidualPlanarNavigateEnv):
    """The authors' environment, writing every policy step to a CSV file."""

    def __init__(self, config=None):
        self.log_dir = config.pop("log_dir")
        super().__init__(config)
        name = "robot_%s.csv" % self.config["robot_id"]
        self.log_file = open(os.path.join(self.log_dir, name), "w", buffering=1, newline="")
        self.writer = csv.writer(self.log_file)
        self.writer.writerow(FIELDS)
        self.fresh = 1

    def reset(self):
        self.fresh = 1
        return super().reset()

    def one_step(self, action):
        wp_index = self.target_type.wp_index
        obs, reward, terminal, info = super().one_step(action)
        o = info["obs_info"]
        wind = self.wind_state.velocity
        row = [time.time(), rospy.get_time(), self.steps, wp_index]
        row += list(o["position"]) + list(o["velocity"]) + list(o["angle"])
        row += [float(o["airspeed"])] + list(o["goal_dict"]["position"])
        row += list(info["reward_info"]["rew_info"]) + list(action)
        row += list(info["base_act"]) + list(info["joint_act"])
        row += list(self.action_type.cur_act) + [wind.x, wind.y, wind.z, self.fresh]
        self.writer.writerow(["%.6g" % v if i > 1 else "%.3f" % v for i, v in enumerate(row)])
        self.fresh = 0
        return obs, reward, terminal, info


def remove_duplicate_firmware():
    """Kill firmware processes left over by the retries of spawn_blimp().

    If roslaunch fails while a simulation starts, blimp_script.py starts everything again. When the
    first firmware survives, the next one cannot bind its three UDP ports and spins, using CPU for
    nothing; this starves the simulation and the policy gets fewer state messages.
    """
    for pid in subprocess.run(["pgrep", "-x", "fw_simposix.elf"], stdout=subprocess.PIPE).stdout.split():
        folder = "/proc/%d/fd" % int(pid)
        links = [os.readlink(os.path.join(folder, fd)) for fd in os.listdir(folder)]
        sockets = sum(link.startswith("socket:") for link in links)
        print("[eval] firmware process", int(pid), "sockets", sockets, "" if sockets >= 3 else "-> killed")
        if sockets < 3:
            os.kill(int(pid), signal.SIGKILL)


def fins_are_dead():
    """True if the joint controllers were not loaded, so that the fins do not follow the commands.

    This also happens when spawn_blimp() starts everything again: the new controller_spawner cannot
    load the controllers. The motors work, but the blimp cannot steer, whatever the policy does.
    """
    broken = False
    for path in glob.glob(os.path.expanduser("~/.ros/log/*/*controller_spawner*.log")):
        with open(path, errors="replace") as handle:
            if "Failed to load" in handle.read():
                print("[eval] controllers not loaded:", os.path.basename(path))
                broken = True
    return broken


def make_trainer(args):
    """Return a stand-in for PPOTrainer which evaluates and never trains."""
    real_trainer = ppo.PPOTrainer

    class EvalOnly:
        def __init__(self, config, env):
            assert env is ResidualPlanarNavigateEnv
            config["num_workers"] = args.robots
            config["num_gpus"] = 0
            config["log_level"] = "WARN"
            config["env_config"]["log_dir"] = args.out
            if args.arm == "pid_only":
                config["env_config"]["mixer_param"] = (config["env_config"]["mixer_param"][0], 0.0)
            print("[eval] arm", args.arm, "beta in the script", config["env_config"].get("beta"),
                  "mixer (alpha, beta) in use", config["env_config"]["mixer_param"])
            self.fragment = config["rollout_fragment_length"]
            self.agent = real_trainer(config=config, env=LoggedEnv)

        def restore(self, path):
            self.agent.restore(path)
            print("[eval] restored", path)

        def train(self):
            """Sample for the requested time, then leave the authors' loop."""
            workers = self.agent.workers.remote_workers()
            ray.get([w.get_weights.remote() for w in workers])  # all simulations have started
            remove_duplicate_firmware()
            if fins_are_dead():
                print("[eval] BROKEN START", flush=True)
                sys.exit(4)
            n_fragments = int(np.ceil(args.sim_seconds * 10 / self.fragment))
            pending = {w.sample.remote(): (w, 1) for w in workers}
            limit = time.time() + args.wall_limit
            while pending and time.time() < limit:
                done, _ = ray.wait(list(pending), num_returns=1, timeout=30)
                for ref in done:
                    worker, count = pending.pop(ref)
                    batch = ray.get(ref)
                    print("[eval] fragment %d/%d steps %d mean reward %.4f" % (
                        count, n_fragments, batch.count, float(np.mean(batch["rewards"]))),
                        flush=True)
                    if count < n_fragments:
                        pending[worker.sample.remote()] = (worker, count + 1)
            print("[eval] finished" if not pending else "[eval] WALL LIMIT", flush=True)
            sys.exit(0 if not pending else 3)

    return EvalOnly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["drrl", "pid_released", "pid_only"], default="drrl")
    parser.add_argument("--wind", type=float, default=0.0, help="m/s: 0, 0.5 or 1")
    parser.add_argument("--buoyancy", type=float, default=1.0, help="0.93, 1.0 or 1.07")
    parser.add_argument("--traj", choices=["square", "coil"], default="square")
    parser.add_argument("--robots", type=int, default=1, help="simulations in parallel")
    parser.add_argument("--sim-seconds", type=float, default=600)
    parser.add_argument("--wall-limit", type=float, default=1800)
    parser.add_argument("--out", required=True)
    parser.add_argument("--test-agent", default=TEST_AGENT, help="script to run")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ppo.PPOTrainer = make_trainer(args)
    # The four positional arguments of test_agent.py, as given by run.sh
    sys.argv = [
        args.test_agent,
        "1" if args.arm == "drrl" else "0",
        str(args.wind / 0.5),
        str(round((args.buoyancy - 0.93) / 0.07)),
        "0" if args.traj == "square" else "1",
    ]
    runpy.run_path(args.test_agent, run_name="__main__")


if __name__ == "__main__":
    main()
