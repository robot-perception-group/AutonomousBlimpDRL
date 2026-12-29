#!/usr/bin/env python3
"""Average the rewards of eval_blimp.py runs and compare them with Table 3 of the paper.

Usage: score_blimp.py <folder with one sub-folder per run> [--warmup 1200] [--steps 12000]
Run folders are called <trajectory>_w<wind>_<arm>, for example square_w0_drrl.
A simulation counts only if it has enough steps and the state reached the policy at least 5.5 times per simulated second
(the firmware drops state messages when the CPUs are saturated), only if the position moves with the velocity,
and only if the tail command turns the blimp (otherwise the fin controllers were not loaded at the start).
"""
import argparse
import csv
import glob
import os

import numpy as np

TERMS = ["r", "r_success", "r_track", "r_act", "r_bonus"]
# Table 3 of arXiv 2203.05360, buoyancy 1.0
PAPER = {
    ("square_w0", "drrl"): (0.0017, 0.0027, -0.2143, -0.4308, -0.0107),
    ("square_w0", "pid"): (-0.0055, 0.0030, -0.4073, -0.4177, -0.0112),
    ("square_w1", "drrl"): (0.0022, 0.0026, -0.1927, -0.4304, -0.0111),
    ("square_w1", "pid"): (-0.0077, 0.0022, -0.3601, -0.4437, -0.0133),
    ("coil_w0", "drrl"): (0.0189, 0.0082, -0.4253, -0.6330, -0.0100),
    ("coil_w0", "pid"): (0.0282, 0.0106, -0.4890, -0.5758, -0.0118),
    ("coil_w05", "drrl"): (0.0451, 0.0118, -0.2448, -0.6172, -0.0118),
    ("coil_w05", "pid"): (0.0363, 0.0118, -0.4435, -0.5733, -0.0124),
}
CELLS = ["square_w0", "coil_w05", "square_w1", "coil_w0"]
# drrl05: --arm drrl with MIXER_PATCH=1 (weight 0.5 as written in test_agent.py), see --patched
ARMS = ["drrl", "pidrel", "pidonly", "drrl05"]


def load(path):
    with open(path) as handle:
        rows = [row for row in csv.reader(handle)]
    data = np.array([row for row in rows[1:] if len(row) == len(rows[0])], dtype=float).reshape(-1, len(rows[0]))
    return {name: data[:, i] for i, name in enumerate(rows[0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--warmup", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--min-rate", type=float, default=5.5)
    parser.add_argument("--max-steering", type=float, default=-0.3, help="1 switches this rule off")
    parser.add_argument("--patched", action="store_true",
                        help="compare the arms with the intended weights: drrl05 (0.5) and pidonly (0)")
    args = parser.parse_args()
    drrl_arm, pid_arm = ("drrl05", "pidonly") if args.patched else ("drrl", "pidrel")

    cells = {}
    for cell in CELLS:
        for arm in ARMS:
            runs = []
            for path in sorted(glob.glob(os.path.join(args.folder, cell + "_" + arm, "robot_*.csv"))):
                d = load(path)
                if len(d["r"]) < args.warmup + args.steps:
                    print("INVALID", path, len(d["r"]), "steps")
                    continue
                state = np.stack([d[k] for k in ("x", "y", "z", "vx", "vy", "vz")])
                rate = np.count_nonzero(np.any(np.diff(state) != 0, axis=0)) / np.ptp(d["sim"])
                if rate < args.min_rate:
                    print("INVALID", path, "only %.2f state updates per second" % rate)
                    continue
                path_speed = np.hypot(np.diff(d["x"]), np.diff(d["y"])).sum() / np.ptp(d["sim"])
                if path_speed < 0.5 * np.hypot(d["vx"], d["vy"]).mean():
                    print("INVALID", path, "the position does not follow the velocity (frozen state)")
                    continue
                yaw = np.unwrap(d["yaw"])
                steering = np.corrcoef(d["c0"][:-10], yaw[10:] - yaw[:-10])[0, 1]
                if steering > args.max_steering:
                    print("INVALID", path, "the tail command does not turn the blimp (correlation %.2f)" % steering)
                    continue
                part = slice(args.warmup, args.warmup + args.steps)
                rtf = np.ptp(d["sim"][part]) / np.ptp(d["wall"][part])
                mean = [d[t][part].mean() for t in TERMS]
                runs.append(mean)
                print("%-10s %-8s %s RTF %.2f state %.1f Hz dt %.3f s way-points %3d z error %6.1f m  " % (
                    cell, arm, os.path.basename(path)[:-4], rtf, rate,
                    np.ptp(d["sim"][part]) / (args.steps - 1),
                    np.count_nonzero(np.diff(d["wp"][part])),
                    np.mean(d["z"][part] - d["gz"][part])) + " ".join("%8.4f" % m for m in mean))
            if runs:
                cells[cell, arm] = np.mean(runs, axis=0)
                paper = PAPER[cell, "drrl" if arm.startswith("drrl") else "pid"]
                print("%-10s %-8s MEAN %62s" % (cell, arm, "") + " ".join("%8.4f" % m for m in cells[cell, arm]))
                print("%-10s %-8s PAPER %61s" % (cell, arm, "") + " ".join("%8.4f" % m for m in paper))

    checks = []
    for cell in CELLS:
        if (cell, drrl_arm) not in cells or (cell, pid_arm) not in cells:
            checks.append(False)
            print("missing runs for", cell)
            continue
        ours, pid, paper = cells[cell, drrl_arm], cells[cell, pid_arm], PAPER[cell, "drrl"]
        tests = [("C2 r_track DRRL > PID", ours[2] > pid[2])]
        if cell != "coil_w0":
            tests.append(("C1 r DRRL > PID", ours[0] > pid[0]))
        tests.append(("C3 r_success within 35 %", abs(ours[1] / paper[1] - 1) <= 0.35))
        tests.append(("C3 r_track within 0.08", abs(ours[2] - paper[2]) <= 0.08))
        for name, passed in tests:
            print("%-10s %-26s %s" % (cell, name, "pass" if passed else "FAIL"))
            checks.append(bool(passed))
    print("[score] RESULT:", "PASS" if all(checks) else "FAIL", "(%d of %d checks)" % (sum(checks), len(checks)))


if __name__ == "__main__":
    main()
