#!/usr/bin/env python3
"""Check one CSV of eval_blimp.py and print the result line of the demo."""
import csv
import os
import sys

import numpy as np

rows = []
if os.path.exists(sys.argv[1]):
    with open(sys.argv[1]) as handle:
        rows = list(csv.DictReader(handle))
if len(rows) < 2:
    print("[demo] no policy steps were recorded")
    print("[demo] RESULT: FAIL")
    sys.exit(1)
column = {k: np.array([float(r[k]) for r in rows]) for k in ("sim", "wall", "wp", "z", "gz", "r")}
reached = int(np.count_nonzero(np.diff(column["wp"])))
z_error = float(np.abs(column["z"] - column["gz"]).max())
speed = np.ptp(column["sim"]) / np.ptp(column["wall"])
checks = [
    ("way-points reached %d, at least 3" % reached, reached >= 3),
    ("largest altitude error %.1f m, less than 30 m" % z_error, z_error < 30),
]
ok = all(passed for _, passed in checks)
print("[demo] %d policy steps, real-time factor %.2f" % (len(rows), speed))
print("[demo] mean reward %.4f" % column["r"].mean())
for text, passed in checks:
    print("[demo] criterion: %s: %s" % (text, "pass" if passed else "FAIL"))
print("[demo] RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
