#!/usr/bin/env python3
"""Rerun one test and compare it with the published result.   python replay.py robo1 ... robo7
Byte-identical on the machine the results were made on (Linux, Python 3.13, NumPy, MuJoCo 4.1.0). On other systems or versions,
floating-point differences in math libraries can change individual episodes; the comparison then reports which rows differ."""
import json, os, subprocess, sys
t = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, os.path.join(here, t, f"{t}.py"), "replay"], cwd=here, check=True, stdout=subprocess.DEVNULL)
drop = lambda d: {k: v for k, v in d.items() if "seconds" not in k}          # wall-clock timings are not results
a = drop(json.load(open(os.path.join(here, t, "RESULT_replay.json")))); b = drop(json.load(open(os.path.join(here, "record", t, "RESULT_published.json"))))
if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True): print(f"{t}: MATCH (identical with record/{t}/RESULT_published.json; wall-clock timings excluded)"); sys.exit(0)
ra, rb = a.get("rows", []), b.get("rows", [])
diff = [i for i, (x, y) in enumerate(zip(ra, rb)) if json.dumps(x, sort_keys=True) != json.dumps(y, sort_keys=True)]
print(f"{t}: DIFFERENT in rows {diff} (of {len(rb)}); see {t}/RESULT_replay.json"); sys.exit(1)
