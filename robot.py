#!/usr/bin/env python3
"""Drive the simulated 3-joint arm (MuJoCo) to a target with the structural layer (ROBO7) and with the field's standard controller,
under the same sensor noise, and compare.   python robot.py reach X Y Z [--noise 0.01] [--seed 1]
Example: python robot.py reach 0.3 0.4 0.3 --noise 0.01"""
import os, sys
import numpy as np, mujoco
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(here, f"robo{n}") for n in (5, 6, 7)]
import robo5 as R5, robo7 as R7
a = sys.argv[1:]
if len(a) < 4 or a[0] != "reach": print(__doc__); sys.exit(2)
t = np.array([float(a[1]), float(a[2]), float(a[3])]); s = float(a[a.index("--noise") + 1]) if "--noise" in a else 0.0
seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
for name, make in (("RSOS layer (ROBO7)", R7.RSOS7), ("field controller", R7.FIELD7)):
    d, sim = mujoco.MjData(R5.M), mujoco.MjData(R5.M); r = R5.episode(make(), t, s, s, np.random.default_rng(seed), d, sim)
    err = np.linalg.norm(sim.site_xpos[0] - t)
    print(f"{name:20} {'reached' if r['ok'] else 'not reached'} in {r['steps']} steps ({r['steps'] * 0.02:.2f} s) · final error {err * 100:.1f} cm · "
          f"camera reads {r['reads']} · operations {r['flops']} · joint path {r['path']:.2f} rad · jitter {r['jitter']:.2f}")
