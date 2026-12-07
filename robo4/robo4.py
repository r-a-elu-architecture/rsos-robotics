#!/usr/bin/env python3
"""ROBO4: the noise map decides where to look. ROBO3 unchanged except the RSOS layer (robo3 imported for everything else).
RSOS4:
  FAR    (estimate farther than R + 3 from the target on some axis): plan blind toward the near region and read the sensors only on the
         first 3 steps and every 3rd step after; replan when the target OR the robot's own estimate has moved by more than 2 x the
         uncertainty since the plan; zones hold until a clear crossing (as ROBO3).
  NEAR   read every step and decide closed-loop on the estimates: per axis move toward the target unless the estimate is inside the
         radius by a confident margin (|d| < R - 2 x uncertainty); stop only when both axes are confidently inside.
  SHARED robot B starts from robot A's noise map, as in ROBO3."""
import json, math, os, sys
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(D, "robo1"), os.path.join(D, "robo2"), os.path.join(D, "robo3")]
import robo1 as B, robo2 as T2, robo3 as T3
R, DIRS = B.R, B.DIRS

class RSOS4:
    def __init__(s, prior=None): s.e = T3.Est(prior); s.z = [None, None]; s.plan = []; s.t = 0; s.ref = None; s.near = True; s.last = None
    def dir_of(s, z): return None if z == [0, 0] else next(i for i, (p, q) in enumerate(DIRS) if (p, q) == tuple(z))
    def act(s, rx, ry, tx, ty):
        read = s.near or s.t < 3 or s.t % 3 == 0 or not s.plan
        if read:
            T3.READS[0] += 1; ex, ey, etx, ety = s.e.update(rx, ry, tx, ty); B.OPS[0] += 24; u = 2 * s.e.unc(); s.last = (ex, ey, etx, ety, u)
            dx, dy = etx - ex, ety - ey; s.near = abs(dx) < R + 3 and abs(dy) < R + 3
            if s.near:
                s.plan = []; z = [0 if abs(d) < R - u else (1 if d > 0 else -1) for d in (dx, dy)]; B.OPS[0] += 8
                a = s.dir_of(z); s.e.moved(a); s.t += 1; return a
            moved = s.ref is None or any(abs(p - q) > u for p, q in zip(s.ref, (ex, ey, etx, ety)))
            if moved or not s.plan:
                s.ref = (ex, ey, etx, ety); s.plan = []; x, y, z = ex, ey, list(s.z)
                for _ in range(80):
                    if abs(etx - x) < R + 3 and abs(ety - y) < R + 3: break
                    z = [T3.zones_of(etx - x, z[0], u), T3.zones_of(ety - y, z[1], u)]; B.OPS[0] += 10
                    a = s.dir_of(z)
                    if a is None: break
                    s.plan.append(a); ddx, ddy = DIRS[a]; m = math.hypot(ddx, ddy); x += ddx / m; y += ddy / m
                s.z = z
        a = s.plan.pop(0) if s.plan else None
        s.e.moved(a); s.t += 1; return a

def main():
    import random
    g = random.Random("train"); data = []
    while len(data) < 2000:
        dx, dy = g.uniform(-B.FIELD, B.FIELD), g.uniform(-B.FIELD, B.FIELD); y = B.expert(dx, dy)
        if y is not None: n = math.hypot(dx, dy); data.append(([dx / n, dy / n], y))
    net = B.MLP(1); net.train(data, 200, 0.05, 2)
    A, Bh = (lambda k: k < B.N // 2), (lambda k: k >= B.N // 2); out = {"rows": []}
    for sigma in (0, 0.5, 1, 2):
        ra = T3.run(lambda: RSOS4(), sigma, 7, A); prior = ra["noise_map"] if sigma else None
        row = {"sigma": str(sigma), "rsos4_A": ra, "rsos4_B_shared": T3.run(lambda: RSOS4(prior), sigma, 7, Bh),
               "rsos2_B": T3.run(T2.RSOS2, sigma, 7, Bh), "learned_B": T3.run(lambda: T2.Learned(net, False), sigma, 7, Bh),
               "learned_avg_B": T3.run(lambda: T2.Learned(net, True), sigma, 7, Bh)}
        for k in row:
            if k != "sigma" and row[k]["noise_map"] is not None: row[k]["noise_map"] = round(row[k]["noise_map"], 6)
        out["rows"].append(row)
        print(sigma, {k: (v["stability_permille"], v["success"], v["ops_per_step"], v["reads_per_step_permille"]) for k, v in row.items() if k != "sigma"}, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"RESULT_{sys.argv[1] if len(sys.argv) > 1 else 'local'}.json"), "w"), indent=1)

if __name__ == "__main__": main()
