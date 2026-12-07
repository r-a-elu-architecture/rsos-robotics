#!/usr/bin/env python3
"""ROBO2: the noise as information. Same task, seeds, noise levels and learned network as ROBO1 (robo1.py imported, unchanged).
RSOS2 (stateful, one per episode) maps the noise as it goes:
  TARGET   the target does not move: its estimate is the running mean of every reading so far (each reading is a new sample).
  SELF     the robot's own position: the mean of the first reading plus the exact sum of its own commanded moves (dead reckoning),
           refined by the running mean of (reading - commanded path).
  NOISE MAP the spread of the target readings (running variance) estimates sigma; the uncertainty of the estimate is sigma / sqrt(n).
  ZONES    per axis -1 / 0 / +1 with HYSTERESIS: a zone changes only when the estimate crosses the boundary by more than
           2 x the current uncertainty; otherwise the last zone holds (noise at the edge is not read).
LEARNED  ROBO1's network on raw readings (as in ROBO1).    LEARNED+AVG  the same network on the same running-mean estimates (the
           field's own filtering, given for fairness: what does the structure add beyond averaging?).
STABILITY per step: the action of a layer fed the noisy readings equals the action of a second copy of that layer fed the true state."""
import hashlib, json, math, random, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robo1"))
import robo1 as B
R, DIRS = B.R, B.DIRS

class Est:
    def __init__(s): s.n = 0; s.tx = s.ty = 0.0; s.vx = s.vy = 0.0; s.ox = s.oy = 0.0; s.px = s.py = 0.0
    def update(s, rx, ry, tx, ty):
        s.n += 1; n = s.n
        dx, dy = tx - s.tx, ty - s.ty; s.tx += dx / n; s.ty += dy / n; s.vx += dx * (tx - s.tx); s.vy += dy * (ty - s.ty)
        s.ox += ((rx - s.px) - s.ox) / n; s.oy += ((ry - s.py) - s.oy) / n          # offset of readings from the commanded path
        return s.px + s.ox, s.py + s.oy, s.tx, s.ty
    def unc(s):
        if s.n < 2: return 0.0
        sig = math.sqrt(max(s.vx, s.vy) / (s.n - 1)); return sig / math.sqrt(s.n)
    def moved(s, a):
        if a is not None: dx, dy = DIRS[a]; m = math.hypot(dx, dy); s.px += dx / m; s.py += dy / m

class RSOS2:
    def __init__(s): s.e = Est(); s.z = [None, None]
    def act(s, rx, ry, tx, ty):
        ex, ey, etx, ety = s.e.update(rx, ry, tx, ty); u = 2 * s.e.unc(); B.OPS[0] += 24
        for i, d in enumerate((etx - ex, ety - ey)):
            raw = 1 if d >= R else (-1 if d <= -R else 0)
            if s.z[i] is None or raw == s.z[i]: s.z[i] = raw
            elif (raw == 1 and d >= R + u) or (raw == -1 and d <= -R - u) or (raw == 0 and abs(d) < R - u): s.z[i] = raw
            B.OPS[0] += 6
        if s.z == [0, 0]: a = None
        else: a = next(i for i, (p, q) in enumerate(DIRS) if (p, q) == tuple(s.z))
        s.e.moved(a); return a

class Learned:
    def __init__(s, net, avg): s.net, s.avg, s.e = net, avg, Est()
    def act(s, rx, ry, tx, ty):
        if s.avg: rx, ry, tx, ty = s.e.update(rx, ry, tx, ty); B.OPS[0] += 24
        a = s.net.act(rx, ry, tx, ty)
        if s.avg: s.e.moved(a)
        return a

def run(make, sigma, seed):
    g = random.Random(f"ep{seed}"); ng = random.Random(f"noise{seed}:{sigma}"); stable = steps = ok = ops = 0; trace = []
    for _ in range(B.N):
        rx, ry, tx, ty = (g.uniform(0, B.FIELD) for _ in range(4)); noisy, clean = make(), make()
        for t in range(B.T):
            if abs(tx - rx) < R and abs(ty - ry) < R: ok += 1; break
            o = [v + ng.gauss(0, sigma) if sigma else v for v in (rx, ry, tx, ty)]
            B.OPS[0] = 0; a = noisy.act(*o); ops += B.OPS[0]; ta = clean.act(rx, ry, tx, ty)
            stable += a == ta; steps += 1; trace.append(-1 if a is None else a)
            if a is not None: dx, dy = DIRS[a]; m = math.hypot(dx, dy); rx += dx / m; ry += dy / m
    return {"stability_permille": 1000 * stable // max(1, steps), "success": ok, "steps": steps, "ops_per_decision": ops // max(1, steps),
            "trace_sha256": hashlib.sha256(json.dumps(trace).encode()).hexdigest()}

def main():
    g = random.Random("train"); data = []
    while len(data) < 2000:
        dx, dy = g.uniform(-B.FIELD, B.FIELD), g.uniform(-B.FIELD, B.FIELD); y = B.expert(dx, dy)
        if y is not None: n = math.hypot(dx, dy); data.append(([dx / n, dy / n], y))
    net = B.MLP(1); net.train(data, 200, 0.05, 2)
    out = {"rows": []}
    for sigma in (0, 0.5, 1, 2):
        out["rows"].append({"sigma": str(sigma), "rsos2": run(RSOS2, sigma, 7), "learned": run(lambda: Learned(net, False), sigma, 7),
                            "learned_avg": run(lambda: Learned(net, True), sigma, 7)})
    name = sys.argv[1] if len(sys.argv) > 1 else "local"
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"RESULT_{name}.json"), "w"), indent=1)
    for r in out["rows"]: print(r["sigma"], {k: (v["stability_permille"], v["success"], v["ops_per_decision"]) for k, v in r.items() if k != "sigma"})

if __name__ == "__main__": main()
