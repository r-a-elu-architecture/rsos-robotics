#!/usr/bin/env python3
"""ROBO3: close ROBO2's trade, add blind planning and skill sharing. Same task, seeds, noise and learned network (robo1 imported).
RSOS3 = ROBO2's estimates (robo2 imported, unchanged) plus three structural parts:
  ARRIVAL  asymmetric hold: a zone ENTERS the arrival zone 0 as soon as the estimate is inside the radius (stop early), and LEAVES
           a zone only when the estimate crosses by more than 2 x the uncertainty (noise at the edge is not read).
  BLIND    from the estimates it plans the whole path once (its own moves are exact), then executes without re-reading; it reads the
           sensors on the first 3 steps (to map the noise) and then every 3rd step, and replans only if the new estimate has moved by
           more than 2 x the uncertainty. Reads and plans are counted.
  SHARED   robot B starts with robot A's sealed noise map: the noise level A measured at that sigma (one number), so B's uncertainty is
           right from its first reading. A = first 200 episodes (map from its own readings), B = last 200 (starts from A's map).
Arms: RSOS3-A, RSOS3-B, ROBO2's RSOS2, the learned policy (raw) and the learned policy with the same averaging (the field's filtering).
STABILITY per step as in ROBO2 (a noisy-fed copy vs a true-fed copy of the same layer)."""
import hashlib, json, math, random, sys, os
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(D, "robo1"), os.path.join(D, "robo2")]
import robo1 as B, robo2 as T2
R, DIRS = B.R, B.DIRS
READS = [0]

class Est(T2.Est):
    def __init__(s, prior=None): super().__init__(); s.prior = prior
    def unc(s):
        if s.prior is not None: return s.prior / math.sqrt(max(1, s.n))
        return super().unc()

def zones_of(d, prev, u):
    raw = 1 if d >= R else (-1 if d <= -R else 0)
    if prev is None or raw == prev or raw == 0: return raw              # enter the arrival zone at once
    return raw if abs(d) >= R + u else prev                             # leave a zone only on a clear crossing

class RSOS3:
    def __init__(s, prior=None): s.e = Est(prior); s.z = [None, None]; s.plan = []; s.t = 0; s.tgt = None
    def replan(s, x, y, tx, ty):
        s.plan = []; z = list(s.z)
        for _ in range(80):
            u = 2 * s.e.unc(); z = [zones_of(tx - x, z[0], u), zones_of(ty - y, z[1], u)]
            if z == [0, 0]: break
            a = next(i for i, (p, q) in enumerate(DIRS) if (p, q) == tuple(z)); s.plan.append(a)
            dx, dy = DIRS[a]; m = math.hypot(dx, dy); x += dx / m; y += dy / m; B.OPS[0] += 10
        s.z = z if not s.plan else [None, None]
    def act(s, rx, ry, tx, ty):
        if s.t < 3 or s.t % 3 == 0:
            READS[0] += 1; ex, ey, etx, ety = s.e.update(rx, ry, tx, ty); B.OPS[0] += 24; u = 2 * s.e.unc()
            if s.tgt is None or not s.plan or abs(etx - s.tgt[0]) > u or abs(ety - s.tgt[1]) > u:
                s.tgt = (etx, ety); s.replan(ex, ey, etx, ety)
        s.t += 1
        a = s.plan.pop(0) if s.plan else None
        s.e.moved(a); return a

def run(make, sigma, seed, part):
    g = random.Random(f"ep{seed}"); ng = random.Random(f"noise{seed}:{sigma}"); stable = steps = ok = ops = reads = 0; trace = []; sig = []
    for k in range(B.N):
        rx, ry, tx, ty = (g.uniform(0, B.FIELD) for _ in range(4))
        if not part(k): [ng.gauss(0, 1) for _ in range(0)]; continue
        noisy, clean = make(), make()
        for t in range(B.T):
            if abs(tx - rx) < R and abs(ty - ry) < R: ok += 1; break
            o = [v + ng.gauss(0, sigma) if sigma else v for v in (rx, ry, tx, ty)]
            B.OPS[0] = 0; READS[0] = 0; a = noisy.act(*o); ops += B.OPS[0]; reads += READS[0] if hasattr(noisy, "plan") else 1
            ta = clean.act(rx, ry, tx, ty); stable += a == ta; steps += 1; trace.append(-1 if a is None else a)
            if a is not None: dx, dy = DIRS[a]; m = math.hypot(dx, dy); rx += dx / m; ry += dy / m
        if hasattr(noisy, "e") and noisy.e.n > 1: sig.append(math.sqrt(max(noisy.e.vx, noisy.e.vy) / (noisy.e.n - 1)))
    n = sum(1 for k in range(B.N) if part(k))
    return {"episodes": n, "stability_permille": 1000 * stable // max(1, steps), "success": ok, "steps": steps,
            "ops_per_step": ops // max(1, steps), "reads_per_step_permille": 1000 * reads // max(1, steps),
            "noise_map": sorted(sig)[len(sig) // 2] if sig else None, "trace_sha256": hashlib.sha256(json.dumps(trace).encode()).hexdigest()}

def main():
    g = random.Random("train"); data = []
    while len(data) < 2000:
        dx, dy = g.uniform(-B.FIELD, B.FIELD), g.uniform(-B.FIELD, B.FIELD); y = B.expert(dx, dy)
        if y is not None: n = math.hypot(dx, dy); data.append(([dx / n, dy / n], y))
    net = B.MLP(1); net.train(data, 200, 0.05, 2)
    A, Bh = (lambda k: k < B.N // 2), (lambda k: k >= B.N // 2); out = {"rows": []}
    for sigma in (0, 0.5, 1, 2):
        ra = run(lambda: RSOS3(), sigma, 7, A); prior = ra["noise_map"] if sigma else None
        row = {"sigma": str(sigma), "rsos3_A": ra, "rsos3_B_shared": run(lambda: RSOS3(prior), sigma, 7, Bh),
               "rsos2_B": run(T2.RSOS2, sigma, 7, Bh), "learned_B": run(lambda: T2.Learned(net, False), sigma, 7, Bh),
               "learned_avg_B": run(lambda: T2.Learned(net, True), sigma, 7, Bh)}
        if row["rsos3_A"]["noise_map"] is not None: row["rsos3_A"]["noise_map"] = round(row["rsos3_A"]["noise_map"], 6)
        row["rsos3_B_shared"]["noise_map"] = None; out["rows"].append(row)
        print(sigma, {k: (v["stability_permille"], v["success"], v["ops_per_step"], v["reads_per_step_permille"]) for k, v in row.items() if k != "sigma"}, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"RESULT_{sys.argv[1] if len(sys.argv) > 1 else 'local'}.json"), "w"), indent=1)

if __name__ == "__main__": main()
