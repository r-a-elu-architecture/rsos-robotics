#!/usr/bin/env python3
"""ROBO1 (smallest structural form, simulation, $0, no model calls): does a structural decision layer keep its decisions when the
sensors are noisy, where a learned policy reading raw values flips?
TASK     a planar robot (point, speed 1 per step) must reach a target (radius 1.5) within 60 steps; 8 move directions. 400 episodes,
         seeded starts and targets in a 40 x 40 field. Observation each step: robot (x, y) and target (x, y), each with Gaussian noise
         of standard deviation sigma (seeded). sigma in {0, 0.5, 1, 2}.
RSOS     reads only structure: for each axis, the zone of the target relative to the robot in integers: -1 / 0 / +1, with the
         boundary at the arrival radius (|d| < 1.5 -> 0). Action = the direction of the two zones. Integer comparisons only.
FIELD    a learned policy: a 2-layer network (16 hidden units, tanh), trained by imitation of the noise-free expert (2,000 samples,
         200 epochs, seeded, plain Python floats) on the raw relative vector; action = arg max of 8 outputs. As information: this is a
         standard learned policy, not the strongest one the field has (no reinforcement learning, no large model).
METERS   STABILITY  at each step, the action from the noisy observation equals the action the same layer takes from the true state
         SUCCESS    episodes that reach the target    WORK  exact operations per decision (comparisons; multiply-adds)
         REPLAY     sha256 of every action sequence (identical across machines when run there)."""
import hashlib, json, math, random, sys, time
FIELD, R, T, N = 40, 1.5, 60, 400
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
OPS = [0]

def zone(d):
    OPS[0] += 2
    return 1 if d >= R else (-1 if d <= -R else 0)
def rsos(rx, ry, tx, ty):
    zx, zy = zone(tx - rx), zone(ty - ry)
    if zx == 0 and zy == 0: return None
    for i, (a, b) in enumerate(DIRS):
        OPS[0] += 1
        if a == zx and b == zy: return i

def expert(dx, dy):
    if abs(dx) < R and abs(dy) < R: return None
    ang = math.atan2(dy, dx); return int(round(ang / (math.pi / 4))) % 8

class MLP:
    def __init__(s, seed):
        g = random.Random(seed); s.W1 = [[g.gauss(0, .5) for _ in range(2)] for _ in range(16)]; s.b1 = [0.0] * 16
        s.W2 = [[g.gauss(0, .5) for _ in range(16)] for _ in range(8)]; s.b2 = [0.0] * 8
    def fwd(s, x):
        h = [math.tanh(sum(w * v for w, v in zip(r, x)) + b) for r, b in zip(s.W1, s.b1)]; OPS[0] += 32
        o = [sum(w * v for w, v in zip(r, h)) + b for r, b in zip(s.W2, s.b2)]; OPS[0] += 128
        return h, o
    def act(s, rx, ry, tx, ty):
        dx, dy = tx - rx, ty - ry; OPS[0] += 2
        if abs(dx) < R and abs(dy) < R: return None
        n = math.hypot(dx, dy); _, o = s.fwd([dx / n, dy / n]); return max(range(8), key=lambda i: o[i])
    def train(s, data, epochs, lr, seed):
        g = random.Random(seed)
        for _ in range(epochs):
            g.shuffle(data)
            for x, y in data:
                h, o = s.fwd(x); m = max(o); e = [math.exp(v - m) for v in o]; z = sum(e); p = [v / z for v in e]
                go = [p[i] - (1 if i == y else 0) for i in range(8)]
                gh = [sum(go[i] * s.W2[i][j] for i in range(8)) * (1 - h[j] ** 2) for j in range(16)]
                for i in range(8):
                    for j in range(16): s.W2[i][j] -= lr * go[i] * h[j]
                    s.b2[i] -= lr * go[i]
                for j in range(16):
                    for k in range(2): s.W1[j][k] -= lr * gh[j] * x[k]
                    s.b1[j] -= lr * gh[j]

def episodes(policy, sigma, seed):
    g = random.Random(f"ep{seed}"); ng = random.Random(f"noise{seed}:{sigma}"); stable = steps = ok = 0; ops = 0; trace = []
    for _ in range(N):
        rx, ry, tx, ty = (g.uniform(0, FIELD) for _ in range(4))
        for t in range(T):
            if abs(tx - rx) < R and abs(ty - ry) < R: ok += 1; break
            o = [v + ng.gauss(0, sigma) if sigma else v for v in (rx, ry, tx, ty)]
            OPS[0] = 0; a = policy(*o); ops += OPS[0]; true_a = policy(rx, ry, tx, ty)
            stable += a == true_a; steps += 1; trace.append(-1 if a is None else a)
            if a is not None: dx, dy = DIRS[a]; n = math.hypot(dx, dy); rx += dx / n; ry += dy / n
    return {"stability_permille": 1000 * stable // max(1, steps), "success": ok, "steps": steps, "ops_per_decision": ops // max(1, steps),
            "trace_sha256": hashlib.sha256(json.dumps(trace).encode()).hexdigest()}

def main():
    g = random.Random("train"); data = []
    while len(data) < 2000:
        dx, dy = g.uniform(-FIELD, FIELD), g.uniform(-FIELD, FIELD); y = expert(dx, dy)
        if y is not None: n = math.hypot(dx, dy); data.append(([dx / n, dy / n], y))
    net = MLP(1); t0 = time.time(); net.train(data, 200, 0.05, 2); train_s = round(time.time() - t0, 1)
    acc = sum(net.act(0, 0, x[0] * 10, x[1] * 10) == y for x, y in data) * 1000 // len(data)
    out = {"train_accuracy_permille": acc, "train_seconds": train_s, "rows": []}
    for sigma in (0, 0.5, 1, 2):
        out["rows"].append({"sigma": str(sigma), "rsos": episodes(rsos, sigma, 7), "learned": episodes(net.act, sigma, 7)})
    name = sys.argv[1] if len(sys.argv) > 1 else "local"
    json.dump(out, open(f"robo1/RESULT_{name}.json", "w"), indent=1); print(json.dumps(out, indent=1))

if __name__ == "__main__": main()
