#!/usr/bin/env python3
"""ROBO6: ROBO5's arm, task, targets, noise, time limit and success rule (robo5.py imported, unchanged), with three structural parts.
SAG      the arm's steady offset from its command (gravity against finite motor stiffness) is read from the running mean of the joint
         encoders once the arm has settled (joint speed < 0.2 rad/s), and the command is corrected by it (integral action).
LOOK     the camera is read until the target estimate's uncertainty (noise map: sigma / sqrt(n)) falls below 2.5 mm, then only every 10th
         step to confirm; before that, every step. Encoders are read every step (they are cheap; camera reads are what is counted).
LAW      a law table, one row per noise level, predicts the camera reads to certainty before the run: n* = ceil((sigma_t / 2.5 mm)^2),
         at least 3; the run records the reads each episode actually took to certainty.
ARMS     RSOS6 (structure: running-mean target, plan once, replan on a clear estimate shift, SAG, LOOK) and FIELD6, the field's standard
         controller in its strongest form here: every step re-solve IK toward the running-mean target AND the same integral sag
         correction from the encoders (filtering + integral action, as in practice). Robot B starts from robot A's noise map."""
import json, math, os, sys
import numpy as np, mujoco
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robo5"))
import robo5 as R5
FL, ik, M = R5.FL, R5.ik, R5.M
TOL = 0.0025

class Sag:
    def __init__(s): s.n = 0; s.off = np.zeros(3)
    def update(s, q_read, cmd, qvel_est):
        if qvel_est < 0.2: s.n += 1; s.off += ((q_read - cmd) - s.off) / s.n; FL[0] += 9
    def corr(s, cmd): return cmd - s.off

class Base:
    def __init__(s, prior=None): s.n = 0; s.t = None; s.v = np.zeros(3); s.prior = prior; s.sag = Sag(); s.k = 0; s.last_q = None; s.certain_at = None
    def unc(s):
        if s.prior is not None: return s.prior / math.sqrt(max(1, s.n))
        return float("inf") if s.n < 2 else float(np.sqrt(s.v.max() / (s.n - 1)) / math.sqrt(s.n))
    def see(s, t_read):
        s.n += 1
        if s.t is None: s.t = t_read.copy()
        else: dt = t_read - s.t; s.t = s.t + dt / s.n; s.v += dt * (t_read - s.t)
        FL[0] += 12
        if s.certain_at is None and s.n >= 3 and s.unc() < TOL: s.certain_at = s.n
    def body(s, q_read, cmd):
        qv = 0.0 if s.last_q is None else float(np.abs(q_read - s.last_q).max() / 0.02); s.last_q = q_read.copy(); s.sag.update(q_read, cmd, qv)

class RSOS6(Base):
    def __init__(s, prior=None): super().__init__(prior); s.plan = []; s.ref = None; s.goal = None
    def act(s, q_read, t_read, cmd, d):
        s.body(q_read, cmd)
        look = s.certain_at is None or s.k % 10 == 0; s.k += 1; r = 0
        if look:
            s.see(t_read); r = 1; u = 2 * min(s.unc(), 1.0)
            if s.ref is None or np.abs(s.t - s.ref).max() > u:
                s.ref = s.t.copy(); s.goal = ik(s.goal if s.goal is not None else cmd, s.t, d)
                steps = int(max(4, math.ceil(np.abs(s.goal - cmd).max() / 0.1))); base = cmd.copy()
                s.plan = [base + (s.goal - base) * (i + 1) / steps for i in range(steps)]
        nxt = s.plan.pop(0) if s.plan else (s.sag.corr(s.goal) if s.goal is not None else cmd)
        return nxt, r

class FIELD6(Base):
    def act(s, q_read, t_read, cmd, d):
        s.see(t_read); s.body(q_read, cmd); s.goal = ik(s.goal if getattr(s, "goal", None) is not None else cmd, s.t, d, iters=10)
        step = np.clip(s.goal - cmd, -0.1, 0.1)
        return (cmd + step) if np.abs(s.goal - cmd).max() > 0.1 else s.sag.corr(s.goal), 1

def run(make, sq, st, idx, T, seed):
    ng = np.random.default_rng([seed, int(sq * 1e4), int(st * 1e4)]); d = mujoco.MjData(M); sim = mujoco.MjData(M); res = []; cert = []
    for i in idx:
        c = make(); res.append(R5.episode(c, T[i], sq, st, ng, d, sim)); cert.append(c.certain_at)
    S = sum(r["steps"] for r in res); okr = [r for r in res if r["ok"]]; cc = sorted(x for x in cert if x is not None)
    return {"episodes": len(res), "success": len(okr), "median_steps_success": sorted(r["steps"] for r in okr)[len(okr) // 2] if okr else None,
            "camera_reads_per_step_permille": 1000 * sum(r["reads"] for r in res) // max(1, S), "flops_per_step": sum(r["flops"] for r in res) // max(1, S),
            "joint_path_rad_mean": round(sum(r["path"] for r in res) / len(res), 4), "jitter_mean": round(sum(r["jitter"] for r in res) / len(res), 4),
            "reads_to_certainty_median": cc[len(cc) // 2] if cc else None, "certain_episodes": len(cc)}

def main():
    T = R5.targets_set(); A, B = range(0, 100), range(100, 200); out = {"law_table": {}, "rows": []}
    for sq, st in ((0, 0), (0.005, 0.005), (0.01, 0.01), (0.02, 0.02)):
        out["law_table"][f"{st}"] = max(3, math.ceil((st / TOL) ** 2))
        prior = R5.noise_map(sq, st, A, T, 7) if st else None
        row = {"noise": f"{sq}/{st}", "law_predicted_reads": out["law_table"][f"{st}"], "rsos6_A": run(lambda: RSOS6(), sq, st, A, T, 7),
               "rsos6_B_shared": run(lambda: RSOS6(prior), sq, st, B, T, 7), "field6_B": run(lambda: FIELD6(), sq, st, B, T, 7)}
        out["rows"].append(row)
        print(row["noise"], "law", row["law_predicted_reads"], {k: (v["success"], v["camera_reads_per_step_permille"], v["flops_per_step"], v["jitter_mean"], v["reads_to_certainty_median"]) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"RESULT_{sys.argv[1] if len(sys.argv) > 1 else 'local'}.json"), "w"), indent=1)

if __name__ == "__main__": main()
